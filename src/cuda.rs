//! CUDA API remoting on the device's host: runs the driver calls of one guest session.
//!
//! Every value in a [`CudaRpcOp`] comes from the guest. A [`CudaSession`] owns one CUDA context on its own thread, hands the guest opaque handles instead of host pointers, and lets it touch only device memory that the same session allocated. A guest therefore cannot reach the memory or the modules of another session on the same GPU.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::sync::mpsc::{channel, Sender};
use std::thread::{self, JoinHandle};

use fabric_schema::guest_rpc::{CudaKernelArg, CudaRpcOp, CudaRpcReply, MAX_GUEST_RPC_FRAME_LEN};
use fabric_traits::{FabricError, FabricResult};

use crate::cuda_driver::LibCuda;

/// Largest payload of a reply. It leaves room for the rest of the reply in one RPC frame.
pub const MAX_REPLY_PAYLOAD_BYTES: usize = MAX_GUEST_RPC_FRAME_LEN - 64 * 1024;

/// Non-zero `CUresult` of a driver call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32);

impl CudaError {
    pub const INVALID_VALUE: Self = Self(1);
    pub const INVALID_IMAGE: Self = Self(200);
    pub const INVALID_HANDLE: Self = Self(400);
}

pub type CudaResult<T> = Result<T, CudaError>;

/// Device memory inside one allocation of a session. Only a session creates one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRange {
    start: u64,
    bytes: usize,
}

impl DeviceRange {
    #[must_use]
    pub const fn start(self) -> u64 {
        self.start
    }

    #[must_use]
    pub const fn bytes(self) -> usize {
        self.bytes
    }
}

/// CUDA driver with one context, which is current on the thread that created the value and is destroyed with it.
///
/// A [`DeviceRange`] always lies inside one live allocation of the same session, so an implementation need not check it.
pub trait CudaDriver {
    type Module: Copy;
    type Function: Copy;

    fn synchronize(&mut self) -> CudaResult<()>;
    fn allocate(&mut self, bytes: usize) -> CudaResult<u64>;
    /// Free the allocation that `range` covers completely.
    fn free(&mut self, range: DeviceRange) -> CudaResult<()>;
    /// Free and total bytes of device memory.
    fn memory_info(&mut self) -> CudaResult<(u64, u64)>;
    /// Copy `src` into `dst`, which has the same length.
    fn copy_to_device(&mut self, dst: DeviceRange, src: &[u8]) -> CudaResult<()>;
    fn copy_from_device(&mut self, src: DeviceRange) -> CudaResult<Vec<u8>>;
    /// Copy `src` into `dst`, which has the same length.
    fn copy_on_device(&mut self, dst: DeviceRange, src: DeviceRange) -> CudaResult<()>;
    fn fill_u8(&mut self, dst: DeviceRange, value: u8) -> CudaResult<()>;
    /// Fill `dst`, whose length is a multiple of four, with copies of `value`.
    fn fill_u32(&mut self, dst: DeviceRange, value: u32) -> CudaResult<()>;
    fn load_module(&mut self, ptx: &CStr) -> CudaResult<Self::Module>;
    fn unload_module(&mut self, module: Self::Module) -> CudaResult<()>;
    fn function(&mut self, module: Self::Module, name: &str) -> CudaResult<Self::Function>;
    fn launch(
        &mut self,
        function: Self::Function,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem_bytes: u32,
        args: &[CudaKernelArg],
    ) -> CudaResult<()>;
}

struct Executor<D: CudaDriver> {
    driver: D,
    /// Allocations of the session: device address to length.
    allocations: BTreeMap<u64, u64>,
    modules: BTreeMap<u64, D::Module>,
    /// Kernels of the session with the module that owns each.
    functions: BTreeMap<u64, (u64, D::Function)>,
    last_handle: u64,
}

impl<D: CudaDriver> Executor<D> {
    const fn new(driver: D) -> Self {
        Self {
            driver,
            allocations: BTreeMap::new(),
            modules: BTreeMap::new(),
            functions: BTreeMap::new(),
            last_handle: 0,
        }
    }

    fn execute(&mut self, op: CudaRpcOp) -> CudaRpcReply {
        self.try_execute(op)
            .unwrap_or_else(|CudaError(code)| CudaRpcReply::CudaErr(code))
    }

    fn try_execute(&mut self, op: CudaRpcOp) -> CudaResult<CudaRpcReply> {
        match op {
            CudaRpcOp::CtxCreate => return Ok(CudaRpcReply::CtxCreated),
            CudaRpcOp::CtxDestroy => self.release_all()?,
            CudaRpcOp::CtxSync => self.driver.synchronize()?,
            CudaRpcOp::MemAlloc { size } => {
                let dev_ptr = self.driver.allocate(host_size(size)?)?;
                self.allocations.insert(dev_ptr, size);
                return Ok(CudaRpcReply::MemAllocated(dev_ptr));
            }
            CudaRpcOp::MemFree { dev_ptr } => {
                let bytes = *self
                    .allocations
                    .get(&dev_ptr)
                    .ok_or(CudaError::INVALID_VALUE)?;
                self.driver.free(self.own_range(dev_ptr, bytes)?)?;
                self.allocations.remove(&dev_ptr);
            }
            CudaRpcOp::MemcpyHtoD { dev_ptr, data } => {
                let dst = self.own_range(dev_ptr, data.len() as u64)?;
                self.driver.copy_to_device(dst, &data)?;
            }
            CudaRpcOp::MemcpyDtoH { dev_ptr, size } => {
                let src = self.own_range(dev_ptr, size)?;
                if src.bytes > MAX_REPLY_PAYLOAD_BYTES {
                    return Err(CudaError::INVALID_VALUE);
                }
                return Ok(CudaRpcReply::Data(self.driver.copy_from_device(src)?));
            }
            CudaRpcOp::MemcpyDtoD {
                dst_ptr,
                src_ptr,
                size,
            } => {
                let src = self.own_range(src_ptr, size)?;
                let dst = self.own_range(dst_ptr, size)?;
                self.driver.copy_on_device(dst, src)?;
            }
            CudaRpcOp::MemsetD8 {
                dev_ptr,
                value,
                count,
            } => {
                let dst = self.own_range(dev_ptr, count)?;
                self.driver.fill_u8(dst, value)?;
            }
            CudaRpcOp::MemsetD32 {
                dev_ptr,
                value,
                count,
            } => {
                let bytes = count
                    .checked_mul(size_of::<u32>() as u64)
                    .ok_or(CudaError::INVALID_VALUE)?;
                let dst = self.own_range(dev_ptr, bytes)?;
                self.driver.fill_u32(dst, value)?;
            }
            CudaRpcOp::MemGetInfo => {
                let (free, total) = self.driver.memory_info()?;
                return Ok(CudaRpcReply::MemInfo { free, total });
            }
            CudaRpcOp::ModuleLoadData { ptx } => {
                let module = self.driver.load_module(&ptx_text(ptx)?)?;
                let id = self.next_handle();
                self.modules.insert(id, module);
                return Ok(CudaRpcReply::Handle(id));
            }
            CudaRpcOp::ModuleUnload { module_id } => {
                let module = self.module(module_id)?;
                self.driver.unload_module(module)?;
                self.modules.remove(&module_id);
                self.functions.retain(|_, (owner, _)| *owner != module_id);
            }
            CudaRpcOp::ModuleGetFunction { module_id, name } => {
                let module = self.module(module_id)?;
                let function = self.driver.function(module, &name)?;
                let id = self.next_handle();
                self.functions.insert(id, (module_id, function));
                return Ok(CudaRpcReply::Handle(id));
            }
            CudaRpcOp::LaunchKernel {
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                args,
            } => {
                let (_, function) = *self
                    .functions
                    .get(&func_id)
                    .ok_or(CudaError::INVALID_HANDLE)?;
                self.driver
                    .launch(function, grid_dim, block_dim, shared_mem_bytes, &args)?;
            }
        }
        Ok(CudaRpcReply::Ok)
    }

    /// Destroying its context releases everything a process holds in it.
    fn release_all(&mut self) -> CudaResult<()> {
        self.functions.clear();
        while let Some((_, module)) = self.modules.pop_first() {
            self.driver.unload_module(module)?;
        }
        while let Some((start, bytes)) = self.allocations.pop_first() {
            let bytes = host_size(bytes)?;
            self.driver.free(DeviceRange { start, bytes })?;
        }
        Ok(())
    }

    fn module(&self, module_id: u64) -> CudaResult<D::Module> {
        self.modules
            .get(&module_id)
            .copied()
            .ok_or(CudaError::INVALID_HANDLE)
    }

    /// Require that `bytes` from `dev_ptr` lie inside one allocation of this session.
    fn own_range(&self, dev_ptr: u64, bytes: u64) -> CudaResult<DeviceRange> {
        let end = dev_ptr.checked_add(bytes).ok_or(CudaError::INVALID_VALUE)?;
        match self.allocations.range(..=dev_ptr).next_back() {
            Some((start, length)) if end - start <= *length => Ok(DeviceRange {
                start: dev_ptr,
                bytes: host_size(bytes)?,
            }),
            _ => Err(CudaError::INVALID_VALUE),
        }
    }

    fn next_handle(&mut self) -> u64 {
        self.last_handle += 1;
        self.last_handle
    }
}

fn host_size(bytes: u64) -> CudaResult<usize> {
    usize::try_from(bytes).map_err(|_| CudaError::INVALID_VALUE)
}

/// Accept PTX text, with or without its final NUL. A compiled image is refused, because the driver trusts the lengths inside it and a guest can choose them.
fn ptx_text(mut ptx: Vec<u8>) -> CudaResult<CString> {
    if ptx.last() == Some(&0) {
        ptx.pop();
    }
    if ptx.is_empty() || std::str::from_utf8(&ptx).is_err() {
        return Err(CudaError::INVALID_IMAGE);
    }
    CString::new(ptx).map_err(|_| CudaError::INVALID_IMAGE)
}

type Call = (CudaRpcOp, Sender<CudaRpcReply>);

/// CUDA context of one guest session. Dropping it frees everything the session holds on the GPU.
#[derive(Debug)]
pub struct CudaSession {
    calls: Option<Sender<Call>>,
    worker: Option<JoinHandle<()>>,
}

impl CudaSession {
    /// Create a context on the first GPU of this host's `libcuda`.
    ///
    /// # Errors
    ///
    /// [`FabricError::Unsupported`] when the host has no usable CUDA driver or GPU.
    pub fn open() -> FabricResult<Self> {
        Self::with_driver(LibCuda::load)
    }

    /// Create a session on the driver that `connect` returns. `connect` runs on the session's thread, and so does every call to its driver.
    ///
    /// # Errors
    ///
    /// The error of `connect`, or [`FabricError::Transport`] when the thread cannot start.
    pub fn with_driver<D: CudaDriver>(
        connect: impl FnOnce() -> FabricResult<D> + Send + 'static,
    ) -> FabricResult<Self> {
        let (calls, incoming) = channel::<Call>();
        let (ready, opened) = channel();
        let worker = thread::Builder::new()
            .name("cuda-session".into())
            .spawn(move || {
                let mut executor = match connect() {
                    Ok(driver) => Executor::new(driver),
                    Err(err) => {
                        // `opened` outlives this send, because the constructor waits for it.
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                let _ = ready.send(Ok(()));
                while let Ok((op, reply)) = incoming.recv() {
                    // A caller that has gone does not need its reply, and the session goes on.
                    let _ = reply.send(executor.execute(op));
                }
            })
            .map_err(|err| FabricError::Transport(format!("start a CUDA thread: {err}")))?;
        opened
            .recv()
            .map_err(|_| FabricError::Transport("the CUDA thread stopped at start".into()))??;
        Ok(Self {
            calls: Some(calls),
            worker: Some(worker),
        })
    }

    /// Run one driver call and wait for it. A failed call is a [`CudaRpcReply::CudaErr`].
    ///
    /// # Errors
    ///
    /// [`FabricError::Transport`] when the session's thread has stopped.
    pub fn execute(&self, op: CudaRpcOp) -> FabricResult<CudaRpcReply> {
        let stopped = || FabricError::Transport("the CUDA thread has stopped".into());
        let (reply, answer) = channel();
        self.calls
            .as_ref()
            .and_then(|calls| calls.send((op, reply)).ok())
            .ok_or_else(stopped)?;
        answer.recv().map_err(|_| stopped())
    }
}

impl Drop for CudaSession {
    fn drop(&mut self) {
        // Without a sender the thread leaves its loop and drops the driver, which destroys the context.
        self.calls = None;
        if let Some(worker) = self.worker.take() {
            // A panic of the thread was already reported on it, and `drop` has no caller to tell.
            let _ = worker.join();
        }
    }
}
