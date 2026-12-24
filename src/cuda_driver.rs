//! [`CudaDriver`] on the NVIDIA driver's `libcuda`, loaded at run time so that hosts without it still start.

use std::ffi::{c_char, c_void, CStr, CString, OsStr};

use fabric_schema::guest_rpc::CudaKernelArg;
use fabric_traits::{FabricError, FabricResult};
use libloading::Library;

use crate::cuda::{CudaDriver, CudaError, CudaResult, DeviceRange};

#[cfg(windows)]
const LIBRARY: &str = "nvcuda.dll";
#[cfg(not(windows))]
const LIBRARY: &str = "libcuda.so.1";

/// Most bytes of parameters that a kernel takes.
const MAX_KERNEL_PARAM_BYTES: usize = 32_764;

type Context = *mut c_void;

/// Module that this driver loaded.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub struct Module(*mut c_void);

/// Kernel that this driver found in a module.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub struct Function(*mut c_void);

type Stream = *mut c_void;

macro_rules! driver_api {
    ($($field:ident = $symbol:literal: fn($($arg:ty),*);)*) => {
        /// Entry points of the driver API, with the signatures of `cuda.h`.
        struct Api {
            $($field: unsafe extern "C" fn($($arg),*) -> i32,)*
            /// Keeps the entry points mapped.
            _library: Library,
        }

        impl Api {
            fn load(path: &OsStr) -> Result<Self, libloading::Error> {
                // SAFETY: the library is the host's own NVIDIA driver, whose initialisers have no preconditions.
                let library = unsafe { Library::new(path)? };
                Ok(Self {
                    // SAFETY: each type is the signature that `cuda.h` declares for the symbol, and `_library` outlives the copied pointer.
                    $($field: unsafe { *library.get(concat!($symbol, "\0").as_bytes())? },)*
                    _library: library,
                })
            }
        }
    };
}

driver_api! {
    init = "cuInit": fn(u32);
    device_get = "cuDeviceGet": fn(*mut i32, i32);
    ctx_create = "cuCtxCreate_v2": fn(*mut Context, u32, i32);
    ctx_destroy = "cuCtxDestroy_v2": fn(Context);
    ctx_synchronize = "cuCtxSynchronize": fn();
    mem_alloc = "cuMemAlloc_v2": fn(*mut u64, usize);
    mem_free = "cuMemFree_v2": fn(u64);
    mem_get_info = "cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    memcpy_htod = "cuMemcpyHtoD_v2": fn(u64, *const c_void, usize);
    memcpy_dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, u64, usize);
    memcpy_dtod = "cuMemcpyDtoD_v2": fn(u64, u64, usize);
    memset_d8 = "cuMemsetD8_v2": fn(u64, u8, usize);
    memset_d32 = "cuMemsetD32_v2": fn(u64, u32, usize);
    module_load_data = "cuModuleLoadData": fn(*mut Module, *const c_void);
    module_unload = "cuModuleUnload": fn(Module);
    module_get_function = "cuModuleGetFunction": fn(*mut Function, Module, *const c_char);
    launch_kernel = "cuLaunchKernel": fn(Function, u32, u32, u32, u32, u32, u32, u32, Stream, *mut *mut c_void, *mut *mut c_void);
}

const fn check(code: i32) -> CudaResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError(code))
    }
}

/// Argument block for `cuLaunchKernel`, which gets an array of pointers without its length and reads as many as the kernel declares.
///
/// The number and size of a guest's arguments need not match its kernel, so the block holds a pointer for every parameter a kernel can have, and every pointer has [`MAX_KERNEL_PARAM_BYTES`] readable bytes behind it. A mismatch then passes zeros and does not read past the block.
struct KernelParams {
    slots: Box<[u64]>,
    pointers: Box<[*mut c_void]>,
}

impl KernelParams {
    fn new() -> Self {
        let trailing = MAX_KERNEL_PARAM_BYTES.div_ceil(size_of::<u64>());
        let mut slots = vec![0_u64; MAX_KERNEL_PARAM_BYTES + trailing].into_boxed_slice();
        let pointers = slots[..MAX_KERNEL_PARAM_BYTES]
            .iter_mut()
            .map(|slot| std::ptr::from_mut(slot).cast())
            .collect();
        Self { slots, pointers }
    }

    fn fill(&mut self, args: &[CudaKernelArg]) -> CudaResult<*mut *mut c_void> {
        if args.len() > self.pointers.len() {
            return Err(CudaError::INVALID_VALUE);
        }
        self.slots.fill(0);
        for (slot, arg) in self.slots.iter_mut().zip(args) {
            *slot = match *arg {
                CudaKernelArg::DevicePtr(value) | CudaKernelArg::U64(value) => value,
                // The driver reads a 4-byte parameter from the start of its slot.
                CudaKernelArg::U32(value) | CudaKernelArg::F32Bits(value) => {
                    let [a, b, c, d] = value.to_ne_bytes();
                    u64::from_ne_bytes([a, b, c, d, 0, 0, 0, 0])
                }
            };
        }
        Ok(self.pointers.as_mut_ptr())
    }
}

/// One CUDA context on the first GPU of this host.
pub struct LibCuda {
    api: Api,
    context: Context,
    params: KernelParams,
}

impl LibCuda {
    /// Load the driver library that the operating system finds, and create a context on the calling thread.
    ///
    /// # Errors
    ///
    /// [`FabricError::Unsupported`] when there is no driver, it lacks an entry point, or it has no usable GPU.
    pub fn load() -> FabricResult<Self> {
        Self::load_from(LIBRARY.as_ref())
    }

    /// As [`Self::load`], from the library at `path`.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_from(path: &OsStr) -> FabricResult<Self> {
        let api = Api::load(path).map_err(|err| {
            // On Windows only the source names the reason.
            let reason = std::error::Error::source(&err)
                .map_or_else(String::new, |source| format!(": {source}"));
            FabricError::Unsupported(format!("no CUDA driver: {err}{reason}"))
        })?;
        let context = create_context(&api).map_err(|CudaError(code)| {
            FabricError::Unsupported(format!("no usable CUDA device: CUresult {code}"))
        })?;
        Ok(Self {
            api,
            context,
            params: KernelParams::new(),
        })
    }
}

fn create_context(api: &Api) -> CudaResult<Context> {
    let mut device = 0;
    let mut context = std::ptr::null_mut();
    // SAFETY: each out pointer is a live local of the type that the call writes.
    unsafe {
        check((api.init)(0))?;
        check((api.device_get)(&raw mut device, 0))?;
        check((api.ctx_create)(&raw mut context, 0, device))?;
    }
    Ok(context)
}

impl Drop for LibCuda {
    fn drop(&mut self) {
        // SAFETY: `context` came from `cuCtxCreate_v2` and is destroyed once. Its result has no receiver, and the driver releases the context with the process at the latest.
        let _ = unsafe { (self.api.ctx_destroy)(self.context) };
    }
}

// SAFETY of the calls below: the context was made current on the creating thread, and the raw context pointer keeps this type from being sent to another one. Host pointers come from live slices with their own length. A `DeviceRange` lies inside a live allocation of this context.
impl CudaDriver for LibCuda {
    type Module = Module;
    type Function = Function;

    fn synchronize(&mut self) -> CudaResult<()> {
        // SAFETY: see above.
        check(unsafe { (self.api.ctx_synchronize)() })
    }

    fn allocate(&mut self, bytes: usize) -> CudaResult<u64> {
        let mut dev_ptr = 0;
        // SAFETY: see above.
        check(unsafe { (self.api.mem_alloc)(&raw mut dev_ptr, bytes) })?;
        Ok(dev_ptr)
    }

    fn free(&mut self, range: DeviceRange) -> CudaResult<()> {
        // SAFETY: see above.
        check(unsafe { (self.api.mem_free)(range.start()) })
    }

    fn memory_info(&mut self) -> CudaResult<(u64, u64)> {
        let (mut free, mut total) = (0_usize, 0_usize);
        // SAFETY: see above.
        check(unsafe { (self.api.mem_get_info)(&raw mut free, &raw mut total) })?;
        Ok((free as u64, total as u64))
    }

    fn copy_to_device(&mut self, dst: DeviceRange, src: &[u8]) -> CudaResult<()> {
        let bytes = dst.bytes().min(src.len());
        // SAFETY: see above.
        check(unsafe { (self.api.memcpy_htod)(dst.start(), src.as_ptr().cast(), bytes) })
    }

    fn copy_from_device(&mut self, src: DeviceRange) -> CudaResult<Vec<u8>> {
        let mut data = vec![0_u8; src.bytes()];
        // SAFETY: see above.
        check(unsafe {
            (self.api.memcpy_dtoh)(data.as_mut_ptr().cast(), src.start(), data.len())
        })?;
        Ok(data)
    }

    fn copy_on_device(&mut self, dst: DeviceRange, src: DeviceRange) -> CudaResult<()> {
        let bytes = dst.bytes().min(src.bytes());
        // SAFETY: see above.
        check(unsafe { (self.api.memcpy_dtod)(dst.start(), src.start(), bytes) })
    }

    fn fill_u8(&mut self, dst: DeviceRange, value: u8) -> CudaResult<()> {
        // SAFETY: see above.
        check(unsafe { (self.api.memset_d8)(dst.start(), value, dst.bytes()) })
    }

    fn fill_u32(&mut self, dst: DeviceRange, value: u32) -> CudaResult<()> {
        let count = dst.bytes() / size_of::<u32>();
        // SAFETY: see above.
        check(unsafe { (self.api.memset_d32)(dst.start(), value, count) })
    }

    fn load_module(&mut self, ptx: &CStr) -> CudaResult<Module> {
        let mut module = Module(std::ptr::null_mut());
        // SAFETY: see above. The driver reads the text up to its NUL.
        check(unsafe { (self.api.module_load_data)(&raw mut module, ptx.as_ptr().cast()) })?;
        Ok(module)
    }

    fn unload_module(&mut self, module: Module) -> CudaResult<()> {
        // SAFETY: see above. The module came from this driver.
        check(unsafe { (self.api.module_unload)(module) })
    }

    fn function(&mut self, module: Module, name: &str) -> CudaResult<Function> {
        let name = CString::new(name).map_err(|_| CudaError::INVALID_VALUE)?;
        let mut function = Function(std::ptr::null_mut());
        // SAFETY: see above.
        check(unsafe { (self.api.module_get_function)(&raw mut function, module, name.as_ptr()) })?;
        Ok(function)
    }

    fn launch(
        &mut self,
        function: Function,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem_bytes: u32,
        args: &[CudaKernelArg],
    ) -> CudaResult<()> {
        let params = self.params.fill(args)?;
        // SAFETY: see above. `KernelParams` explains why the driver's reads stay inside its block.
        check(unsafe {
            (self.api.launch_kernel)(
                function,
                grid_dim[0],
                grid_dim[1],
                grid_dim[2],
                block_dim[0],
                block_dim[1],
                block_dim[2],
                shared_mem_bytes,
                std::ptr::null_mut(),
                params,
                std::ptr::null_mut(),
            )
        })
    }
}
