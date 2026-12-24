//! CUDA API remoting through a real `dlopen` of a stand-in driver library.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use devlease::cuda::{CudaSession, MAX_REPLY_PAYLOAD_BYTES};
use devlease::cuda_driver::LibCuda;
use devlease::gpu_rpc::GpuRpcSession;
use devlease::ApplePreemptGate;
use fabric_schema::guest_rpc::{
    CudaKernelArg, CudaRpcOp, CudaRpcReply, GuestFleetReq, GuestFleetResp,
};
use fabric_traits::FabricError;

const INVALID_VALUE: CudaRpcReply = CudaRpcReply::CudaErr(1);
const INVALID_IMAGE: CudaRpcReply = CudaRpcReply::CudaErr(200);
const INVALID_HANDLE: CudaRpcReply = CudaRpcReply::CudaErr(400);
const NOT_FOUND: CudaRpcReply = CudaRpcReply::CudaErr(500);
const PTX: &[u8] = b".version 7.0\n.target sm_70\n.address_size 64\n";

struct Driver {
    _dir: tempfile::TempDir,
    library: PathBuf,
}

impl Driver {
    fn build() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let library = dir
            .path()
            .join(format!("stand-in-cuda{}", std::env::consts::DLL_SUFFIX));
        let rustc = Path::new(env!("CARGO"))
            .with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX));
        let output = Command::new(rustc)
            .args([
                "--edition=2021",
                "--crate-name=cuda",
                "--crate-type=cdylib",
                "-o",
            ])
            .arg(&library)
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/libcuda.rs"
            ))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Self { _dir: dir, library }
    }

    fn session(&self) -> CudaSession {
        let library = self.library.clone();
        CudaSession::with_driver(move || LibCuda::load_from(library.as_os_str())).unwrap()
    }
}

fn run(session: &CudaSession, op: CudaRpcOp) -> CudaRpcReply {
    session.execute(op).unwrap()
}

fn alloc(session: &CudaSession, size: u64) -> u64 {
    match run(session, CudaRpcOp::MemAlloc { size }) {
        CudaRpcReply::MemAllocated(dev_ptr) => dev_ptr,
        other => panic!("{other:?}"),
    }
}

fn handle(reply: CudaRpcReply) -> u64 {
    match reply {
        CudaRpcReply::Handle(id) => id,
        other => panic!("{other:?}"),
    }
}

fn load(session: &CudaSession) -> u64 {
    handle(run(session, CudaRpcOp::ModuleLoadData { ptx: PTX.into() }))
}

fn function(module_id: u64, name: &str) -> CudaRpcOp {
    CudaRpcOp::ModuleGetFunction {
        module_id,
        name: name.into(),
    }
}

fn launch(func_id: u64, args: Vec<CudaKernelArg>) -> CudaRpcOp {
    CudaRpcOp::LaunchKernel {
        func_id,
        grid_dim: [4, 1, 1],
        block_dim: [1, 1, 1],
        shared_mem_bytes: 0,
        args,
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
fn a_guest_adds_two_vectors_on_the_device() {
    let driver = Driver::build();
    let library = driver.library.clone();
    let service = GpuRpcSession::with_cuda(
        "gpu-host",
        [1; 16],
        Arc::new(ApplePreemptGate::default()),
        move || {
            let library = library.clone();
            CudaSession::with_driver(move || LibCuda::load_from(library.as_os_str()))
        },
    );
    let call = |op| match service.serve(GuestFleetReq::CudaRpc { op }) {
        GuestFleetResp::CudaRpcResult {
            executed_on_node,
            reply,
        } => {
            assert_eq!(executed_on_node, "gpu-host");
            reply
        }
        other => panic!("{other:?}"),
    };
    let buffer = || match call(CudaRpcOp::MemAlloc { size: 16 }) {
        CudaRpcReply::MemAllocated(dev_ptr) => dev_ptr,
        other => panic!("{other:?}"),
    };

    assert_eq!(call(CudaRpcOp::CtxCreate), CudaRpcReply::CtxCreated);
    let (a, b, out) = (buffer(), buffer(), buffer());
    for (dev_ptr, values) in [(a, [1.5, 2.25, 3.0, 4.75]), (b, [10.0, 20.0, 30.0, 40.0])] {
        assert_eq!(
            call(CudaRpcOp::MemcpyHtoD {
                dev_ptr,
                data: floats(&values)
            }),
            CudaRpcReply::Ok
        );
    }
    let module = handle(call(CudaRpcOp::ModuleLoadData { ptx: PTX.into() }));
    let vec_add = handle(call(function(module, "vec_add")));
    assert_eq!(
        call(launch(
            vec_add,
            vec![
                CudaKernelArg::DevicePtr(a),
                CudaKernelArg::DevicePtr(b),
                CudaKernelArg::U64(out),
                CudaKernelArg::U32(4),
            ]
        )),
        CudaRpcReply::Ok
    );
    assert_eq!(call(CudaRpcOp::CtxSync), CudaRpcReply::Ok);
    assert_eq!(
        call(CudaRpcOp::MemcpyDtoH {
            dev_ptr: out,
            size: 16
        }),
        CudaRpcReply::Data(floats(&[11.5, 22.25, 33.0, 44.75]))
    );
}

#[test]
fn fills_and_device_copies_reach_exactly_their_range() {
    let driver = Driver::build();
    let session = driver.session();
    let (a, b) = (alloc(&session, 8), alloc(&session, 8));
    for op in [
        CudaRpcOp::MemsetD8 {
            dev_ptr: a + 1,
            value: 0xaa,
            count: 2,
        },
        CudaRpcOp::MemsetD32 {
            dev_ptr: a + 4,
            value: 0x0101_0101,
            count: 1,
        },
        CudaRpcOp::MemcpyDtoD {
            dst_ptr: b + 2,
            src_ptr: a + 1,
            size: 4,
        },
    ] {
        assert_eq!(run(&session, op), CudaRpcReply::Ok);
    }
    let read = |dev_ptr| run(&session, CudaRpcOp::MemcpyDtoH { dev_ptr, size: 8 });
    assert_eq!(
        read(a),
        CudaRpcReply::Data(vec![0, 0xaa, 0xaa, 0, 1, 1, 1, 1])
    );
    assert_eq!(
        read(b),
        CudaRpcReply::Data(vec![0, 0, 0xaa, 0xaa, 0, 1, 0, 0])
    );
}

#[test]
fn a_range_that_leaves_its_allocation_never_reaches_the_driver() {
    let driver = Driver::build();
    let session = driver.session();
    let dev_ptr = alloc(&session, 8);
    for op in [
        CudaRpcOp::MemcpyHtoD {
            dev_ptr,
            data: vec![0; 9],
        },
        CudaRpcOp::MemcpyDtoH {
            dev_ptr: dev_ptr - 1,
            size: 1,
        },
        CudaRpcOp::MemcpyDtoH {
            dev_ptr: dev_ptr + 1,
            size: u64::MAX,
        },
        CudaRpcOp::MemcpyDtoD {
            dst_ptr: dev_ptr,
            src_ptr: dev_ptr + 4,
            size: 5,
        },
        CudaRpcOp::MemsetD8 {
            dev_ptr: dev_ptr + 8,
            value: 1,
            count: 1,
        },
        CudaRpcOp::MemsetD32 {
            dev_ptr,
            value: 1,
            count: 3,
        },
        CudaRpcOp::MemsetD32 {
            dev_ptr,
            value: 1,
            count: 1 << 62,
        },
        CudaRpcOp::MemFree {
            dev_ptr: dev_ptr + 1,
        },
    ] {
        assert_eq!(run(&session, op.clone()), INVALID_VALUE, "{op:?}");
    }
    assert_eq!(
        run(&session, CudaRpcOp::MemcpyDtoH { dev_ptr, size: 8 }),
        CudaRpcReply::Data(vec![0; 8])
    );
}

#[test]
fn a_session_cannot_touch_the_memory_or_handles_of_another() {
    let driver = Driver::build();
    let (owner, other) = (driver.session(), driver.session());
    let dev_ptr = alloc(&owner, 4);
    let secret = CudaRpcOp::MemcpyHtoD {
        dev_ptr,
        data: b"mine".to_vec(),
    };
    assert_eq!(run(&owner, secret), CudaRpcReply::Ok);
    let read = CudaRpcOp::MemcpyDtoH { dev_ptr, size: 4 };
    assert_eq!(run(&other, read.clone()), INVALID_VALUE);
    assert_eq!(run(&other, CudaRpcOp::MemFree { dev_ptr }), INVALID_VALUE);
    let module = load(&owner);
    assert_eq!(run(&other, function(module, "vec_add")), INVALID_HANDLE);
    assert_eq!(run(&owner, read), CudaRpcReply::Data(b"mine".to_vec()));
}

#[test]
fn a_reply_larger_than_one_frame_is_refused() {
    let driver = Driver::build();
    let session = driver.session();
    let size = MAX_REPLY_PAYLOAD_BYTES as u64 + 1;
    let dev_ptr = alloc(&session, size);
    let read = |size| run(&session, CudaRpcOp::MemcpyDtoH { dev_ptr, size });
    assert_eq!(read(size), INVALID_VALUE);
    assert_eq!(
        read(size - 1),
        CudaRpcReply::Data(vec![0; MAX_REPLY_PAYLOAD_BYTES])
    );
}

#[test]
fn handles_die_with_what_they_name() {
    let driver = Driver::build();
    let session = driver.session();
    let module = load(&session);
    let vec_add = handle(run(&session, function(module, "vec_add")));
    assert_eq!(run(&session, function(module, "absent")), NOT_FOUND);
    let unload = CudaRpcOp::ModuleUnload { module_id: module };
    assert_eq!(run(&session, unload.clone()), CudaRpcReply::Ok);
    assert_eq!(run(&session, unload), INVALID_HANDLE);
    assert_eq!(run(&session, launch(vec_add, Vec::new())), INVALID_HANDLE);

    let dev_ptr = alloc(&session, 4);
    assert_eq!(run(&session, CudaRpcOp::CtxDestroy), CudaRpcReply::Ok);
    assert_eq!(
        run(&session, CudaRpcOp::MemcpyDtoH { dev_ptr, size: 4 }),
        INVALID_VALUE
    );
}

#[test]
fn only_ptx_text_is_loaded() {
    let driver = Driver::build();
    let session = driver.session();
    let terminated = [PTX, b"\0"].concat();
    handle(run(&session, CudaRpcOp::ModuleLoadData { ptx: terminated }));
    for image in [
        b"".to_vec(),
        b"\0".to_vec(),
        b"\x7fELF\x02\x01\x01\0\0".to_vec(),
        0xba55_ed50_u32.to_le_bytes().to_vec(),
        [PTX, b"\0", PTX].concat(),
    ] {
        assert_eq!(
            run(&session, CudaRpcOp::ModuleLoadData { ptx: image }),
            INVALID_IMAGE
        );
    }
}

#[test]
fn a_kernel_that_reads_more_parameters_than_were_sent_reads_zeros() {
    let driver = Driver::build();
    let session = driver.session();
    let module = load(&session);
    let greedy = handle(run(&session, function(module, "greedy")));
    let full = vec![CudaKernelArg::U64(u64::MAX); 64];
    assert_eq!(
        run(&session, launch(greedy, full)),
        INVALID_VALUE,
        "the stand-in sees the arguments of this launch"
    );
    assert_eq!(
        run(&session, launch(greedy, vec![CudaKernelArg::U32(5)])),
        CudaRpcReply::Ok,
        "and nothing of the previous one"
    );
    assert_eq!(
        run(
            &session,
            launch(greedy, vec![CudaKernelArg::U32(5); 40_000])
        ),
        INVALID_VALUE
    );
}

#[test]
fn a_dropped_session_gives_its_memory_back() {
    let driver = Driver::build();
    let watcher = driver.session();
    let free = || match run(&watcher, CudaRpcOp::MemGetInfo) {
        CudaRpcReply::MemInfo { free, total } => {
            assert!(free <= total);
            free
        }
        other => panic!("{other:?}"),
    };
    let before = free();
    let session = driver.session();
    alloc(&session, 4096);
    assert_eq!(free(), before - 4096);
    drop(session);
    assert_eq!(free(), before);
}

#[test]
fn a_host_without_a_driver_reports_it() {
    let absent = CudaSession::with_driver(|| LibCuda::load_from("/absent/libcuda.so.1".as_ref()));
    assert!(matches!(absent, Err(FabricError::Unsupported(_))));

    let service = GpuRpcSession::with_cuda(
        "no-gpu",
        [1; 16],
        Arc::new(ApplePreemptGate::default()),
        || Err(FabricError::Unsupported("no CUDA driver".into())),
    );
    let request = GuestFleetReq::CudaRpc {
        op: CudaRpcOp::MemGetInfo,
    };
    assert!(matches!(
        service.serve(request),
        GuestFleetResp::Error { message } if message.contains("no CUDA driver")
    ));
    assert!(matches!(
        service.serve(GuestFleetReq::PoolStatus),
        GuestFleetResp::Error { .. }
    ));
}
