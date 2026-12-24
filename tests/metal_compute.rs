//! Explicit Metal compute on this Mac's own GPU, directly and from inside the sandbox.

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use devlease::gpu_rpc::GpuRpcSession;
use devlease::gpu_sandbox::{ProbedSandbox, SandboxRequest};
use devlease::metal_compute::{run_metal_compute, MetalComputeJob};
use devlease::{probe_apple_owner_preempt, ApplePreemptGate, ApplePreemptSnapshot};
use fabric_schema::gpu::{GpuDispatchPath, GpuSandbox};
use fabric_schema::guest_rpc::{GuestFleetReq, GuestFleetResp, RawBuffer};
use fabric_traits::FabricError;

const VEC_ADD: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void vec_add(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = a[i] + b[i];
}
vertex float4 not_a_kernel(uint i [[vertex_id]]) { return float4(0); }
";

const MATMUL: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void matmul(device const float* a [[buffer(0)]],
                   device const float* b [[buffer(1)]],
                   device float* product [[buffer(2)]],
                   device float* diagonal [[buffer(3)]],
                   uint2 at [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint k = 0; k < 2; ++k) sum += a[at.y * 2 + k] * b[k * 2 + at.x];
    product[at.y * 2 + at.x] = sum;
    if (at.x == at.y) diagonal[at.x] = sum;
}
";

fn session(gate: &Arc<ApplePreemptGate>) -> GpuRpcSession {
    GpuRpcSession::new("mac", [1; 16], Arc::clone(gate))
}

fn vec_add() -> GuestFleetReq {
    GuestFleetReq::MetalCompute {
        msl_source: VEC_ADD.into(),
        fn_name: "vec_add".into(),
        input_a_bits: [1.5_f32, 2.25, 3.0].map(f32::to_bits).to_vec(),
        input_b_bits: [10.0_f32, 20.0, 30.0].map(f32::to_bits).to_vec(),
    }
}

fn job() -> MetalComputeJob {
    MetalComputeJob {
        msl_source: VEC_ADD.into(),
        fn_name: "vec_add".into(),
        inputs: vec![vec![0; 16], vec![0; 16]],
        output_lens: vec![16],
        grid_dim: [4, 1, 1],
        threadgroup_dim: [1, 1, 1],
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
fn a_guest_adds_two_vectors_on_the_apple_gpu() {
    match session(&Arc::default()).serve(vec_add()) {
        GuestFleetResp::MetalComputeResult {
            executed_on_node,
            device_name,
            output_bits,
        } => {
            assert_eq!(executed_on_node, "mac");
            assert!(!device_name.is_empty());
            assert_eq!(output_bits, [11.5_f32, 22.25, 33.0].map(f32::to_bits));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn several_buffers_and_a_grid_of_two_dimensions() {
    let request = GuestFleetReq::MetalComputeMulti {
        peer: None,
        msl_source: MATMUL.into(),
        fn_name: "matmul".into(),
        input_buffers: vec![
            RawBuffer {
                data: floats(&[1.0, 2.0, 3.0, 4.0]),
            },
            RawBuffer {
                data: floats(&[5.0, 6.0, 7.0, 8.0]),
            },
        ],
        output_buffer_lens: vec![16, 8],
        grid_dim: [2, 2, 1],
        threadgroup_dim: [u32::MAX, u32::MAX, 0],
    };
    match session(&Arc::default()).serve(request) {
        GuestFleetResp::MetalComputeMultiResult { outputs, .. } => {
            assert_eq!(outputs[0].data, floats(&[19.0, 22.0, 43.0, 50.0]));
            assert_eq!(outputs[1].data, floats(&[19.0, 50.0]));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_job_that_metal_cannot_run_is_an_error_and_not_an_abort() {
    let changed: [fn(&mut MetalComputeJob); 8] = [
        |job| job.msl_source = "not Metal".into(),
        |job| job.fn_name = "absent".into(),
        |job| job.fn_name = "not_a_kernel".into(),
        |job| job.output_lens.clear(),
        |job| job.output_lens = vec![usize::MAX, 2],
        |job| job.output_lens = vec![1 << 24],
        |job| job.grid_dim = [4, 0, 1],
        |job| job.inputs = vec![Vec::new(); 31],
    ];
    assert!(run_metal_compute(&job()).is_ok());
    for (index, change) in changed.iter().enumerate() {
        let mut job = job();
        change(&mut job);
        assert!(
            matches!(run_metal_compute(&job), Err(FabricError::InvalidState(_))),
            "change {index}"
        );
    }
}

#[test]
fn inputs_of_unequal_length_are_refused() {
    for (a, b) in [(vec![0; 2], vec![0; 3]), (Vec::new(), Vec::new())] {
        let request = GuestFleetReq::MetalCompute {
            msl_source: VEC_ADD.into(),
            fn_name: "vec_add".into(),
            input_a_bits: a,
            input_b_bits: b,
        };
        assert!(matches!(
            session(&Arc::default()).serve(request),
            GuestFleetResp::Error { .. }
        ));
    }
}

#[test]
fn the_owner_of_the_mac_comes_first() {
    let gate = Arc::<ApplePreemptGate>::default();
    let session = session(&gate);
    let idle = ApplePreemptSnapshot {
        owner_hid_active: false,
        power_or_thermal_pressure: false,
        ..probe_apple_owner_preempt()
    };
    let active = ApplePreemptSnapshot {
        owner_hid_active: true,
        ..idle.clone()
    };
    gate.evaluate_and_gate(&active, [[1; 16]]).unwrap();
    assert!(matches!(
        session.serve(vec_add()),
        GuestFleetResp::Error { message } if message.contains("owner preemption")
    ));
    gate.evaluate_and_gate(&idle, []).unwrap();
    assert!(matches!(
        session.serve(vec_add()),
        GuestFleetResp::MetalComputeResult { .. }
    ));
}

#[test]
fn a_sandboxed_process_reaches_the_gpu() {
    let workspace = tempfile::tempdir().unwrap();
    fs::copy(
        std::env::current_exe().unwrap(),
        workspace.path().join("metal"),
    )
    .unwrap();
    let sandbox = ProbedSandbox::probe(workspace.path()).unwrap();
    let request = SandboxRequest {
        argv: vec![
            "./metal".into(),
            "--exact".into(),
            "a_guest_adds_two_vectors_on_the_apple_gpu".into(),
        ],
        env: BTreeMap::new(),
        workspace: workspace.path().into(),
        working_dir: PathBuf::new(),
        share_network: false,
    };
    let output = sandbox
        .command(
            GpuDispatchPath::TrustedPoolSandbox {
                sandbox: GpuSandbox::MacosSeatbelt,
            },
            &request,
        )
        .unwrap()
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
}
