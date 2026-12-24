//! The GPU dispatch policy: which path carries a workload, on which host, and when none may.

use std::io::Cursor;

use devlease::gpu_policy::{
    classify_cuda_elf, decide_gpu_dispatch, CudaApiSurface, GpuApi, GpuBinding, GpuOffer,
    GpuSession, GpuWorkload, NODE_BOUND_CUDA_MARKERS,
};
use fabric_schema::gpu::{GpuDispatchDecision, GpuDispatchPath, GpuDispatchRefusal, GpuSandbox};
use fabric_schema::identity::HostId;
use fabric_schema::runtime::{
    AttestationProfile, CheckpointAbi, IsolationClass, LivenessAndIdleSource, RuntimeCapabilities,
    RuntimeId,
};

const GIB: u64 = 1 << 30;
const SESSION_HOST: HostId = HostId([9; 32]);
const EXPLICIT: GpuWorkload = GpuWorkload::Cuda(CudaApiSurface::ExplicitCopy);
const FULL_STACK: GpuWorkload = GpuWorkload::Cuda(CudaApiSurface::FullStack);
const BWRAP: GpuBinding = GpuBinding::HostDriver {
    sandbox: Some(GpuSandbox::LinuxBubblewrap),
};
const SEATBELT: GpuBinding = GpuBinding::HostDriver {
    sandbox: Some(GpuSandbox::MacosSeatbelt),
};
const NO_SANDBOX: GpuBinding = GpuBinding::HostDriver { sandbox: None };
const VFIO: GpuBinding = GpuBinding::VfioPci { attested: false };
const ATTESTED_VFIO: GpuBinding = GpuBinding::VfioPci { attested: true };

fn runtime(id: &str) -> RuntimeCapabilities {
    RuntimeCapabilities {
        runtime_id: RuntimeId::new(id).unwrap(),
        supported_media_types: Vec::new(),
        state_presenters: Vec::new(),
        liveness_and_idle_source: LivenessAndIdleSource::HostFlowAndProxy,
        attestation_profile: AttestationProfile::SignedArtifactOnly,
        max_concurrent_claims: 1,
        extra: Default::default(),
    }
}

fn migratable() -> RuntimeCapabilities {
    runtime(RuntimeId::CORE_KVM).with_checkpoint_abi(CheckpointAbi::KvmDirtyRam)
}

fn session<'a>(
    runtime: &'a RuntimeCapabilities,
    attestation: &'a AttestationProfile,
) -> GpuSession<'a> {
    GpuSession {
        host_id: SESSION_HOST,
        runtime,
        attestation,
        pool_trusted: true,
        native_opt_in: false,
        confidential_state_importable: false,
    }
}

fn offer(host: u8, api: GpuApi, binding: GpuBinding) -> GpuOffer {
    GpuOffer {
        host_id: HostId([host; 32]),
        api,
        binding,
        free_vram_bytes: 8 * GIB,
        inflight: 0,
    }
}

fn to(host: u8, path: GpuDispatchPath) -> GpuDispatchDecision {
    GpuDispatchDecision::Dispatch {
        device_host: HostId([host; 32]),
        path,
    }
}

const fn refused(reason: GpuDispatchRefusal) -> GpuDispatchDecision {
    GpuDispatchDecision::Refuse { reason }
}

fn sandboxed(host: u8, sandbox: GpuSandbox) -> GpuDispatchDecision {
    to(host, GpuDispatchPath::TrustedPoolSandbox { sandbox })
}

#[test]
fn each_workload_takes_its_own_path() {
    let runtime = migratable();
    let signed = AttestationProfile::SignedArtifactOnly;
    let session = session(&runtime, &signed);
    let offers = [
        offer(1, GpuApi::Cuda, BWRAP),
        offer(2, GpuApi::Cuda, VFIO),
        offer(3, GpuApi::Metal, SEATBELT),
    ];
    let decide = |workload| decide_gpu_dispatch(workload, GIB, &session, &offers).unwrap();

    assert_eq!(decide(EXPLICIT), to(1, GpuDispatchPath::CudaApiRemoting));
    assert_eq!(
        decide(FULL_STACK),
        to(2, GpuDispatchPath::NodeBoundVfioMigration)
    );
    assert_eq!(
        decide(GpuWorkload::MetalCompute),
        to(3, GpuDispatchPath::MetalComputeRpc)
    );
    assert_eq!(
        decide(GpuWorkload::MetalProcess),
        refused(GpuDispatchRefusal::PoolNotTrusted)
    );
}

#[test]
fn an_opted_in_workload_of_a_trusted_pool_is_sandboxed_on_the_shared_gpu() {
    let runtime = migratable();
    let signed = AttestationProfile::SignedArtifactOnly;
    let session = GpuSession {
        native_opt_in: true,
        ..session(&runtime, &signed)
    };
    let offers = [
        offer(1, GpuApi::Cuda, NO_SANDBOX),
        offer(2, GpuApi::Cuda, BWRAP),
        offer(3, GpuApi::Metal, SEATBELT),
        offer(4, GpuApi::Cuda, VFIO),
    ];
    for workload in [EXPLICIT, FULL_STACK] {
        assert_eq!(
            decide_gpu_dispatch(workload, GIB, &session, &offers).unwrap(),
            sandboxed(2, GpuSandbox::LinuxBubblewrap)
        );
    }
    assert_eq!(
        decide_gpu_dispatch(GpuWorkload::MetalProcess, GIB, &session, &offers).unwrap(),
        sandboxed(3, GpuSandbox::MacosSeatbelt)
    );
    assert_eq!(
        decide_gpu_dispatch(GpuWorkload::MetalCompute, GIB, &session, &offers).unwrap(),
        to(3, GpuDispatchPath::MetalComputeRpc)
    );
}

#[test]
fn a_shared_gpu_is_refused_unless_every_condition_of_the_sandbox_holds() {
    let runtime = runtime(RuntimeId::CORE_VMM);
    let signed = AttestationProfile::SignedArtifactOnly;
    let worker = AttestationProfile::SignedWorkerQuote;
    let allowed = GpuSession {
        native_opt_in: true,
        ..session(&runtime, &signed)
    };
    let decide = |session: &GpuSession<'_>, binding| {
        decide_gpu_dispatch(FULL_STACK, GIB, session, &[offer(1, GpuApi::Cuda, binding)]).unwrap()
    };

    assert_eq!(
        decide(&allowed, BWRAP),
        sandboxed(1, GpuSandbox::LinuxBubblewrap)
    );
    assert_eq!(
        decide(&allowed, NO_SANDBOX),
        refused(GpuDispatchRefusal::SandboxUnavailable)
    );
    for session in [
        GpuSession {
            native_opt_in: false,
            ..allowed
        },
        GpuSession {
            pool_trusted: false,
            ..allowed
        },
        GpuSession {
            attestation: &worker,
            ..allowed
        },
    ] {
        for binding in [BWRAP, NO_SANDBOX] {
            assert_eq!(
                decide(&session, binding),
                refused(GpuDispatchRefusal::PoolNotTrusted),
                "{session:?}"
            );
        }
    }
}

#[test]
fn a_confidential_workload_only_reaches_an_attested_passthrough_device() {
    let runtime = migratable();
    let as_cvm = migratable().with_isolation_class(IsolationClass::ConfidentialVm);
    let signed = AttestationProfile::SignedArtifactOnly;
    let tee = AttestationProfile::HardwareTeeQuote {
        tee_kind: "sev-snp".into(),
    };
    let exposed = [
        offer(1, GpuApi::Cuda, BWRAP),
        offer(2, GpuApi::Cuda, VFIO),
        offer(3, GpuApi::Metal, SEATBELT),
    ];
    let mut attested = exposed.to_vec();
    attested.push(offer(4, GpuApi::Cuda, ATTESTED_VFIO));

    for (runtime, attestation) in [(&runtime, &tee), (&as_cvm, &signed)] {
        let importable = GpuSession {
            native_opt_in: true,
            confidential_state_importable: true,
            ..session(runtime, attestation)
        };
        for workload in [
            EXPLICIT,
            FULL_STACK,
            GpuWorkload::MetalCompute,
            GpuWorkload::MetalProcess,
        ] {
            assert_eq!(
                decide_gpu_dispatch(workload, GIB, &importable, &exposed).unwrap(),
                refused(GpuDispatchRefusal::ConfidentialWorkload)
            );
        }
        for workload in [EXPLICIT, FULL_STACK] {
            assert_eq!(
                decide_gpu_dispatch(workload, GIB, &importable, &attested).unwrap(),
                to(4, GpuDispatchPath::NodeBoundVfioMigration)
            );
        }
        let pinned = GpuSession {
            confidential_state_importable: false,
            ..importable
        };
        assert_eq!(
            decide_gpu_dispatch(FULL_STACK, GIB, &pinned, &attested).unwrap(),
            refused(GpuDispatchRefusal::ConfidentialWorkload)
        );
        let already_there = GpuSession {
            host_id: HostId([4; 32]),
            ..pinned
        };
        assert_eq!(
            decide_gpu_dispatch(FULL_STACK, GIB, &already_there, &attested).unwrap(),
            to(4, GpuDispatchPath::NodeBoundVfioMigration)
        );
    }
}

#[test]
fn only_a_migratable_kvm_guest_moves_to_a_passthrough_device() {
    let signed = AttestationProfile::SignedArtifactOnly;
    let offers = [offer(1, GpuApi::Cuda, VFIO)];
    let moves = to(1, GpuDispatchPath::NodeBoundVfioMigration);
    let stays = refused(GpuDispatchRefusal::NoEligibleDevice);
    for (runtime, expected) in [
        (migratable(), moves),
        (migratable().with_same_host_restore_only(true), stays),
        (runtime(RuntimeId::CORE_KVM), stays),
        (
            runtime(RuntimeId::CORE_VMM).with_checkpoint_abi(CheckpointAbi::UnifiedArm64Vmm),
            stays,
        ),
        (runtime(RuntimeId::CORE_VZ), stays),
    ] {
        assert_eq!(
            decide_gpu_dispatch(FULL_STACK, GIB, &session(&runtime, &signed), &offers).unwrap(),
            expected,
            "{runtime:?}"
        );
    }
    let fixed = runtime(RuntimeId::CORE_KVM);
    let local = GpuSession {
        host_id: HostId([1; 32]),
        ..session(&fixed, &signed)
    };
    assert_eq!(
        decide_gpu_dispatch(FULL_STACK, GIB, &local, &offers).unwrap(),
        moves
    );
}

#[test]
fn the_least_loaded_host_with_enough_memory_wins_whatever_the_order_of_offers() {
    let runtime = migratable();
    let signed = AttestationProfile::SignedArtifactOnly;
    let session = session(&runtime, &signed);
    let host = |id, inflight, free| GpuOffer {
        inflight,
        free_vram_bytes: free * GIB,
        ..offer(id, GpuApi::Cuda, NO_SANDBOX)
    };
    let mut offers = vec![
        host(1, 0, 1),
        host(2, 1, 64),
        host(5, 0, 8),
        host(4, 0, 16),
        host(3, 0, 16),
    ];
    let expected = to(3, GpuDispatchPath::CudaApiRemoting);
    for _ in 0..offers.len() {
        offers.rotate_left(1);
        assert_eq!(
            decide_gpu_dispatch(EXPLICIT, 2 * GIB, &session, &offers).unwrap(),
            expected
        );
    }
    assert_eq!(
        decide_gpu_dispatch(EXPLICIT, 65 * GIB, &session, &offers).unwrap(),
        refused(GpuDispatchRefusal::NoEligibleDevice)
    );
}

#[test]
fn a_malformed_capability_is_an_error_and_not_a_guess() {
    let mut runtime = migratable();
    runtime.extra.insert(
        fabric_schema::runtime::ISOLATION_CLASS_EXTRA_KEY.into(),
        vec![0xff],
    );
    let signed = AttestationProfile::SignedArtifactOnly;
    assert!(decide_gpu_dispatch(
        EXPLICIT,
        GIB,
        &session(&runtime, &signed),
        &[offer(1, GpuApi::Cuda, NO_SANDBOX)]
    )
    .is_err());
}

#[test]
fn an_executable_is_classified_by_declaration_then_by_its_symbols() {
    let classify =
        |declared, bytes: &[u8]| classify_cuda_elf(declared, Cursor::new(bytes)).unwrap();
    let elf = |body: &str| [b"\x7fELF".as_slice(), &[0; 70_000], body.as_bytes()].concat();

    assert_eq!(
        classify(false, &elf("cuMemcpyHtoD_v2 cuLaunchKernel")),
        CudaApiSurface::ExplicitCopy
    );
    for marker in NODE_BOUND_CUDA_MARKERS {
        assert_eq!(
            classify(false, &elf(marker)),
            CudaApiSurface::FullStack,
            "{marker}"
        );
        assert_eq!(
            classify(false, format!("#!/bin/sh\n# {marker}").as_bytes()),
            CudaApiSurface::ExplicitCopy
        );
    }
    assert_eq!(classify(true, b""), CudaApiSurface::FullStack);
}
