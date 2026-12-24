//! Milestone M12-3 (`ExaDev/devlease#5`) verification suite:
//! - Contract tests (run on both Linux and macOS):
//!   1. Linux sysfs PCI + `/dev/{nvidia*,dri/renderD*,vfio}` scanning, VFIO / CUDA-ROCm / `virtio-gpu` builders
//!   2. `seccomp_unotify` ioctl policy, `ADDFD` validation, TOCTOU guard, and `KOBJECT_UEVENT` parser
//!   3. `/run/fabric/runtimes/*.sock` discovery, `minicbor` RPC framing, and real `SCM_RIGHTS` FD handoff
//!   4. Apple `ext.apple/metal-objc2`/`mlx`/`ane` runtimes, `IOKit` preemption gating, and Windows DirectML
//!   5. 2-phase `arbiter_epoch` + 4-step `resource_yield`/driver-C/R + pointer-ioctl VFIO fallback
//! - Live hardware probes (`#[ignore]`, env-gated):
//!   - `FABRIC_LIVE_DEVLEASE_LINUX=1` (NVIDIA GB10 / `/dev/nvidia*` + `/sys/bus/pci/devices` + netlink)
//!   - `FABRIC_LIVE_DEVLEASE_MACOS=1` (Apple Silicon Metal GPU + `IOKit` owner preemption)

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use devlease::apple_runtime::{
    AppleAcceleratorRuntime, AppleBackendKind, AppleMetalDeviceInfo, ApplePreemptGate,
    ApplePreemptSnapshot, AppleThermalState, APPLE_ANE_RUNTIME_ID, APPLE_METAL_RUNTIME_ID,
    APPLE_MLX_RUNTIME_ID,
};
use devlease::linux_devices::{
    parse_kobject_uevent, DecodedIoctl, IoctlAction, SeccompAddFdRequest, SeccompIoctlPolicy,
    SECCOMP_ADDFD_FLAG_SEND, SECCOMP_ADDFD_FLAG_SETFD,
};
use devlease::runtime_sock::{
    DirectMlDescriptor, WINDOWS_DIRECTML_LEGACY_ALIAS, WINDOWS_DIRECTML_RUNTIME_ID,
};
use devlease::sysfs_udev::{DisplayMode, UdevEvent};
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use fabric_schema::clock::BootTime;
use fabric_schema::identity::{EntityId, HostId};
use fabric_schema::runtime::{
    ArtifactRoot, AttestationProfile, LivenessAndIdleSource, MediaType, StatePresenterKind,
};
use fabric_traits::{
    ExecutionRuntime, FabricError, PreemptReason, RemoteDeviceTransport, RuntimeClaimSpec,
};

/// Contracts that need symbolic links, Unix sockets or file descriptors.
#[cfg(unix)]
mod unix {
    use std::fs;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream as StdUnixStream;
    use std::sync::Arc;

    use devlease::apple_runtime::{
        AppleAcceleratorRuntime, AppleBackendKind, ApplePreemptGate, APPLE_METAL_RUNTIME_ID,
    };
    use devlease::linux_devices::{
        build_cuda_descriptor, build_rocm_descriptor, build_vfio_descriptor,
        build_virtio_gpu_descriptor, scan_dev_nodes_in, scan_sysfs_pci_dir, AMD_ROCM_RUNTIME_ID,
        NVIDIA_CUDA_RUNTIME_ID,
    };
    use devlease::runtime_sock::{
        decode_cbor_frame, discover_runtime_sockets, encode_cbor_frame, recv_cas_direct_fds,
        runtime_socket_path, send_cas_direct_fds, CasDirectFdHeader, PluginRpcRequest,
        PluginRpcResponse,
    };
    use devlease::sysfs_udev::DisplayMode;
    use fabric_schema::identity::HostId;
    use fabric_schema::lease::Digest32;
    use fabric_schema::runtime::{RuntimeId, StatePresenterKind};
    use fabric_traits::ExecutionRuntime;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{UnixListener, UnixStream};

    #[test]
    fn gate_m12_linux_sysfs_pci_scan_dev_nodes_and_descriptors() {
        let dir = tempfile::tempdir().unwrap();
        let pci_root = dir.path().join("sys/bus/pci/devices");
        let dev_root = dir.path().join("dev");

        // Synthetic NVIDIA GPU with IOMMU group 12.
        let nv_dir = pci_root.join("000f:01:00.0");
        fs::create_dir_all(&nv_dir).unwrap();
        fs::write(nv_dir.join("vendor"), "0x10de\n").unwrap();
        fs::write(nv_dir.join("device"), "0x2e12\n").unwrap();
        fs::write(nv_dir.join("class"), "0x030000\n").unwrap();
        std::os::unix::fs::symlink("../../../../bus/pci/drivers/nvidia", nv_dir.join("driver"))
            .unwrap();
        std::os::unix::fs::symlink(
            "../../../../kernel/iommu_groups/12",
            nv_dir.join("iommu_group"),
        )
        .unwrap();

        // Synthetic AMD accelerator.
        let amd_dir = pci_root.join("0004:01:00.0");
        fs::create_dir_all(&amd_dir).unwrap();
        fs::write(amd_dir.join("vendor"), "0x1002\n").unwrap();
        fs::write(amd_dir.join("device"), "0x740c\n").unwrap();
        fs::write(amd_dir.join("class"), "0x120000\n").unwrap();

        // Synthetic /dev layout.
        fs::create_dir_all(dev_root.join("dri")).unwrap();
        fs::create_dir_all(dev_root.join("vfio")).unwrap();
        fs::write(dev_root.join("nvidia0"), b"").unwrap();
        fs::write(dev_root.join("nvidiactl"), b"").unwrap();
        fs::write(dev_root.join("dri/renderD128"), b"").unwrap();
        fs::write(dev_root.join("vfio/vfio"), b"").unwrap();
        fs::write(dev_root.join("vfio/12"), b"").unwrap();

        let pci = scan_sysfs_pci_dir(&pci_root).unwrap();
        assert_eq!(pci.len(), 2);
        let amd = &pci[0];
        let nv = &pci[1];
        assert!(amd.is_amd() && amd.is_display_or_accel());
        assert!(nv.is_nvidia() && nv.is_display_or_accel());
        assert_eq!(nv.driver.as_deref(), Some("nvidia"));
        assert_eq!(nv.iommu_group, Some(12));

        let (nvidia_nodes, dri_nodes, vfio_nodes) = scan_dev_nodes_in(&dev_root);
        assert_eq!(nvidia_nodes.len(), 2);
        assert_eq!(dri_nodes.len(), 1);
        assert_eq!(vfio_nodes.len(), 2);

        let vfio = build_vfio_descriptor(nv, &dev_root).unwrap();
        assert!(vfio.node_bound && vfio.reset_supported);
        assert!(vfio
            .vfio_group_path
            .as_deref()
            .unwrap()
            .ends_with("vfio/12"));

        let cuda = build_cuda_descriptor(
            "gpu-gb10-0",
            nv,
            128 * 1024 * 1024 * 1024,
            Some("580.178.04".into()),
            nvidia_nodes,
        )
        .unwrap();
        assert_eq!(cuda.runtime_id.as_str(), NVIDIA_CUDA_RUNTIME_ID);
        assert!(cuda.remoteable_rpc && cuda.pointer_ioctl_fallback_vfio);

        let rocm = build_rocm_descriptor(
            "gpu-mi250-0",
            amd,
            64 * 1024 * 1024 * 1024,
            Some("6.2".into()),
            dri_nodes,
        )
        .unwrap();
        assert_eq!(rocm.runtime_id.as_str(), AMD_ROCM_RUNTIME_ID);

        let microvm_gpu =
            build_virtio_gpu_descriptor(false, None, Some("/dev/dri/renderD128".into()));
        assert_eq!(microvm_gpu.mode, DisplayMode::VirtioGpu2dSw);
        assert!(microvm_gpu.virgl_3d_disabled && !microvm_gpu.dtls_srtp_required);

        let waypipe_gpu =
            build_virtio_gpu_descriptor(false, Some("/run/waypipe.sock".into()), None);
        assert_eq!(waypipe_gpu.mode, DisplayMode::WaypipeForward);
        assert_eq!(
            waypipe_gpu.waypipe_socket.as_deref(),
            Some("/run/waypipe.sock")
        );

        let cvm_gpu = build_virtio_gpu_descriptor(true, Some("/run/ignored.sock".into()), None);
        assert_eq!(cvm_gpu.mode, DisplayMode::CvmSwVkmsDtlsSrtp);
        assert!(cvm_gpu.virgl_3d_disabled && cvm_gpu.dtls_srtp_required);
        assert!(cvm_gpu.waypipe_socket.is_none());
    }

    #[tokio::test]
    async fn gate_m12_runtime_sock_discovery_cbor_and_cas_direct_scm_rights() {
        // 1. Real AF_UNIX socketpair zero-copy cas-direct SCM_RIGHTS FD handoff.
        let (tx_sock, rx_sock) = StdUnixStream::pair().unwrap();
        let mut tensor_file = tempfile::tempfile().unwrap();
        let payload = b"fabric-m12-cas-direct-metal-tensor-weights-v1";
        tensor_file.write_all(payload).unwrap();
        tensor_file.flush().unwrap();
        tensor_file.seek(SeekFrom::Start(0)).unwrap();
        let digest = Digest32(*blake3::hash(payload).as_bytes());

        let header = CasDirectFdHeader {
            digest,
            byte_len: payload.len() as u64,
            media_type: "application/vnd.apple.metal.library+cas".into(),
            read_only: true,
            fd_count: 1,
        };
        send_cas_direct_fds(&tx_sock, &header, &[tensor_file.as_fd()]).unwrap();

        let (rx_header, mut rx_fds) = recv_cas_direct_fds(&rx_sock, 4).unwrap();
        assert_eq!(rx_header, header);
        assert_eq!(rx_fds.len(), 1);
        let mut rx_file = fs::File::from(rx_fds.pop().unwrap());
        rx_file.seek(SeekFrom::Start(0)).unwrap();
        let mut read_back = Vec::new();
        rx_file.read_to_end(&mut read_back).unwrap();
        assert_eq!(read_back, payload);
        assert_eq!(Digest32(*blake3::hash(&read_back).as_bytes()), digest);

        // 2. Discovery + length-prefixed minicbor GetCapabilities RPC over AF_UNIX listener.
        let dir = tempfile::tempdir().unwrap();
        let rt_id = RuntimeId::new(APPLE_METAL_RUNTIME_ID).unwrap();
        let sock_path = runtime_socket_path(dir.path(), &rt_id);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let found = discover_runtime_sockets(dir.path()).unwrap();
        assert_eq!(found, vec![sock_path.clone()]);

        let gate = Arc::new(ApplePreemptGate::default());
        let rt = AppleAcceleratorRuntime::new(
            AppleBackendKind::MetalObjc2,
            HostId([7u8; 32]),
            None,
            gate,
            4,
        )
        .unwrap();
        let expected_caps = rt.capabilities().clone();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut len_buf = [0u8; 4];
            stream.read_exact(&mut len_buf).await.unwrap();
            let len = u32::from_be_bytes(len_buf) as usize;
            let mut full = Vec::with_capacity(4 + len);
            full.extend_from_slice(&len_buf);
            full.resize(4 + len, 0);
            stream.read_exact(&mut full[4..]).await.unwrap();
            let req: PluginRpcRequest = decode_cbor_frame(&full).unwrap();
            assert_eq!(req, PluginRpcRequest::GetCapabilities);
            let resp_frame =
                encode_cbor_frame(&PluginRpcResponse::Capabilities(expected_caps)).unwrap();
            stream.write_all(&resp_frame).await.unwrap();
            stream.flush().await.unwrap();
        });

        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        let req_frame = encode_cbor_frame(&PluginRpcRequest::GetCapabilities).unwrap();
        client.write_all(&req_frame).await.unwrap();
        client.flush().await.unwrap();
        let mut len_buf = [0u8; 4];
        client.read_exact(&mut len_buf).await.unwrap();
        let len = u32::from_be_bytes(len_buf) as usize;
        let mut full = Vec::with_capacity(4 + len);
        full.extend_from_slice(&len_buf);
        full.resize(4 + len, 0);
        client.read_exact(&mut full[4..]).await.unwrap();
        let resp: PluginRpcResponse = decode_cbor_frame(&full).unwrap();
        match resp {
            PluginRpcResponse::Capabilities(caps) => {
                assert_eq!(caps.runtime_id.as_str(), APPLE_METAL_RUNTIME_ID);
                assert_eq!(caps.state_presenters, vec![StatePresenterKind::CasDirect]);
            }
            other => panic!("unexpected response: {other:?}"),
        }
        server.await.unwrap();
    }
}

#[test]
fn gate_m12_seccomp_unotify_policy_and_kobject_uevent_parser() {
    let mut policy = SeccompIoctlPolicy::default();
    policy.allow_scalar(0x0000_0042);
    policy.deny_pointer_ioctl(0x0000_1234);
    policy.register_addfd_stub("gpu-0", [0xAB; 16]);

    assert_eq!(
        policy.evaluate_ioctl("gpu-0", 0x0000_0042),
        IoctlAction::AllowScalar
    );
    assert_eq!(
        policy.evaluate_ioctl("gpu-0", 0x0000_0099),
        IoctlAction::TrapAddFd {
            stable_stub_id: [0xAB; 16]
        }
    );
    assert!(matches!(
        policy.evaluate_ioctl("gpu-0", 0x0000_1234),
        IoctlAction::FailClosedNodeBound { .. }
    ));
    let ptr_ioc = 0xC050_2100;
    assert!(DecodedIoctl::decode(ptr_ioc).carries_user_pointer());
    assert!(matches!(
        policy.evaluate_ioctl("gpu-0", ptr_ioc),
        IoctlAction::FailClosedNodeBound { .. }
    ));
    // Unregistered device fails closed on unknown ioctl.
    assert!(matches!(
        policy.evaluate_ioctl("gpu-unknown", 0x0000_0099),
        IoctlAction::FailClosedNodeBound { .. }
    ));

    SeccompIoctlPolicy::verify_notif_id_valid(77, 77).unwrap();
    assert!(SeccompIoctlPolicy::verify_notif_id_valid(77, 78).is_err());

    SeccompAddFdRequest {
        notif_id: 1,
        src_fd: 5,
        new_fd: 10,
        new_fd_flags: 0,
        flags: SECCOMP_ADDFD_FLAG_SETFD | SECCOMP_ADDFD_FLAG_SEND,
    }
    .validate()
    .unwrap();
    assert!(SeccompAddFdRequest {
        notif_id: 0,
        src_fd: 5,
        new_fd: 0,
        new_fd_flags: 0,
        flags: SECCOMP_ADDFD_FLAG_SEND,
    }
    .validate()
    .is_err());

    let add_raw = b"add@/devices/pci000f:00/000f:01:00.0\0ACTION=add\0DEVPATH=/devices/pci000f:00/000f:01:00.0\0SUBSYSTEM=pci\0DRIVER=nvidia\0PCI_SLOT_NAME=000f:01:00.0\0DEVNAME=nvidia0\0SEQNUM=42\0";
    let ev = parse_kobject_uevent(add_raw).unwrap();
    assert_eq!(ev.action, "add");
    assert_eq!(ev.driver.as_deref(), Some("nvidia"));
    assert_eq!(ev.pci_slot_name.as_deref(), Some("000f:01:00.0"));
    assert_eq!(ev.seqnum, Some(42));
    assert!(matches!(
        ev.to_udev_event(),
        Some(UdevEvent::Add {
            topology_seq: 42,
            ..
        })
    ));

    let rm_raw = b"remove@/devices/pci000f:00/000f:01:00.0\0ACTION=remove\0DEVPATH=/devices/pci000f:00/000f:01:00.0\0SUBSYSTEM=pci\0PCI_SLOT_NAME=000f:01:00.0\0SEQNUM=43\0";
    let rm = parse_kobject_uevent(rm_raw).unwrap();
    assert!(matches!(
        rm.to_udev_event(),
        Some(UdevEvent::Remove {
            topology_seq: 43,
            ..
        })
    ));
}

#[tokio::test]
async fn gate_m12_apple_runtimes_iokit_preempt_and_windows_directml() {
    let gate = Arc::new(ApplePreemptGate::default());
    let host_id = HostId([0x42; 32]);
    let metal_info = AppleMetalDeviceInfo {
        name: "Apple M3 Max".into(),
        registry_id: 0x1000_0042,
        unified_memory: true,
        recommended_max_working_set_bytes: 48 * 1024 * 1024 * 1024,
        is_low_power: false,
        is_headless: false,
        is_removable: false,
    };

    for (backend, expected_id) in [
        (AppleBackendKind::MetalObjc2, APPLE_METAL_RUNTIME_ID),
        (AppleBackendKind::Mlx, APPLE_MLX_RUNTIME_ID),
        (AppleBackendKind::Ane, APPLE_ANE_RUNTIME_ID),
    ] {
        let rt = AppleAcceleratorRuntime::new(
            backend,
            host_id,
            Some(metal_info.clone()),
            Arc::clone(&gate),
            4,
        )
        .unwrap();
        assert_eq!(rt.capabilities().runtime_id.as_str(), expected_id);

        let session_id = [0x11; 16];
        let spec = RuntimeClaimSpec {
            session_id,
            entity_id: EntityId([0x22; 32]),
            runtime_id: rt.capabilities().runtime_id.clone(),
            artifact_root: ArtifactRoot {
                root_hash: [0x33; 32],
                media_type: MediaType(backend.media_type_str().into()),
                size_bytes: 4096,
                manifest_cbor: b"\xa0".to_vec(),
                boot_payload: None,
                extra: BTreeMap::new(),
            },
            presenter_kind: StatePresenterKind::CasDirect,
            liveness_source: LivenessAndIdleSource::RuntimeReported,
            attestation_profile: AttestationProfile::SignedWorkerQuote,
            vcpus: 4,
            memory_bytes: 4 * 1024 * 1024 * 1024,
            extra: BTreeMap::new(),
        };
        let handle = rt.claim(spec.clone()).await.unwrap();
        let claimed = rt.instance_status(&handle).await.unwrap();
        assert_eq!((claimed.active_vcpus, claimed.memory_bytes), (4, 4 << 30));
        rt.resize(&handle, 8, 8 * 1024 * 1024 * 1024).await.unwrap();
        let resized = rt.instance_status(&handle).await.unwrap();
        assert_eq!(resized.session_id, session_id);
        assert_eq!((resized.active_vcpus, resized.memory_bytes), (8, 8 << 30));

        // Owner HID activity pauses active leases and blocks new claims/resizes.
        let hid_snap = ApplePreemptSnapshot {
            is_macos: true,
            hid_idle_ns: Some(1_000_000_000),
            thermal_state: AppleThermalState::Nominal,
            low_power_mode: false,
            on_battery: false,
            battery_percent: Some(95),
            owner_hid_active: true,
            power_or_thermal_pressure: false,
        };
        assert_eq!(
            rt.apply_preempt_snapshot(&hid_snap).unwrap(),
            Some(PreemptReason::OwnerInputActivity)
        );
        assert!(gate.is_paused(session_id).unwrap());
        assert!(matches!(
            rt.claim(spec.clone()).await,
            Err(FabricError::HeldNodeBound(_))
        ));
        assert!(matches!(
            rt.resize(&handle, 2, 1024).await,
            Err(FabricError::HeldNodeBound(_))
        ));

        // Thermal/battery pressure keeps leases preempted.
        let thermal_snap = ApplePreemptSnapshot {
            is_macos: true,
            hid_idle_ns: Some(120_000_000_000),
            thermal_state: AppleThermalState::Serious,
            low_power_mode: true,
            on_battery: true,
            battery_percent: Some(12),
            owner_hid_active: false,
            power_or_thermal_pressure: true,
        };
        assert_eq!(
            rt.apply_preempt_snapshot(&thermal_snap).unwrap(),
            Some(PreemptReason::BatteryOrThermalBudget)
        );

        // Clear snapshot unpauses cleanly.
        let clear_snap = ApplePreemptSnapshot {
            is_macos: true,
            hid_idle_ns: Some(120_000_000_000),
            thermal_state: AppleThermalState::Nominal,
            low_power_mode: false,
            on_battery: false,
            battery_percent: Some(100),
            owner_hid_active: false,
            power_or_thermal_pressure: false,
        };
        assert_eq!(rt.apply_preempt_snapshot(&clear_snap).unwrap(), None);
        assert!(!gate.is_paused(session_id).unwrap());
        let ckpt = rt.checkpoint(&handle).await.unwrap();
        assert_ne!(ckpt.cas_root.0, [0u8; 32]);
        rt.quiesce(&handle).await.unwrap();
        assert!(matches!(
            rt.instance_status(&handle).await,
            Err(FabricError::NotFound(_))
        ));
    }

    // Windows DirectML descriptor contract.
    assert!(DirectMlDescriptor::from_endpoint("linux://bad", "GPU", 0, 0, 0).is_err());
    let dml = DirectMlDescriptor::from_endpoint(
        "windows://local/dml0",
        "NVIDIA RTX 4090",
        0x0001_0000_0000_0042,
        24 * 1024 * 1024 * 1024,
        32 * 1024 * 1024 * 1024,
    )
    .unwrap();
    let caps = dml.capabilities();
    assert_eq!(caps.runtime_id.as_str(), WINDOWS_DIRECTML_RUNTIME_ID);
    assert_eq!(
        caps.extra.get("legacy_alias").map(Vec::as_slice),
        Some(WINDOWS_DIRECTML_LEGACY_ALIAS.as_bytes())
    );
    assert_eq!(caps.state_presenters, vec![StatePresenterKind::CasDirect]);
}

#[tokio::test]
async fn gate_m12_two_phase_arbiter_epoch_and_four_step_yield() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    let spec = RegisteredDeviceSpec {
        device_id: "gpu-gb10-0".into(),
        pci_bdf: "000f:01:00.0".into(),
        driver: "nvidia".into(),
        display_mode: DisplayMode::VirtioGpu2dSw,
        vram_bytes: 128 * 1024 * 1024 * 1024,
        sriov_slices: 1,
        hw_cc_gpu: false,
        checkpointable: true,
        node_bound: false,
        pointer_ioctls: BTreeSet::from([0xC050_2100]),
    };
    engine.register_device(spec).unwrap();

    let session_id = [0x88; 16];
    let att = engine.open_stub("gpu-gb10-0", 1).await.unwrap();
    engine.attach_remote(session_id, &att).await.unwrap();

    let t0 = BootTime::from_millis(50_000);
    let (epoch, seq) = engine
        .begin_topology_change(session_id, "gpu-gb10-0", t0, 5_000)
        .unwrap();
    assert_eq!((epoch, seq), (1, 1));
    assert!(matches!(
        engine
            .detach_at_boot(session_id, "gpu-gb10-0", t0.saturating_add_ms(500))
            .await,
        Err(FabricError::InvalidState(_))
    ));
    engine
        .ack_topology(session_id, "gpu-gb10-0", epoch, seq)
        .unwrap();
    engine
        .detach_at_boot(session_id, "gpu-gb10-0", t0.saturating_add_ms(500))
        .await
        .unwrap();

    let digest = engine
        .run_four_step_yield_cr(session_id, "gpu-gb10-0", true)
        .await
        .unwrap();
    assert_ne!(digest.0, [0u8; 32]);
    let yields = engine.handler().yield_events().unwrap();
    assert_eq!(yields.len(), 4);
    assert!(matches!(
        engine
            .reject_pointer_ioctl_to_node_bound("gpu-gb10-0", 0xC050_2100)
            .await,
        Err(FabricError::PointerIoctlFallback(_))
    ));
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "live Linux NVIDIA/sysfs hardware probe (requires FABRIC_LIVE_DEVLEASE_LINUX=1)"]
fn live_probe_linux_nvidia_and_sysfs() {
    assert_eq!(
        std::env::var("FABRIC_LIVE_DEVLEASE_LINUX").as_deref(),
        Ok("1"),
        "set FABRIC_LIVE_DEVLEASE_LINUX=1 to run live Linux probe"
    );

    let inv = devlease::linux_devices::scan_linux_host_devices().unwrap();
    println!(
        "LIVE_LINUX_INVENTORY pci_total={} nvidia_nodes={:?} dri_render_nodes={:?} vfio_nodes={:?}",
        inv.pci_devices.len(),
        inv.nvidia_nodes,
        inv.dri_render_nodes,
        inv.vfio_nodes
    );
    for dev in inv.accelerators() {
        println!(
            "LIVE_LINUX_ACCEL bdf={} vendor={} device={} class={} driver={:?} iommu_group={:?}",
            dev.bdf, dev.vendor_id, dev.device_id, dev.class_code, dev.driver, dev.iommu_group
        );
    }
    assert!(!inv.pci_devices.is_empty(), "expected live PCI devices");
    let nv = inv
        .accelerators()
        .into_iter()
        .find(|d| d.is_nvidia())
        .expect("expected live NVIDIA GPU in /sys/bus/pci/devices");
    assert!(
        inv.nvidia_nodes.iter().any(|n| n.ends_with("/nvidia0")),
        "expected /dev/nvidia0"
    );

    let vfio = devlease::build_vfio_descriptor(nv, std::path::Path::new("/dev")).unwrap();
    let cuda = devlease::build_cuda_descriptor("gpu-live-0", nv, 0, None, inv.nvidia_nodes.clone())
        .unwrap();
    println!("LIVE_LINUX_VFIO {vfio:?}");
    println!("LIVE_LINUX_CUDA {cuda:?}");

    let nl = devlease::linux_devices::NetlinkUeventSocket::bind_kernel_uevents().unwrap();
    let maybe_ev = nl.try_recv_event().unwrap();
    println!("LIVE_LINUX_NETLINK bound=ok initial_event={maybe_ev:?}");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "live macOS Metal/IOKit hardware probe (requires FABRIC_LIVE_DEVLEASE_MACOS=1)"]
fn live_probe_macos_metal_and_iokit_preempt() {
    assert_eq!(
        std::env::var("FABRIC_LIVE_DEVLEASE_MACOS").as_deref(),
        Ok("1"),
        "set FABRIC_LIVE_DEVLEASE_MACOS=1 to run live macOS probe"
    );

    let metal = devlease::apple_runtime::probe_metal_device()
        .expect("expected live Apple Silicon Metal GPU device");
    println!("LIVE_MACOS_METAL {metal:?}");
    assert!(!metal.name.is_empty());
    assert!(metal.recommended_max_working_set_bytes > 0);

    let preempt = devlease::apple_runtime::probe_apple_owner_preempt();
    println!("LIVE_MACOS_IOKIT_PREEMPT {preempt:?}");
    assert!(preempt.is_macos);
    if let Some(pct) = preempt.battery_percent {
        assert!(pct <= 100);
    }

    let gate = Arc::new(ApplePreemptGate::default());
    let rt = AppleAcceleratorRuntime::new(
        AppleBackendKind::MetalObjc2,
        HostId([1u8; 32]),
        Some(metal),
        gate,
        4,
    )
    .unwrap();
    assert_eq!(
        rt.capabilities().runtime_id.as_str(),
        APPLE_METAL_RUNTIME_ID
    );
    println!(
        "LIVE_MACOS_RUNTIME id={} presenters={:?}",
        rt.capabilities().runtime_id.as_str(),
        rt.capabilities().state_presenters
    );
}
