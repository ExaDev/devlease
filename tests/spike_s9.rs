//! Spike S9 verification suite for `devlease`:
//! 1. Synthetic `/sys` & `udev`, rename-safe `/dev/*` stubs, 2D/SW & CVM display policy
//! 2. 2-phase `topology_changed` -> `topology_ack` (0 un-acked FD yanks) & HRW gang coordination
//! 3. 4-step `resource_yield`/driver-C/R, dormant hold blocking, & fail-closed pointer-`ioctl` with a node-bound next open

use std::collections::BTreeSet;

use devlease::sysfs_udev::{DisplayMode, SysfsUdevRegistry, UdevEvent};
use devlease::topology::HrwGangCoordinator;
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_traits::{FabricError, NodeBoundHandler, RemoteDeviceTransport};

fn test_spec(device_id: &str, pointer_ioctls: &[u64]) -> RegisteredDeviceSpec {
    RegisteredDeviceSpec {
        device_id: device_id.to_string(),
        pci_bdf: "0000:41:00.0".to_string(),
        driver: "nvidia".to_string(),
        display_mode: DisplayMode::VirtioGpu2dSw,
        vram_bytes: 24 * 1024 * 1024 * 1024,
        sriov_slices: 4,
        hw_cc_gpu: false,
        checkpointable: true,
        node_bound: false,
        pointer_ioctls: pointer_ioctls.iter().copied().collect::<BTreeSet<_>>(),
    }
}

#[tokio::test]
async fn spike_s9_synthetic_sysfs_udev_rename_safe_stubs_and_display_policy() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    let spec = test_spec("gpu-h100-0", &[0x4008_4601]);
    let desc = engine.register_device(spec).unwrap();
    assert_eq!(desc.sys_path, "/sys/bus/pci/devices/0000:41:00.0");
    assert_eq!(desc.dev_node_path, "/dev/fabric-dev-gpu-h100-0");

    let metrics = engine.enumerate().await.unwrap();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0].sriov_slices, 4);

    let att = engine.open_stub("gpu-h100-0", 1).await.unwrap();
    assert_eq!(att.arbiter_epoch, 1);

    // Rename stub alias while preserving immutable logical_id handle.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fabric/devlease/stub");
    hasher.update(b"gpu-h100-0");
    hasher.update(&1u64.to_le_bytes());
    let mut logical_id = [0u8; 16];
    logical_id.copy_from_slice(&hasher.finalize().as_bytes()[0..16]);

    let renamed = engine
        .rename_device_stub(logical_id, "/dev/dri/renderD129")
        .unwrap();
    assert_eq!(renamed.current_alias, "/dev/dri/renderD129");
    assert_eq!(renamed.rename_generation, 1);
    assert_eq!(
        engine.resolve_stub(logical_id).unwrap().stable_dev_node,
        "/dev/fabric-dev-gpu-h100-0"
    );

    // MicroVM vs CVM display security posture: host 3D command-stream stays disabled.
    let microvm_disp = SysfsUdevRegistry::select_display_mode(false, false);
    let cvm_disp = SysfsUdevRegistry::select_display_mode(true, true);
    let waypipe_disp = SysfsUdevRegistry::select_display_mode(false, true);
    assert_eq!(microvm_disp, DisplayMode::VirtioGpu2dSw);
    assert_eq!(cvm_disp, DisplayMode::CvmSwVkmsDtlsSrtp);
    assert_eq!(waypipe_disp, DisplayMode::WaypipeForward);
    assert!(microvm_disp.host_3d_command_stream_disabled());
    assert!(cvm_disp.host_3d_command_stream_disabled());

    let events = engine.udev_events().unwrap();
    assert!(matches!(events.first(), Some(UdevEvent::Add { .. })));
    assert!(matches!(events.last(), Some(UdevEvent::Rename { .. })));
}

#[tokio::test]
async fn spike_s9_two_phase_topology_ack_zero_unacked_yanks_and_malleable_hrw_gang() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    engine.register_device(test_spec("gpu-l4-0", &[])).unwrap();

    let session_id = [0x99u8; 16];
    let att = engine.open_stub("gpu-l4-0", 1).await.unwrap();
    engine.attach_remote(session_id, &att).await.unwrap();

    // Begin 2-phase topology transition with 5000ms grace TTL.
    let start = BootTime::from_millis(10_000);
    let (epoch, seq) = engine
        .begin_topology_change(session_id, "gpu-l4-0", start, 5_000)
        .unwrap();
    assert_eq!((epoch, seq), (1, 1));

    // A device on its way out takes no new holder.
    assert!(matches!(
        engine.open_stub("gpu-l4-0", 1).await,
        Err(FabricError::InvalidState(_))
    ));

    // Attempting premature un-acked FD yank before grace_ttl_ms expires is blocked!
    let too_early = start.saturating_add_ms(1_000);
    assert!(matches!(
        engine
            .detach_at_boot(session_id, "gpu-l4-0", too_early)
            .await,
        Err(FabricError::InvalidState(_))
    ));

    // After explicit topology_ack, detach succeeds immediately inside grace_ttl_ms.
    engine
        .ack_topology(session_id, "gpu-l4-0", epoch, seq)
        .unwrap();
    engine
        .detach_at_boot(session_id, "gpu-l4-0", too_early)
        .await
        .unwrap();

    // Un-acked FD yank is ALSO permitted only after grace_ttl_ms expires on CLOCK_BOOTTIME.
    let (_, next_seq) = engine
        .begin_topology_change(session_id, "gpu-l4-0", start, 5_000)
        .unwrap();
    assert_eq!(next_seq, 2);
    let past_ttl = start.saturating_add_ms(5_000);
    engine
        .detach_at_boot(session_id, "gpu-l4-0", past_ttl)
        .await
        .unwrap();

    // Malleable HRW gang coordinator tracks epochs cleanly across hot-add / hot-remove.
    let h1 = HostId([1u8; 32]);
    let h2 = HostId([2u8; 32]);
    let h3 = HostId([3u8; 32]);
    let mut gang = HrwGangCoordinator::new([0x55u8; 16], vec![h1, h2]);
    assert_eq!(gang.epoch, 1);
    assert_eq!(gang.hot_add(h3), 2);
    assert_eq!(gang.rank_members(gang.epoch).len(), 3);
    assert_eq!(gang.hot_remove(h2), 3);
    assert_eq!(gang.rank_members(gang.epoch).len(), 2);
}

#[tokio::test]
async fn spike_s9_four_step_resource_yield_dormant_hold_and_pointer_ioctl_vfio_fallback() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    engine
        .register_device(test_spec("gpu-a100-0", &[0x1234_5678]))
        .unwrap();

    let session_id = [0x77u8; 16];
    let att = engine.open_stub("gpu-a100-0", 1).await.unwrap();
    engine.attach_remote(session_id, &att).await.unwrap();

    // 4-step resource_yield / driver-C/R completes and records all 4 phases cleanly.
    let cr_digest = engine
        .run_four_step_yield_cr(session_id, "gpu-a100-0", true)
        .await
        .unwrap();
    assert_ne!(cr_digest.0, [0u8; 32]);
    let yields = engine.handler().yield_events().unwrap();
    assert!(yields
        .iter()
        .any(|(_, phase)| phase == "pause-and-drain-queues"));
    assert!(yields.iter().any(|(_, phase)| phase == "driver-checkpoint"));
    assert!(yields.iter().any(|(_, phase)| phase == "detach-and-rebind"));
    assert!(yields
        .iter()
        .any(|(_, phase)| phase == "resume-or-reattach"));

    // Scalar non-pointer ioctl succeeds cleanly.
    engine
        .reject_pointer_ioctl_to_node_bound("gpu-a100-0", 0x0000_0042)
        .await
        .unwrap();

    // Pointer-bearing ioctl only fails: the session keeps running without the device.
    let err = engine
        .reject_pointer_ioctl_to_node_bound("gpu-a100-0", 0x1234_5678)
        .await
        .unwrap_err();
    assert!(matches!(err, FabricError::PointerIoctlFallback(_)));
    assert_eq!(
        engine
            .handler()
            .vfio_state(session_id, "0000:41:00.0")
            .unwrap(),
        None
    );
    assert!(!engine
        .handler()
        .block_dormant_if_held(session_id)
        .await
        .unwrap());

    // The next open is node-bound, and its session blocks Dormant transition until evacuated.
    let att = engine.open_stub("gpu-a100-0", 1).await.unwrap();
    assert!(att.node_bound);
    engine.attach_remote(session_id, &att).await.unwrap();
    assert!(engine
        .handler()
        .block_dormant_if_held(session_id)
        .await
        .unwrap());

    let target_host = HostId([0xaa; 32]);
    engine
        .handler()
        .evacuate_to_host(session_id, target_host)
        .await
        .unwrap();
    assert!(!engine
        .handler()
        .block_dormant_if_held(session_id)
        .await
        .unwrap());
    assert_eq!(
        engine.handler().evacuations().unwrap(),
        vec![(session_id, target_host)]
    );
}
