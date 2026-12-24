//! When a session gets a device by VFIO passthrough, and when it loses it again.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use async_trait::async_trait;
use devlease::node_bound::{
    migrate_node_bound, DevicePlaceholder, NodeBoundMigration, PlaceholderRelease,
};
use devlease::sysfs_udev::{DisplayMode, UdevEvent};
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use fabric_schema::clock::BootTime;
use fabric_schema::gpu::{GpuDispatchDecision, GpuDispatchPath};
use fabric_schema::identity::HostId;
use fabric_schema::lease::Digest32;
use fabric_traits::{FabricError, FabricResult, NodeBoundHandler, RemoteDeviceTransport};

const DEVICE: &str = "gpu-0";
const BDF: &str = "0000:01:00.0";
const SESSION: [u8; 16] = [7; 16];
const POINTER_IOCTL: u64 = 0xC020_4620;

const ATTACH: Call = Call::Hotplug(true);
const DETACH: Call = Call::Hotplug(false);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Hotplug(bool),
    Yield(String),
}

/// Records what reaches the handler, in order. While `refuse` is set, it takes no device away.
#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<Call>>,
    refuse: Mutex<bool>,
}

impl Recorder {
    fn hotplugs(&self) -> Vec<Call> {
        let mut calls = self.calls.lock().unwrap().clone();
        calls.retain(|call| matches!(call, Call::Hotplug(_)));
        calls
    }
}

#[async_trait]
impl NodeBoundHandler for Recorder {
    async fn evacuate_to_host(&self, _: [u8; 16], _: HostId) -> FabricResult<()> {
        unreachable!("no test here moves a microVM")
    }

    async fn vfio_hotplug(&self, session: [u8; 16], bdf: &str, attach: bool) -> FabricResult<()> {
        assert_eq!((session, bdf), (SESSION, BDF));
        if !attach && *self.refuse.lock().unwrap() {
            return Err(FabricError::Transport("the device is busy".into()));
        }
        self.calls.lock().unwrap().push(Call::Hotplug(attach));
        Ok(())
    }

    async fn emit_resource_yield(&self, _: &str, target_state: &str) -> FabricResult<()> {
        self.calls
            .lock()
            .unwrap()
            .push(Call::Yield(target_state.into()));
        Ok(())
    }

    async fn block_dormant_if_held(&self, _: [u8; 16]) -> FabricResult<bool> {
        unreachable!("no test here asks the recorder about dormancy")
    }
}

/// Placeholder node that is there whenever it is asked for.
struct Placeholder;

#[async_trait]
impl DevicePlaceholder for Placeholder {
    async fn unlink(&self) -> FabricResult<()> {
        Ok(())
    }

    async fn release(&self, _: PlaceholderRelease) -> FabricResult<()> {
        Ok(())
    }
}

fn spec(device_id: &str, pci_bdf: &str, vram_bytes: u64, node_bound: bool) -> RegisteredDeviceSpec {
    RegisteredDeviceSpec {
        device_id: device_id.into(),
        pci_bdf: pci_bdf.into(),
        driver: "nvidia".into(),
        display_mode: DisplayMode::VirtioGpu2dSw,
        vram_bytes,
        sriov_slices: 0,
        hw_cc_gpu: false,
        checkpointable: true,
        node_bound,
        pointer_ioctls: BTreeSet::from([POINTER_IOCTL]),
    }
}

fn engine(node_bound: bool) -> DevleaseEngine<Recorder> {
    let engine = DevleaseEngine::new(Recorder::default());
    engine
        .register_device(spec(DEVICE, BDF, 1 << 30, node_bound))
        .unwrap();
    engine
}

async fn attach(engine: &DevleaseEngine<impl NodeBoundHandler>, device_id: &str) {
    let stub = engine.open_stub(device_id, 1).await.unwrap();
    engine.attach_remote(SESSION, &stub).await.unwrap();
}

#[tokio::test]
async fn a_detached_session_loses_a_passed_through_device_once() {
    let engine = engine(true);
    attach(&engine, DEVICE).await;
    for _ in 0..2 {
        engine.detach(SESSION, DEVICE).await.unwrap();
        assert_eq!(engine.handler().hotplugs(), [ATTACH, DETACH]);
    }
}

#[tokio::test]
async fn a_session_gets_a_passed_through_device_once_and_no_older_open_hides_it() {
    let engine = engine(false);
    let older = engine.open_stub(DEVICE, 1).await.unwrap();
    engine
        .reject_pointer_ioctl_to_node_bound(DEVICE, POINTER_IOCTL)
        .await
        .unwrap_err();
    let newer = engine.open_stub(DEVICE, 1).await.unwrap();
    for stub in [&newer, &newer, &older] {
        engine.attach_remote(SESSION, stub).await.unwrap();
    }
    assert_eq!(engine.handler().hotplugs(), [ATTACH]);
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert_eq!(engine.handler().hotplugs(), [ATTACH, DETACH]);
}

#[tokio::test]
async fn a_device_that_a_migration_plugged_in_is_unplugged_like_any_other() {
    let engine = engine(false);
    let stub = engine.open_stub(DEVICE, 1).await.unwrap();
    let host = HostId([1; 32]);
    let migration = NodeBoundMigration {
        session_id: SESSION,
        session_host: host,
        pci_bdf: BDF.into(),
    };
    let decision = GpuDispatchDecision::Dispatch {
        device_host: host,
        path: GpuDispatchPath::NodeBoundVfioMigration,
    };
    migrate_node_bound(engine.handler(), &Placeholder, &migration, decision)
        .await
        .unwrap();
    engine.record_migrated(SESSION, stub).unwrap();
    assert!(!engine
        .can_checkpoint(&BTreeSet::from([SESSION]), DEVICE)
        .unwrap());
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert_eq!(engine.handler().hotplugs(), [ATTACH, DETACH]);
}

#[tokio::test]
async fn a_device_that_could_not_be_taken_away_stays_until_a_retry_succeeds() {
    let engine = engine(true);
    attach(&engine, DEVICE).await;
    engine
        .begin_topology_change(SESSION, DEVICE, BootTime::now(), 0)
        .unwrap();

    *engine.handler().refuse.lock().unwrap() = true;
    assert!(matches!(
        engine.detach(SESSION, DEVICE).await,
        Err(FabricError::Transport(_))
    ));
    assert!(!engine
        .udev_events()
        .unwrap()
        .iter()
        .any(|event| matches!(event, UdevEvent::Remove { .. })));
    assert!(matches!(
        engine.open_stub(DEVICE, 1).await,
        Err(FabricError::InvalidState(_))
    ));

    *engine.handler().refuse.lock().unwrap() = false;
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert_eq!(engine.handler().hotplugs(), [ATTACH, DETACH]);
    engine.open_stub(DEVICE, 1).await.unwrap();
}

#[tokio::test]
async fn a_remoteable_device_is_never_passed_through() {
    let engine = engine(false);
    attach(&engine, DEVICE).await;
    engine
        .run_four_step_yield_cr(SESSION, DEVICE, true)
        .await
        .unwrap();
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert!(engine.handler().hotplugs().is_empty());
}

#[tokio::test]
async fn a_yield_gives_back_only_what_it_took() {
    let engine = engine(true);
    attach(&engine, DEVICE).await;
    engine
        .run_four_step_yield_cr(SESSION, DEVICE, true)
        .await
        .unwrap();
    assert_eq!(engine.handler().hotplugs(), [ATTACH, DETACH, ATTACH]);

    engine
        .run_four_step_yield_cr(SESSION, DEVICE, false)
        .await
        .unwrap();
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert_eq!(
        engine.handler().hotplugs(),
        [ATTACH, DETACH, ATTACH, DETACH]
    );
}

#[tokio::test]
async fn a_rejected_pointer_ioctl_changes_only_the_next_open() {
    let engine = engine(false);
    let stub = engine.open_stub(DEVICE, 1).await.unwrap();
    assert!(!stub.node_bound);
    engine.attach_remote(SESSION, &stub).await.unwrap();

    assert!(matches!(
        engine
            .reject_pointer_ioctl_to_node_bound(DEVICE, POINTER_IOCTL)
            .await,
        Err(FabricError::PointerIoctlFallback(_))
    ));
    assert!(engine.handler().calls.lock().unwrap().is_empty());
    // The session holds a stub and no device, so there is nothing to take away.
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert!(engine.handler().calls.lock().unwrap().is_empty());

    assert!(engine.open_stub(DEVICE, 1).await.unwrap().node_bound);
}

#[tokio::test]
async fn a_session_stays_held_while_it_has_another_device() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    for (device_id, bdf) in [("gpu-0", "0000:01:00.0"), ("gpu-1", "0000:02:00.0")] {
        engine
            .register_device(spec(device_id, bdf, 1 << 30, true))
            .unwrap();
        attach(&engine, device_id).await;
    }
    for (device_id, held) in [("gpu-0", true), ("gpu-1", false)] {
        engine.detach(SESSION, device_id).await.unwrap();
        assert_eq!(
            engine
                .handler()
                .block_dormant_if_held(SESSION)
                .await
                .unwrap(),
            held,
            "after {device_id}"
        );
    }
}

#[tokio::test]
async fn the_checkpoint_digest_names_the_device() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    // The last bytes are the device memory as a little-endian `u64`.
    let devices: [(&str, &str, u64, &[u8]); 4] = [
        (
            "gpu-0",
            "0000:01:00.0",
            1 << 30,
            b"gpu-00000:01:00.0\0\0\0\x40\0\0\0\0",
        ),
        (
            "gpu-1",
            "0000:01:00.0",
            1 << 30,
            b"gpu-10000:01:00.0\0\0\0\x40\0\0\0\0",
        ),
        (
            "gpu-2",
            "0000:02:00.0",
            1 << 30,
            b"gpu-20000:02:00.0\0\0\0\x40\0\0\0\0",
        ),
        (
            "gpu-3",
            "0000:02:00.0",
            1 << 31,
            b"gpu-30000:02:00.0\0\0\0\x80\0\0\0\0",
        ),
    ];
    let mut digests = BTreeMap::new();
    for (device_id, bdf, vram_bytes, fields) in devices {
        engine
            .register_device(spec(device_id, bdf, vram_bytes, false))
            .unwrap();
        let expected = blake3::hash(&[b"fabric/devlease/driver-cr".as_slice(), fields].concat());
        let digest = engine.checkpoint_device_state(device_id).await.unwrap();
        assert_eq!(digest, Digest32(*expected.as_bytes()), "{device_id}");
        digests.insert(digest.0, device_id);
    }
    assert_eq!(digests.len(), devices.len());
}
