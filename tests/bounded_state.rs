//! What an engine remembers does not grow with the number of times that devices come and go.

use std::collections::BTreeSet;

use async_trait::async_trait;
use devlease::sysfs_udev::{DisplayMode, UdevEvent, EVENT_HISTORY};
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_traits::{FabricResult, NodeBoundHandler, RemoteDeviceTransport};
use tokio::sync::Notify;

const DEVICE: &str = "gpu-0";
const SESSION: [u8; 16] = [7; 16];
const OTHER: [u8; 16] = [8; 16];

fn engine<H: NodeBoundHandler>(handler: H, node_bound: bool) -> DevleaseEngine<H> {
    let engine = DevleaseEngine::new(handler);
    engine
        .register_device(RegisteredDeviceSpec {
            device_id: DEVICE.into(),
            pci_bdf: "0000:01:00.0".into(),
            driver: "nvidia".into(),
            display_mode: DisplayMode::VirtioGpu2dSw,
            vram_bytes: 1 << 30,
            sriov_slices: 0,
            hw_cc_gpu: false,
            checkpointable: true,
            node_bound,
            pointer_ioctls: BTreeSet::new(),
        })
        .unwrap();
    engine
}

fn advance(engine: &DevleaseEngine<impl NodeBoundHandler>, epoch: u64) {
    engine
        .advance_arbiter_epoch(epoch, 0, BootTime::from_millis(0))
        .unwrap();
}

async fn attach(engine: &DevleaseEngine<impl NodeBoundHandler>, session: [u8; 16], epoch: u64) {
    let stub = engine.open_stub(DEVICE, epoch).await.unwrap();
    engine.attach_remote(session, &stub).await.unwrap();
}

/// Those of the arbiters up to `last` whose stub the engine still knows.
fn epochs_with_a_stub(engine: &DevleaseEngine<impl NodeBoundHandler>, last: u64) -> Vec<u64> {
    let has_stub = |epoch: &u64| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fabric/devlease/stub");
        hasher.update(DEVICE.as_bytes());
        hasher.update(&epoch.to_le_bytes());
        let mut logical_id = [0; 16];
        logical_id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        engine.resolve_stub(logical_id).is_ok()
    };
    (1..=last).filter(has_stub).collect()
}

#[tokio::test]
async fn stubs_last_as_long_as_their_arbiter_or_their_session() {
    let engine = engine(LocalNodeBoundHandler::default(), false);
    attach(&engine, SESSION, 1).await;
    for epoch in 2..=50 {
        advance(&engine, epoch);
        attach(&engine, OTHER, epoch).await;
        engine.detach(OTHER, DEVICE).await.unwrap();
    }
    assert_eq!(epochs_with_a_stub(&engine, 50), [1, 50]);
    engine.detach(SESSION, DEVICE).await.unwrap();
    assert_eq!(epochs_with_a_stub(&engine, 50), [50]);
    advance(&engine, 51);
    assert!(epochs_with_a_stub(&engine, 51).is_empty());
}

#[tokio::test]
async fn the_newest_events_are_kept() {
    let engine = engine(LocalNodeBoundHandler::default(), false);
    for _ in 0..EVENT_HISTORY - 1 {
        engine.detach(SESSION, DEVICE).await.unwrap();
    }
    let full = engine.udev_events().unwrap();
    assert_eq!(full.len(), EVENT_HISTORY);
    assert!(matches!(full[0], UdevEvent::Add { .. }));

    advance(&engine, 2);
    engine
        .begin_topology_change(SESSION, DEVICE, BootTime::from_millis(0), 1)
        .unwrap();
    let events = engine.udev_events().unwrap();
    assert_eq!(events.len(), EVENT_HISTORY);
    assert_eq!(events[..EVENT_HISTORY - 1], full[1..]);
    assert!(matches!(
        events.last(),
        Some(UdevEvent::TopologyChanged {
            arbiter_epoch: 2,
            ..
        })
    ));
}

/// Takes its time to plug a device in.
#[derive(Default)]
struct Slow {
    asked: Notify,
    done: Notify,
}

#[async_trait]
impl NodeBoundHandler for Slow {
    async fn evacuate_to_host(&self, _: [u8; 16], _: HostId) -> FabricResult<()> {
        unreachable!("no test here moves a microVM")
    }

    async fn vfio_hotplug(&self, _: [u8; 16], _: &str, _: bool) -> FabricResult<()> {
        self.asked.notify_one();
        self.done.notified().await;
        Ok(())
    }

    async fn emit_resource_yield(&self, _: &str, _: &str) -> FabricResult<()> {
        unreachable!("no test here takes a device back")
    }

    async fn block_dormant_if_held(&self, _: [u8; 16]) -> FabricResult<bool> {
        Ok(false)
    }
}

#[tokio::test]
async fn a_session_keeps_its_stub_when_another_arbiter_takes_over_meanwhile() {
    let engine = engine(Slow::default(), true);
    tokio::join!(attach(&engine, SESSION, 1), async {
        engine.handler().asked.notified().await;
        advance(&engine, 2);
        engine.handler().done.notify_one();
    });
    assert_eq!(epochs_with_a_stub(&engine, 2), [1]);
}
