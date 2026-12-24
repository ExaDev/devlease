//! Two-phase topology barrier: nobody loses a device before every rank acknowledged `(arbiter_epoch, seq)` or the grace period ended.

use std::collections::{BTreeMap, BTreeSet};

use devlease::sysfs_udev::{DisplayMode, UdevEvent};
use devlease::topology::{ArbiterEpochCoordinator, DeviceDelta, HrwGangCoordinator};
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_traits::{FabricError, RemoteDeviceTransport};

const DEVICE: &str = "gpu-0";
const A: [u8; 16] = [0xA; 16];
const B: [u8; 16] = [0xB; 16];
const GRACE_MS: u64 = 5_000;
const START: BootTime = BootTime::from_millis(10_000);

fn draining() -> (ArbiterEpochCoordinator, u64) {
    let mut arbiter = ArbiterEpochCoordinator::new(3);
    let ranks = BTreeSet::from([A, B]);
    let tr = arbiter.begin_transition(ranks, DEVICE, DeviceDelta::Removed, START, GRACE_MS);
    assert_eq!(tr.arbiter_epoch, 3, "a change does not advance the epoch");
    (arbiter, tr.topology_seq)
}

#[test]
fn an_ack_must_name_the_current_epoch_and_the_exact_seq() {
    let (mut arbiter, seq) = draining();
    for (epoch, seq) in [(2, seq), (4, seq), (3, seq - 1), (3, seq + 1)] {
        assert!(
            matches!(
                arbiter.ack_topology(A, DEVICE, epoch, seq),
                Err(FabricError::StaleFence { .. })
            ),
            "({epoch}, {seq}) was accepted"
        );
    }
    assert!(matches!(
        arbiter.ack_topology([9; 16], DEVICE, 3, seq),
        Err(FabricError::NotFound(_))
    ));
    assert!(matches!(
        arbiter.ack_topology(A, "gpu-1", 3, seq),
        Err(FabricError::NotFound(_))
    ));
    let refused = arbiter.revoke_after_ack_or_grace(A, DEVICE, START);
    assert!(
        refused.is_err(),
        "a refused acknowledgement opened the barrier"
    );
}

#[test]
fn every_rank_acknowledges_before_any_rank_loses_the_device() {
    let (mut arbiter, seq) = draining();
    arbiter.ack_topology(A, DEVICE, 3, seq).unwrap();
    for rank in [A, B] {
        assert!(matches!(
            arbiter.revoke_after_ack_or_grace(rank, DEVICE, START),
            Err(FabricError::InvalidState(_))
        ));
    }
    arbiter.ack_topology(B, DEVICE, 3, seq).unwrap();
    for rank in [A, B] {
        arbiter
            .revoke_after_ack_or_grace(rank, DEVICE, START)
            .unwrap();
    }
    assert!(!arbiter.is_draining(DEVICE));
}

#[test]
fn the_grace_period_ends_exactly_at_its_deadline() {
    let (mut arbiter, _) = draining();
    let before = START.saturating_add_ms(GRACE_MS - 1);
    assert!(arbiter
        .revoke_after_ack_or_grace(A, DEVICE, before)
        .is_err());
    let deadline = START.saturating_add_ms(GRACE_MS);
    arbiter
        .revoke_after_ack_or_grace(A, DEVICE, deadline)
        .unwrap();
}

/// An acknowledgement belongs to one change. A later removal of the same device needs its own.
#[test]
fn an_old_ack_does_not_open_a_later_barrier() {
    let (mut arbiter, first) = draining();
    for rank in [A, B] {
        arbiter.ack_topology(rank, DEVICE, 3, first).unwrap();
    }
    for rank in [A, B] {
        arbiter
            .revoke_after_ack_or_grace(rank, DEVICE, START)
            .unwrap();
    }
    let ranks = BTreeSet::from([A]);
    let second = arbiter.begin_transition(ranks, DEVICE, DeviceDelta::Removed, START, GRACE_MS);
    assert!(matches!(
        arbiter.ack_topology(A, DEVICE, 3, first),
        Err(FabricError::StaleFence { .. })
    ));
    assert!(arbiter.revoke_after_ack_or_grace(A, DEVICE, START).is_err());
    arbiter
        .ack_topology(A, DEVICE, 3, second.topology_seq)
        .unwrap();
    arbiter.revoke_after_ack_or_grace(A, DEVICE, START).unwrap();
}

#[test]
fn a_new_arbiter_reissues_what_was_in_progress() {
    let (mut arbiter, old_seq) = draining();
    arbiter.ack_topology(A, DEVICE, 3, old_seq).unwrap();
    assert!(arbiter.advance_epoch(3, 0, START).is_err());

    let takeover = START.saturating_add_ms(GRACE_MS - 1);
    let reissued = arbiter.advance_epoch(4, 40, takeover).unwrap();
    assert_eq!(reissued.len(), 1);
    let tr = &reissued[0];
    assert_eq!((tr.arbiter_epoch, tr.topology_seq), (4, 41));
    assert_eq!(tr.awaiting, BTreeSet::from([A, B]));
    assert!(arbiter.ack_topology(B, DEVICE, 3, old_seq).is_err());
    let old_deadline = START.saturating_add_ms(GRACE_MS);
    assert!(arbiter
        .revoke_after_ack_or_grace(A, DEVICE, old_deadline)
        .is_err());
}

#[tokio::test]
async fn events_carry_the_grace_period_and_the_seq() {
    let engine = DevleaseEngine::new(LocalNodeBoundHandler::default());
    engine
        .register_device(RegisteredDeviceSpec {
            device_id: DEVICE.into(),
            pci_bdf: "0000:41:00.0".into(),
            driver: "nvidia".into(),
            display_mode: DisplayMode::VirtioGpu2dSw,
            vram_bytes: 1 << 30,
            sriov_slices: 1,
            hw_cc_gpu: false,
            checkpointable: true,
            node_bound: false,
            pointer_ioctls: BTreeSet::new(),
        })
        .unwrap();
    let ranks = BTreeSet::from([A, B]);
    let added = engine
        .begin_gang_topology_change(ranks.clone(), DEVICE, DeviceDelta::Added, START, GRACE_MS)
        .unwrap();
    engine
        .open_stub(DEVICE, 1)
        .await
        .expect("an added device can be opened before every rank acknowledged");
    engine
        .ack_topology(B, DEVICE, 1, added.topology_seq)
        .unwrap();

    let events = engine.udev_events().unwrap();
    let changed: BTreeMap<_, _> = events
        .iter()
        .filter_map(|event| match event {
            UdevEvent::TopologyChanged {
                session_id,
                arbiter_epoch,
                topology_seq,
                grace_ttl_ms,
            } => Some((*session_id, (*arbiter_epoch, *topology_seq, *grace_ttl_ms))),
            _ => None,
        })
        .collect();
    assert_eq!(
        changed,
        BTreeMap::from([(A, (1, 1, GRACE_MS)), (B, (1, 1, GRACE_MS))])
    );
    assert_eq!(
        events.last(),
        Some(&UdevEvent::TopologyAck {
            session_id: B,
            arbiter_epoch: 1,
            topology_seq: 1,
        })
    );

    // Another arbiter took over, so a holder of the old epoch is fenced.
    engine.advance_arbiter_epoch(2, 0, START).unwrap();
    assert!(matches!(
        engine.open_stub(DEVICE, 1).await,
        Err(FabricError::StaleFence { .. })
    ));
}

#[test]
fn gang_order_depends_on_the_epoch_and_not_on_insertion() {
    let hosts: Vec<HostId> = (1..=8).map(|i| HostId([i; 32])).collect();
    let reversed = hosts.iter().rev().copied().collect();
    let gang = HrwGangCoordinator::new([7; 16], hosts.clone());
    let other = HrwGangCoordinator::new([7; 16], reversed);

    let orders: BTreeSet<Vec<HostId>> = (1..=16)
        .map(|epoch| {
            let order = gang.rank_members(epoch);
            assert_eq!(order, other.rank_members(epoch));
            assert_eq!(
                order.iter().collect::<BTreeSet<_>>(),
                hosts.iter().collect::<BTreeSet<_>>()
            );
            order
        })
        .collect();
    assert!(orders.len() > 1, "every epoch ranks the gang alike");

    // Rendezvous property: losing a member keeps the relative order of the others.
    let mut smaller = gang.clone();
    let lost = gang.rank_members(5)[2];
    smaller.hot_remove(lost);
    let expected: Vec<_> = gang
        .rank_members(5)
        .into_iter()
        .filter(|h| *h != lost)
        .collect();
    assert_eq!(smaller.rank_members(5), expected);
}
