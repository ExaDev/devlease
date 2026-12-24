//! Hot-add and drain between a hub and its ranks over a real `AF_UNIX` socket.

#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::io::{Cursor, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use devlease::pressure::{
    read_message, write_message, ArbiterSigner, BarrierOutcome, ByteId, PressureClient,
    PressureEvent, PressureHub, PressureMessage, RankId, Reclaim, TopologyChange, MAX_FRAME_BYTES,
};
use devlease::sysfs_udev::DisplayMode;
use devlease::topology::DeviceDelta;
use devlease::{DevleaseEngine, LocalNodeBoundHandler, RegisteredDeviceSpec};
use ed25519_dalek::SigningKey;
use fabric_schema::clock::BootTime;
use fabric_schema::cose::CoseSign1Envelope;
use fabric_schema::identity::HostId;
use fabric_schema::lease::Digest32;
use fabric_traits::{FabricError, NodeBoundHandler, RemoteDeviceTransport};

const DEVICE: &str = "gpu-0";
const BDF: &str = "0000:01:00.0";
const A: RankId = [0xA; 16];
const B: RankId = [0xB; 16];
/// Grace period of a change that every rank is expected to acknowledge.
const AMPLE_MS: u64 = 60_000;
/// Grace period of a change that some rank never acknowledges, so the test waits all of it.
const SHORT_MS: u64 = 500;

type Engine = Arc<DevleaseEngine<LocalNodeBoundHandler>>;

struct Fixture {
    dir: tempfile::TempDir,
    engine: Engine,
    hub: PressureHub<LocalNodeBoundHandler>,
}

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn signer() -> ArbiterSigner {
    ArbiterSigner {
        host_id: HostId([1; 32]),
        key: key(1),
    }
}

impl Fixture {
    /// A device that a rank gets by passthrough.
    fn new() -> Self {
        Self::with_device(true, true)
    }

    fn with_device(checkpointable: bool, node_bound: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let engine = Arc::new(DevleaseEngine::new(LocalNodeBoundHandler::default()));
        engine
            .register_device(RegisteredDeviceSpec {
                device_id: DEVICE.into(),
                pci_bdf: BDF.into(),
                driver: "nvidia".into(),
                display_mode: DisplayMode::VirtioGpu2dSw,
                vram_bytes: 1 << 30,
                sriov_slices: 0,
                hw_cc_gpu: false,
                checkpointable,
                node_bound,
                pointer_ioctls: BTreeSet::new(),
            })
            .unwrap();
        let hub = PressureHub::bind(&socket(&dir), Arc::clone(&engine), signer()).unwrap();
        Self { dir, engine, hub }
    }

    fn socket(&self) -> PathBuf {
        socket(&self.dir)
    }

    fn client(&self, rank: RankId) -> PressureClient {
        PressureClient::connect(&self.socket(), rank, key(1).verifying_key(), (0, 0)).unwrap()
    }

    fn attach(&self, rank: RankId) {
        block_on(async {
            let stub = self.engine.open_stub(DEVICE, 1).await.unwrap();
            self.engine.attach_remote(rank, &stub).await.unwrap();
        });
    }

    fn has_device(&self, rank: RankId) -> bool {
        self.engine.handler().vfio_state(rank, BDF).unwrap() == Some(true)
    }

    fn may_go_dormant(&self, rank: RankId) -> bool {
        !block_on(self.engine.handler().block_dormant_if_held(rank)).unwrap()
    }
}

fn block_on<T>(future: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(future)
}

fn socket(dir: &tempfile::TempDir) -> PathBuf {
    dir.path().join("pressure.sock")
}

fn ranks() -> BTreeSet<RankId> {
    BTreeSet::from([A, B])
}

fn event(client: &mut PressureClient) -> PressureEvent {
    client.next_event().unwrap().unwrap()
}

fn change(client: &mut PressureClient) -> TopologyChange {
    match event(client) {
        PressureEvent::TopologyChanged(change) => change,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_hot_added_device_is_announced_and_acknowledged_by_every_rank() {
    let fixture = Fixture::new();
    let (a, b) = (fixture.client(A), fixture.client(B));
    let outcome = thread::scope(|scope| {
        for mut client in [a, b] {
            scope.spawn(move || {
                let PressureEvent::DeviceAdded {
                    device_id,
                    dev_node,
                    ..
                } = event(&mut client)
                else {
                    panic!("the udev event comes first");
                };
                assert_eq!(device_id, DEVICE);
                assert_eq!(dev_node, "/dev/fabric-dev-gpu-0");
                let change = change(&mut client);
                assert_eq!(change.delta, DeviceDelta::Added);
                assert_eq!(change.device_id, DEVICE);
                assert_eq!(change.grace_ttl_ms, AMPLE_MS);
                assert_eq!(change.ranks, [ByteId(A), ByteId(B)]);
                client.acknowledge(&change).unwrap();
            });
        }
        fixture.hub.hot_add(ranks(), DEVICE, AMPLE_MS).unwrap()
    });
    assert_eq!(outcome, BarrierOutcome::Acknowledged);
}

#[test]
fn a_hot_add_ends_with_the_ranks_that_stayed_silent() {
    let fixture = Fixture::new();
    let _reads_nothing = fixture.client(A);
    assert_eq!(
        fixture.hub.hot_add(ranks(), DEVICE, SHORT_MS).unwrap(),
        BarrierOutcome::GraceExpired { silent: ranks() }
    );
    assert_eq!(fixture.engine.topology_transition(1).unwrap(), None);
}

#[test]
fn no_rank_loses_the_device_before_the_last_acknowledgement() {
    let fixture = Fixture::new();
    fixture.attach(A);
    fixture.attach(B);
    let (mut a, mut b) = (fixture.client(A), fixture.client(B));
    thread::scope(|scope| {
        let drain = scope.spawn(|| block_on(fixture.hub.drain(ranks(), DEVICE, AMPLE_MS)).unwrap());
        let for_a = change(&mut a);
        let for_b = change(&mut b);
        assert_eq!(for_a, for_b);
        assert_eq!(for_a.delta, DeviceDelta::Removed);
        a.acknowledge(&for_a).unwrap();
        // The refusal of a second, stale acknowledgement proves that the first one has been counted.
        a.acknowledge(&TopologyChange {
            seq: for_a.seq + 1,
            ..for_a.clone()
        })
        .unwrap();
        assert!(matches!(
            event(&mut a),
            PressureEvent::AckRefused { seq, .. } if seq == for_a.seq + 1
        ));
        assert_eq!(
            fixture
                .engine
                .topology_transition(for_a.seq)
                .unwrap()
                .unwrap()
                .awaiting,
            BTreeSet::from([B])
        );
        assert!(!drain.is_finished());
        assert!(matches!(
            block_on(fixture.hub.complete_drain(&ranks(), DEVICE)),
            Err(FabricError::InvalidState(_))
        ));
        assert!(fixture.has_device(A) && fixture.has_device(B));
        b.acknowledge(&for_b).unwrap();
        assert_eq!(drain.join().unwrap(), BarrierOutcome::Acknowledged);
    });
    assert!(!fixture.has_device(A) && !fixture.has_device(B));
    assert!(fixture.may_go_dormant(A) && fixture.may_go_dormant(B));
    for client in [&mut a, &mut b] {
        assert_eq!(
            event(client),
            PressureEvent::DeviceRemoved {
                device_id: DEVICE.into()
            }
        );
    }
}

#[test]
fn a_drain_leaves_its_executor_free_while_it_waits() {
    let fixture = Fixture::new();
    let mut a = fixture.client(A);
    let (outcome, ()) = block_on(async {
        tokio::join!(
            fixture.hub.drain(BTreeSet::from([A]), DEVICE, AMPLE_MS),
            async {
                let change = change(&mut a);
                a.acknowledge(&change).unwrap();
            }
        )
    });
    assert_eq!(outcome.unwrap(), BarrierOutcome::Acknowledged);
}

#[test]
fn an_acknowledgement_counts_only_for_the_current_epoch_and_seq() {
    let fixture = Fixture::new();
    let mut a = fixture.client(A);
    let first = fixture
        .engine
        .begin_gang_topology_change(
            BTreeSet::from([A]),
            DEVICE,
            DeviceDelta::Removed,
            BootTime::now(),
            AMPLE_MS,
        )
        .unwrap();
    fixture.hub.announce(&first).unwrap();
    let old = change(&mut a);

    let reissued = fixture
        .engine
        .advance_arbiter_epoch(2, fixture.hub.highest_rank_seq().unwrap(), BootTime::now())
        .unwrap();
    for (epoch, seq) in [
        (1, old.seq),
        (1, old.seq + 1),
        (2, old.seq),
        (3, old.seq + 1),
    ] {
        a.acknowledge(&TopologyChange {
            arbiter_epoch: epoch,
            seq,
            ..old.clone()
        })
        .unwrap();
        assert!(
            matches!(event(&mut a), PressureEvent::AckRefused { .. }),
            "({epoch}, {seq}) counted"
        );
    }
    fixture.hub.announce(&reissued[0]).unwrap();
    let new = change(&mut a);
    assert_eq!((new.arbiter_epoch, new.seq), (2, old.seq + 1));
    a.acknowledge(&new).unwrap();
    assert_eq!(
        fixture.hub.await_acks(&reissued[0]).unwrap(),
        BarrierOutcome::Acknowledged
    );
}

#[test]
fn a_new_arbiter_learns_the_highest_seq_of_its_ranks() {
    let fixture = Fixture::new();
    let _a = fixture.client(A);
    let _b =
        PressureClient::connect(&fixture.socket(), B, key(1).verifying_key(), (4, 77)).unwrap();
    assert!(fixture.hub.await_subscribers(&ranks(), AMPLE_MS).unwrap());
    assert_eq!(fixture.hub.highest_rank_seq().unwrap(), 77);
}

#[test]
fn after_the_grace_period_a_checkpointable_device_is_yielded_in_four_steps() {
    let fixture = Fixture::with_device(true, false);
    fixture.attach(A);
    fixture.attach(B);
    let mut a = fixture.client(A);

    thread::scope(|scope| {
        scope.spawn(|| {
            let change = change(&mut a);
            a.acknowledge(&change).unwrap();
        });
        // On a busy machine the acknowledgement of the first rank can be late as well.
        assert!(matches!(
            block_on(fixture.hub.drain(ranks(), DEVICE, SHORT_MS)).unwrap(),
            BarrierOutcome::GraceExpired { silent } if silent.contains(&B)
        ));
    });
    assert!(fixture.engine.handler().yield_events().unwrap().is_empty());

    // Device id, PCI address and 1 GiB as a little-endian `u64`.
    let digest = Digest32(
        *blake3::hash(b"fabric/devlease/driver-crgpu-00000:01:00.0\0\0\0\x40\0\0\0\0").as_bytes(),
    );
    assert_eq!(
        block_on(fixture.hub.reclaim(&ranks(), DEVICE)).unwrap(),
        Reclaim::DriverCheckpoint(BTreeMap::from([(A, digest), (B, digest)]))
    );
    let phases: Vec<String> = fixture
        .engine
        .handler()
        .yield_events()
        .unwrap()
        .into_iter()
        .map(|(_, phase)| phase)
        .collect();
    let of_one_rank = [
        "pause-and-drain-queues",
        "driver-checkpoint",
        "detach-and-rebind",
        "resume-or-reattach",
    ];
    assert_eq!(phases, [of_one_rank, of_one_rank].concat());
    assert_eq!(
        event(&mut a),
        PressureEvent::DeviceRemoved {
            device_id: DEVICE.into()
        }
    );
}

#[test]
fn a_group_that_the_host_cannot_checkpoint_keeps_its_device_until_it_is_terminated() {
    // The state of a passed-through device is out of the host's sight, whatever the device itself could do.
    for (checkpointable, passthrough) in [(true, true), (false, true), (false, false)] {
        let fixture = Fixture::with_device(checkpointable, passthrough);
        fixture.attach(A);
        let only_a = BTreeSet::from([A]);
        assert_eq!(
            block_on(fixture.hub.drain(only_a.clone(), DEVICE, SHORT_MS)).unwrap(),
            BarrierOutcome::GraceExpired {
                silent: only_a.clone()
            }
        );
        assert_eq!(
            block_on(fixture.hub.reclaim(&only_a, DEVICE)).unwrap(),
            Reclaim::TerminateAndRequeue
        );
        assert_eq!(fixture.has_device(A), passthrough);
        assert_eq!(fixture.may_go_dormant(A), !passthrough);
        block_on(fixture.hub.complete_drain(&only_a, DEVICE)).unwrap();
        assert!(!fixture.has_device(A) && fixture.may_go_dormant(A));
    }
}

#[test]
fn a_device_is_not_reclaimed_while_a_rank_may_still_acknowledge() {
    let fixture = Fixture::new();
    fixture
        .engine
        .begin_topology_change(A, DEVICE, BootTime::now(), AMPLE_MS)
        .unwrap();
    assert!(matches!(
        block_on(fixture.hub.reclaim(&BTreeSet::from([A]), DEVICE)),
        Err(FabricError::InvalidState(_))
    ));
}

#[test]
fn a_rank_can_yield_a_device_of_its_own_accord() {
    let fixture = Fixture::new();
    let mut a = fixture.client(A);
    thread::scope(|scope| {
        scope.spawn(|| {
            for reclaimed in [100, 200] {
                assert_eq!(
                    event(&mut a),
                    PressureEvent::ResourceYield {
                        device_id: DEVICE.into(),
                        target_state: "host-memory".into()
                    }
                );
                a.answer_yield(reclaimed).unwrap();
            }
        });
        for reclaimed in [100, 200] {
            assert_eq!(
                fixture
                    .hub
                    .request_yield(A, DEVICE, "host-memory", AMPLE_MS)
                    .unwrap(),
                Some(reclaimed)
            );
        }
    });
    assert_eq!(
        fixture
            .hub
            .request_yield(A, DEVICE, "host-memory", SHORT_MS)
            .unwrap(),
        None
    );
    assert!(matches!(
        fixture
            .hub
            .request_yield(B, DEVICE, "host-memory", SHORT_MS),
        Err(FabricError::NotFound(_))
    ));
}

#[test]
fn a_rank_accepts_only_newer_changes_that_its_arbiter_signed() {
    let dir = tempfile::tempdir().unwrap();
    let path = socket(&dir);
    let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
    let sign = |seed: u8, aad: &[u8], content_type: &str, seq| {
        let change = TopologyChange {
            arbiter_epoch: 1,
            seq,
            device_id: DEVICE.into(),
            delta: DeviceDelta::Removed,
            grace_ttl_ms: 1,
            ranks: vec![ByteId(A)],
        };
        PressureMessage::TopologyChanged {
            envelope: CoseSign1Envelope::sign_ed25519(
                &key(seed),
                HostId([1; 32]),
                Some(content_type),
                minicbor::to_vec(change).unwrap(),
                aad,
            )
            .unwrap(),
        }
    };
    let aad = b"fabric/topology-change/v1";
    let content = devlease::pressure::TOPOLOGY_CHANGE_CONTENT_TYPE;
    let mut tampered = sign(1, aad, content, 6);
    if let PressureMessage::TopologyChanged { envelope } = &mut tampered {
        *envelope.payload.last_mut().unwrap() ^= 1;
    }
    let messages = [
        sign(1, aad, content, 5),
        sign(1, aad, content, 5),
        sign(1, aad, content, 4),
        sign(2, aad, content, 6),
        sign(1, b"another purpose", content, 6),
        sign(1, aad, "application/cbor", 6),
        tampered,
        sign(1, aad, content, 6),
    ];
    thread::scope(|scope| {
        scope.spawn(|| {
            let (mut stream, _) = listener.accept().unwrap();
            read_message(&mut stream).unwrap();
            write_message(&mut stream, &PressureMessage::Subscribed).unwrap();
            for message in &messages {
                write_message(&mut stream, message).unwrap();
            }
        });
        let mut client = PressureClient::connect(&path, A, key(1).verifying_key(), (0, 0)).unwrap();
        assert_eq!(change(&mut client).seq, 5);
        for _ in 0..2 {
            assert!(matches!(
                client.next_event(),
                Err(FabricError::StaleFence { .. })
            ));
        }
        for _ in 0..2 {
            assert!(matches!(client.next_event(), Err(FabricError::Schema(_))));
        }
        assert!(matches!(
            client.next_event(),
            Err(FabricError::InvalidState(_))
        ));
        assert!(matches!(client.next_event(), Err(FabricError::Schema(_))));
        assert_eq!(change(&mut client).seq, 6);
    });
}

#[test]
fn one_rank_has_one_subscription() {
    let fixture = Fixture::new();
    let first = fixture.client(A);
    let second = PressureClient::connect(&fixture.socket(), A, key(1).verifying_key(), (0, 0));
    assert!(matches!(second, Err(FabricError::Transport(_))));
    drop(first);
    // The hub notices the closed connection on its own thread, so the retry waits for it and no more.
    while PressureClient::connect(&fixture.socket(), A, key(1).verifying_key(), (0, 0)).is_err() {
        thread::yield_now();
    }
}

#[test]
fn a_connection_that_breaks_the_protocol_is_closed() {
    let fixture = Fixture::new();
    let oversized = u32::try_from(MAX_FRAME_BYTES + 1).unwrap().to_be_bytes();
    let unsubscribed = framed(&PressureMessage::TopologyAck {
        arbiter_epoch: 1,
        seq: 1,
    });
    for bytes in [oversized.to_vec(), vec![0; 4], unsubscribed] {
        let mut stream = UnixStream::connect(fixture.socket()).unwrap();
        stream.write_all(&bytes).unwrap();
        assert!(matches!(read_message(&mut stream), Ok(None) | Err(_)));
    }
}

#[test]
fn a_socket_has_one_hub_and_a_dead_one_is_replaced() {
    let fixture = Fixture::new();
    let bind = |path: &Path| PressureHub::bind(path, Arc::clone(&fixture.engine), signer());
    assert!(matches!(
        bind(&fixture.socket()),
        Err(FabricError::AlreadyExists(_))
    ));
    let dead = fixture.dir.path().join("dead.sock");
    drop(std::os::unix::net::UnixListener::bind(&dead).unwrap());
    let mut hub = Some(bind(&dead).unwrap());
    let mut client = PressureClient::connect(&dead, A, key(1).verifying_key(), (0, 0)).unwrap();
    hub.take();
    assert_eq!(client.next_event().unwrap(), None);
    assert!(!dead.exists());
}

fn framed(message: &PressureMessage) -> Vec<u8> {
    let mut frame = Vec::new();
    write_message(&mut frame, message).unwrap();
    frame
}

#[test]
fn the_messages_of_the_guests_pid_1_keep_their_encoding() {
    for (message, frame) in [
        (
            PressureMessage::MemoryPressure {
                target_reclaim_bytes: 4096,
                psi_some_avg10_millis: 15,
            },
            b"\0\0\0\x08\x82\x00\x83\xf6\x19\x10\x00\x0f".as_slice(),
        ),
        (
            PressureMessage::ResourceYield {
                device_id: "g".into(),
                target_state: "s".into(),
            },
            b"\0\0\0\x08\x82\x01\x83\xf6\x61g\x61s",
        ),
        (
            PressureMessage::Ack {
                seq: 1,
                reclaimed_bytes: 2,
            },
            b"\0\0\0\x06\x82\x02\x83\xf6\x01\x02",
        ),
    ] {
        assert_eq!(framed(&message), frame);
        assert_eq!(
            read_message(&mut Cursor::new(frame)).unwrap(),
            Some(message)
        );
    }
}
