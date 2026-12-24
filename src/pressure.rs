//! Device hot-add and drain over `/run/fabric/pressure.sock`.
//!
//! A cooperative daemon subscribes with a [`PressureClient`] as one rank. A [`PressureHub`] announces each change of a device as a signed [`TopologyChange`] with a synthetic `udev` event, collects the acknowledgements of `(arbiter_epoch, seq)`, and takes the device away only once every rank has acknowledged or the grace period has ended.
//!
//! A frame is a big-endian `u32` length and one CBOR [`PressureMessage`]. Whoever can open the socket can speak as any rank that has no subscriber yet, so the permissions of its directory decide who takes part.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ed25519_dalek::{SigningKey, VerifyingKey};
use fabric_schema::clock::BootTime;
use fabric_schema::cose::CoseSign1Envelope;
use fabric_schema::identity::HostId;
use fabric_schema::lease::Digest32;
use fabric_traits::{FabricError, FabricResult, NodeBoundHandler};
use minicbor::{Decode, Encode};
use tokio::sync::oneshot;

use crate::topology::{DeviceDelta, TopologyTransition};
use crate::DevleaseEngine;

pub const PRESSURE_SOCKET_PATH: &str = "/run/fabric/pressure.sock";

/// Largest frame body that either end accepts.
pub const MAX_FRAME_BYTES: usize = 1_048_576;

/// COSE content type of a [`TopologyChange`].
pub const TOPOLOGY_CHANGE_CONTENT_TYPE: &str = "application/vnd.fabric.topology-change+cbor";

/// Signed with the payload, so that a signature made for another purpose does not verify as a topology change.
const TOPOLOGY_CHANGE_AAD: &[u8] = b"fabric/topology-change/v1";

/// Identity of a subscribed session.
pub type RankId = [u8; 16];

/// Message on the pressure socket.
///
/// The guest's PID 1 speaks tags 0 to 2 of the same protocol, so their encoding is fixed.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum PressureMessage {
    #[n(0)]
    MemoryPressure {
        #[n(1)]
        target_reclaim_bytes: u64,
        #[n(2)]
        psi_some_avg10_millis: u32,
    },
    /// Ask a rank to give a device up of its own accord. It answers with [`Self::Ack`].
    #[n(1)]
    ResourceYield {
        #[n(1)]
        device_id: String,
        #[n(2)]
        target_state: String,
    },
    /// Answer to the `seq`-th [`Self::MemoryPressure`] or [`Self::ResourceYield`] on this connection, counted from 1.
    #[n(2)]
    Ack {
        #[n(1)]
        seq: u64,
        #[n(2)]
        reclaimed_bytes: u64,
    },
    /// First message of a rank.
    #[n(3)]
    Subscribe {
        #[cbor(n(1), with = "minicbor::bytes")]
        rank: RankId,
        /// Highest `topology_seq` that the rank has seen, which a new arbiter has to go beyond.
        #[n(2)]
        highest_seq: u64,
    },
    /// `COSE_Sign1` of a [`TopologyChange`].
    #[n(4)]
    TopologyChanged {
        #[n(1)]
        envelope: CoseSign1Envelope,
    },
    #[n(5)]
    TopologyAck {
        #[n(1)]
        arbiter_epoch: u64,
        #[n(2)]
        seq: u64,
    },
    /// The acknowledgement of `(arbiter_epoch, seq)` did not count.
    #[n(6)]
    TopologyAckRefused {
        #[n(1)]
        arbiter_epoch: u64,
        #[n(2)]
        seq: u64,
        #[n(3)]
        reason: String,
    },
    /// Synthetic `udev` event with `ACTION=add`.
    #[n(7)]
    UdevAdd {
        #[n(1)]
        device_id: String,
        #[n(2)]
        dev_node: String,
        #[n(3)]
        sys_path: String,
    },
    /// Synthetic `udev` event with `ACTION=remove`. The device is gone when it arrives.
    #[n(8)]
    UdevRemove {
        #[n(1)]
        device_id: String,
    },
    /// The subscription holds, and every later change reaches the rank.
    #[n(9)]
    Subscribed,
}

/// Payload of a signed `topology_changed`.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
#[cbor(map)]
pub struct TopologyChange {
    #[n(1)]
    pub arbiter_epoch: u64,
    #[n(2)]
    pub seq: u64,
    #[n(3)]
    pub device_id: String,
    #[n(4)]
    pub delta: DeviceDelta,
    /// Time to acknowledge, which each receiver counts on its own `CLOCK_BOOTTIME` from the arrival of the message.
    #[n(5)]
    pub grace_ttl_ms: u64,
    /// Every rank that takes part, departing and surviving alike.
    #[n(6)]
    pub ranks: Vec<ByteId>,
}

/// Rank identity as a CBOR byte string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Encode, Decode)]
#[cbor(transparent)]
pub struct ByteId(#[cbor(with = "minicbor::bytes")] pub RankId);

/// Key under which an arbiter announces changes.
#[derive(Debug, Clone)]
pub struct ArbiterSigner {
    pub host_id: HostId,
    pub key: SigningKey,
}

/// Result of the first phase of a change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BarrierOutcome {
    /// Every rank acknowledged.
    Acknowledged,
    /// The grace period ended before these ranks acknowledged.
    GraceExpired { silent: BTreeSet<RankId> },
}

/// How a device was taken from a group whose grace period had ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reclaim {
    /// Each rank went through [`DevleaseEngine::run_four_step_yield_cr`], which returned this digest, and the device is gone.
    DriverCheckpoint(BTreeMap<RankId, Digest32>),
    /// The device cannot be checkpointed or a rank has it by passthrough, and every rank still holds it. The caller terminates and requeues the workloads, then calls [`PressureHub::complete_drain`].
    TerminateAndRequeue,
}

struct Subscriber {
    stream: UnixStream,
    highest_seq: u64,
    /// Messages sent that the rank answers with [`PressureMessage::Ack`].
    requests: u64,
    /// Last request that the rank answered, and the bytes it gave back.
    answered: (u64, u64),
}

struct Shared<H: NodeBoundHandler> {
    engine: Arc<DevleaseEngine<H>>,
    subscribers: Mutex<BTreeMap<RankId, Subscriber>>,
    /// Signalled after every message of a rank and every change of `subscribers`.
    progress: Condvar,
    closing: AtomicBool,
}

type Subscribers<'a> = MutexGuard<'a, BTreeMap<RankId, Subscriber>>;

impl<H: NodeBoundHandler> Shared<H> {
    fn subscribers(&self) -> FabricResult<Subscribers<'_>> {
        self.subscribers
            .lock()
            .map_err(|_| FabricError::Transport("subscribers lock poisoned".into()))
    }

    /// Wait until `done` returns a value, or return `None` at `deadline`. `done` runs again after every message of a rank.
    fn wait_until<T>(
        &self,
        deadline: BootTime,
        mut done: impl FnMut(&BTreeMap<RankId, Subscriber>) -> FabricResult<Option<T>>,
    ) -> FabricResult<Option<T>> {
        let mut subscribers = self.subscribers()?;
        loop {
            if let Some(value) = done(&subscribers)? {
                return Ok(Some(value));
            }
            let now = BootTime::now();
            if deadline.is_expired_at(now) {
                return Ok(None);
            }
            let left = Duration::from_millis(deadline.saturating_sub_ms(now).max(1));
            subscribers = self
                .progress
                .wait_timeout(subscribers, left)
                .map_err(|_| FabricError::Transport("subscribers lock poisoned".into()))?
                .0;
        }
    }

    /// See [`PressureHub::await_acks`].
    fn await_acks(&self, transition: &TopologyTransition) -> FabricResult<BarrierOutcome> {
        let engine = &self.engine;
        let silent = || -> FabricResult<BTreeSet<RankId>> {
            // A finished transition awaits nobody.
            Ok(engine
                .topology_transition(transition.topology_seq)?
                .map_or_else(BTreeSet::new, |tr| tr.awaiting))
        };
        let acknowledged = self.wait_until(transition.deadline(), |_| {
            Ok(silent()?.is_empty().then_some(()))
        })?;
        Ok(match acknowledged {
            Some(()) => BarrierOutcome::Acknowledged,
            None => BarrierOutcome::GraceExpired { silent: silent()? },
        })
    }

    /// Serve one connection until it ends.
    fn serve(&self, mut stream: UnixStream) -> FabricResult<()> {
        let Some(PressureMessage::Subscribe { rank, highest_seq }) = read_message(&mut stream)?
        else {
            return Err(FabricError::InvalidState(
                "a rank has to subscribe first".into(),
            ));
        };
        {
            let mut subscribers = self.subscribers()?;
            if self.closing.load(Ordering::SeqCst) {
                return Ok(());
            }
            if subscribers.contains_key(&rank) {
                return Err(FabricError::AlreadyExists("this rank is subscribed".into()));
            }
            let mut writer = stream.try_clone().map_err(|err| io_error(&err))?;
            write_message(&mut writer, &PressureMessage::Subscribed)?;
            subscribers.insert(
                rank,
                Subscriber {
                    stream: writer,
                    highest_seq,
                    requests: 0,
                    answered: (0, 0),
                },
            );
            self.progress.notify_all();
        }
        let ended = self.receive(rank, &mut stream);
        self.subscribers()?.remove(&rank);
        self.progress.notify_all();
        ended
    }

    fn receive(&self, rank: RankId, stream: &mut UnixStream) -> FabricResult<()> {
        while let Some(message) = read_message(stream)? {
            match message {
                PressureMessage::TopologyAck { arbiter_epoch, seq } => {
                    let accepted = self.acknowledge(rank, arbiter_epoch, seq);
                    // Taking the lock after the arbiter has counted keeps a waiter from missing the notification.
                    let mut subscribers = self.subscribers()?;
                    if let (Err(err), Some(subscriber)) = (accepted, subscribers.get_mut(&rank)) {
                        write_message(
                            &mut subscriber.stream,
                            &PressureMessage::TopologyAckRefused {
                                arbiter_epoch,
                                seq,
                                reason: err.to_string(),
                            },
                        )?;
                    }
                }
                PressureMessage::Ack {
                    seq,
                    reclaimed_bytes,
                } => {
                    if let Some(subscriber) = self.subscribers()?.get_mut(&rank) {
                        if seq > subscriber.requests || seq <= subscriber.answered.0 {
                            return Err(FabricError::InvalidState(format!(
                                "answer to request {seq}, which is not open"
                            )));
                        }
                        subscriber.answered = (seq, reclaimed_bytes);
                    }
                }
                other => {
                    return Err(FabricError::InvalidState(format!(
                        "a subscribed rank does not send {other:?}"
                    )))
                }
            }
            self.progress.notify_all();
        }
        Ok(())
    }

    fn acknowledge(&self, rank: RankId, arbiter_epoch: u64, seq: u64) -> FabricResult<()> {
        // An unknown `seq` goes to the arbiter as well, which reports it as stale.
        let device_id = self
            .engine
            .topology_transition(seq)?
            .map_or_else(String::new, |tr| tr.device_id);
        self.engine
            .ack_topology(rank, &device_id, arbiter_epoch, seq)
    }

    /// Send to a rank before `deadline`. A rank that cannot take the message loses its connection, because a partial frame has no recovery.
    fn send(
        &self,
        subscribers: &mut Subscribers<'_>,
        rank: &RankId,
        message: &PressureMessage,
        deadline: BootTime,
    ) -> bool {
        let Some(subscriber) = subscribers.get_mut(rank) else {
            return false;
        };
        let left = deadline.saturating_sub_ms(BootTime::now()).max(1);
        let sent = subscriber
            .stream
            .set_write_timeout(Some(Duration::from_millis(left)))
            .map_err(|err| io_error(&err))
            .and_then(|()| write_message(&mut subscriber.stream, message));
        if sent.is_err() {
            // The reader of this connection then ends and drops the subscription. An error means that the connection is closed already.
            let _ = subscriber.stream.shutdown(Shutdown::Both);
        }
        sent.is_ok()
    }
}

/// Arbiter's end of the pressure socket. Dropping it closes every subscription and removes the socket.
pub struct PressureHub<H: NodeBoundHandler + 'static> {
    shared: Arc<Shared<H>>,
    signer: ArbiterSigner,
    path: PathBuf,
    acceptor: Option<JoinHandle<()>>,
}

impl<H: NodeBoundHandler + 'static> PressureHub<H> {
    /// Listen on `path` and arbitrate for the devices of `engine`.
    ///
    /// # Errors
    ///
    /// [`FabricError::AlreadyExists`] when another process listens on `path`, and [`FabricError::Transport`] when the socket or its thread cannot be created.
    pub fn bind(
        path: &Path,
        engine: Arc<DevleaseEngine<H>>,
        signer: ArbiterSigner,
    ) -> FabricResult<Self> {
        let listener = listen(path)?;
        let shared = Arc::new(Shared {
            engine,
            subscribers: Mutex::new(BTreeMap::new()),
            progress: Condvar::new(),
            closing: AtomicBool::new(false),
        });
        let for_acceptor = Arc::clone(&shared);
        let acceptor = thread::Builder::new()
            .name("pressure-accept".into())
            .spawn(move || accept(&listener, &for_acceptor))
            .map_err(|err| io_error(&err))?;
        Ok(Self {
            shared,
            signer,
            path: path.to_path_buf(),
            acceptor: Some(acceptor),
        })
    }

    /// Highest `topology_seq` that a subscribed rank has reported, for [`DevleaseEngine::advance_arbiter_epoch`].
    pub fn highest_rank_seq(&self) -> FabricResult<u64> {
        Ok(self
            .shared
            .subscribers()?
            .values()
            .map(|subscriber| subscriber.highest_seq)
            .max()
            .unwrap_or(0))
    }

    /// Wait until every one of `ranks` has subscribed, and return whether they did within `timeout_ms`.
    pub fn await_subscribers(
        &self,
        ranks: &BTreeSet<RankId>,
        timeout_ms: u64,
    ) -> FabricResult<bool> {
        let deadline = BootTime::now().saturating_add_ms(timeout_ms);
        let subscribed = self.shared.wait_until(deadline, |subscribers| {
            Ok(ranks
                .iter()
                .all(|rank| subscribers.contains_key(rank))
                .then_some(()))
        })?;
        Ok(subscribed.is_some())
    }

    /// Give a registered device to `ranks` and wait until they know it.
    ///
    /// # Errors
    ///
    /// [`FabricError::NotFound`] for a device that the engine does not know.
    pub fn hot_add(
        &self,
        ranks: BTreeSet<RankId>,
        device_id: &str,
        grace_ttl_ms: u64,
    ) -> FabricResult<BarrierOutcome> {
        let device = self.shared.engine.device(device_id)?;
        let transition = self.shared.engine.begin_gang_topology_change(
            ranks,
            device_id,
            DeviceDelta::Added,
            BootTime::now(),
            grace_ttl_ms,
        )?;
        let event = PressureMessage::UdevAdd {
            device_id: device.device_id,
            dev_node: device.dev_node_path,
            sys_path: device.sys_path,
        };
        {
            let mut subscribers = self.shared.subscribers()?;
            for rank in &transition.ranks {
                self.shared
                    .send(&mut subscribers, rank, &event, transition.deadline());
            }
        }
        self.announce(&transition)?;
        self.await_acks(&transition)?;
        let silent = self
            .shared
            .engine
            .finish_addition(transition.topology_seq, BootTime::now())?;
        Ok(if silent.is_empty() {
            BarrierOutcome::Acknowledged
        } else {
            BarrierOutcome::GraceExpired { silent }
        })
    }

    /// Ask `ranks` to let go of a device, and take it away once all have acknowledged.
    ///
    /// After [`BarrierOutcome::GraceExpired`] every rank still has the device, and the caller goes on with [`Self::reclaim`]. The acknowledgements are awaited on a thread of their own, so the executor of the future stays free.
    ///
    /// # Errors
    ///
    /// [`FabricError::NotFound`] for a device that the engine does not know, and the errors of [`Self::complete_drain`].
    pub async fn drain(
        &self,
        ranks: BTreeSet<RankId>,
        device_id: &str,
        grace_ttl_ms: u64,
    ) -> FabricResult<BarrierOutcome> {
        self.shared.engine.device(device_id)?;
        let transition = self.shared.engine.begin_gang_topology_change(
            ranks,
            device_id,
            DeviceDelta::Removed,
            BootTime::now(),
            grace_ttl_ms,
        )?;
        self.announce(&transition)?;
        let (sender, receiver) = oneshot::channel();
        let shared = Arc::clone(&self.shared);
        let awaited = transition.clone();
        thread::Builder::new()
            .name("pressure-drain".into())
            .spawn(move || {
                // Without a receiver the drain was abandoned, and nobody asks for the outcome.
                let _ = sender.send(shared.await_acks(&awaited));
            })
            .map_err(|err| io_error(&err))?;
        let outcome = receiver
            .await
            .map_err(|_| FabricError::Transport("the wait for a drain panicked".into()))??;
        if outcome == BarrierOutcome::Acknowledged {
            self.complete_drain(&transition.ranks, device_id).await?;
        }
        Ok(outcome)
    }

    /// Send a change to the ranks that take part. [`DevleaseEngine::advance_arbiter_epoch`] returns the changes that a new arbiter announces again.
    ///
    /// A rank without a subscription is left out, and stays silent until the grace period ends.
    pub fn announce(&self, transition: &TopologyTransition) -> FabricResult<()> {
        let change = TopologyChange {
            arbiter_epoch: transition.arbiter_epoch,
            seq: transition.topology_seq,
            device_id: transition.device_id.clone(),
            delta: transition.delta,
            grace_ttl_ms: transition.grace_ttl_ms,
            ranks: transition.ranks.iter().copied().map(ByteId).collect(),
        };
        let message = PressureMessage::TopologyChanged {
            envelope: CoseSign1Envelope::sign_ed25519(
                &self.signer.key,
                self.signer.host_id,
                Some(TOPOLOGY_CHANGE_CONTENT_TYPE),
                encode(&change)?,
                TOPOLOGY_CHANGE_AAD,
            )?,
        };
        let mut subscribers = self.shared.subscribers()?;
        for rank in &transition.ranks {
            self.shared
                .send(&mut subscribers, rank, &message, transition.deadline());
        }
        Ok(())
    }

    /// Wait until every rank has acknowledged `transition` or its grace period ends.
    pub fn await_acks(&self, transition: &TopologyTransition) -> FabricResult<BarrierOutcome> {
        self.shared.await_acks(transition)
    }

    /// Second phase of a removal: take the device from each rank and tell it.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while a rank may still acknowledge the removal. No rank has then lost the device. The error of the [`NodeBoundHandler`] when it could not unplug the device from a rank. No rank is then told, and the call can be repeated with the same ranks.
    pub async fn complete_drain(
        &self,
        ranks: &BTreeSet<RankId>,
        device_id: &str,
    ) -> FabricResult<()> {
        let now = BootTime::now();
        for rank in ranks {
            self.shared
                .engine
                .detach_at_boot(*rank, device_id, now)
                .await?;
        }
        let event = PressureMessage::UdevRemove {
            device_id: device_id.into(),
        };
        let deadline = BootTime::now().saturating_add_ms(NOTICE_TIMEOUT_MS);
        let mut subscribers = self.shared.subscribers()?;
        for rank in ranks {
            self.shared.send(&mut subscribers, rank, &event, deadline);
        }
        Ok(())
    }

    /// Ask one rank to give `device_id` up, and return the bytes it gave back, or `None` when it did not answer within `timeout_ms`.
    ///
    /// # Errors
    ///
    /// [`FabricError::NotFound`] when the rank has no subscription.
    pub fn request_yield(
        &self,
        rank: RankId,
        device_id: &str,
        target_state: &str,
        timeout_ms: u64,
    ) -> FabricResult<Option<u64>> {
        let deadline = BootTime::now().saturating_add_ms(timeout_ms);
        let message = PressureMessage::ResourceYield {
            device_id: device_id.into(),
            target_state: target_state.into(),
        };
        let request = {
            let mut subscribers = self.shared.subscribers()?;
            let subscriber = subscribers
                .get_mut(&rank)
                .ok_or_else(|| FabricError::NotFound("this rank is not subscribed".into()))?;
            subscriber.requests += 1;
            let request = subscriber.requests;
            if !self
                .shared
                .send(&mut subscribers, &rank, &message, deadline)
            {
                return Ok(None);
            }
            request
        };
        let answer = self.shared.wait_until(deadline, |subscribers| {
            Ok(match subscribers.get(&rank) {
                // The rank has gone, so no answer can come.
                None => Some(None),
                Some(subscriber) if subscriber.answered.0 >= request => {
                    Some(Some(subscriber.answered.1))
                }
                Some(_) => None,
            })
        })?;
        Ok(answer.flatten())
    }

    /// Take a device from a group that did not acknowledge in time: lead every rank through the four-step yield, or leave the device in place when [`DevleaseEngine::can_checkpoint`] says no.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while the grace period is running, and the error of a step that failed.
    pub async fn reclaim(
        &self,
        ranks: &BTreeSet<RankId>,
        device_id: &str,
    ) -> FabricResult<Reclaim> {
        if !self
            .shared
            .engine
            .may_tear_down(device_id, BootTime::now())?
        {
            return Err(FabricError::InvalidState(format!(
                "ranks may still acknowledge the removal of '{device_id}'"
            )));
        }
        if !self.shared.engine.can_checkpoint(ranks, device_id)? {
            return Ok(Reclaim::TerminateAndRequeue);
        }
        let mut checkpoints = BTreeMap::new();
        for rank in ranks {
            let digest = self
                .shared
                .engine
                .run_four_step_yield_cr(*rank, device_id, false)
                .await?;
            checkpoints.insert(*rank, digest);
        }
        self.complete_drain(ranks, device_id).await?;
        Ok(Reclaim::DriverCheckpoint(checkpoints))
    }
}

/// Time for a rank to take a notice that nobody waits for. A rank that does not read for so long is disconnected.
const NOTICE_TIMEOUT_MS: u64 = 1_000;

impl<H: NodeBoundHandler + 'static> Drop for PressureHub<H> {
    fn drop(&mut self) {
        self.shared.closing.store(true, Ordering::SeqCst);
        if let Ok(subscribers) = self.shared.subscribers.lock() {
            for subscriber in subscribers.values() {
                // An error means that the connection is closed already.
                let _ = subscriber.stream.shutdown(Shutdown::Both);
            }
        }
        // The acceptor blocks in `accept`, which only a connection ends. It checks `closing` before it serves one.
        let woken = UnixStream::connect(&self.path).is_ok();
        // Nothing is left to clean up when the socket has been removed by hand.
        let _ = fs::remove_file(&self.path);
        if let (true, Some(acceptor)) = (woken, self.acceptor.take()) {
            // A panic was already reported on its own thread.
            let _ = acceptor.join();
        }
    }
}

fn listen(path: &Path) -> FabricResult<UnixListener> {
    match UnixListener::bind(path) {
        Err(err) if err.kind() == io::ErrorKind::AddrInUse => {
            if UnixStream::connect(path).is_ok() {
                return Err(FabricError::AlreadyExists(format!(
                    "a process listens on '{}'",
                    path.display()
                )));
            }
            // The socket of a process that has ended refuses connections and stays in the way.
            fs::remove_file(path).map_err(|err| io_error(&err))?;
            UnixListener::bind(path).map_err(|err| io_error(&err))
        }
        bound => bound.map_err(|err| io_error(&err)),
    }
}

fn accept<H: NodeBoundHandler + 'static>(listener: &UnixListener, shared: &Arc<Shared<H>>) {
    for stream in listener.incoming() {
        if shared.closing.load(Ordering::SeqCst) {
            return;
        }
        // One failed connection does not end the service for the others.
        let Ok(stream) = stream else { continue };
        let shared = Arc::clone(shared);
        let refused = thread::Builder::new()
            .name("pressure-rank".into())
            .spawn(move || {
                // A rank that breaks the protocol is disconnected, which is all that it can be told.
                let _ = shared.serve(stream);
            });
        // Without a thread the stream is dropped, and the rank sees its connection close.
        drop(refused);
    }
}

/// What a rank receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PressureEvent {
    /// Verified change, to be answered with [`PressureClient::acknowledge`].
    TopologyChanged(TopologyChange),
    /// The arbiter did not count an acknowledgement.
    AckRefused {
        arbiter_epoch: u64,
        seq: u64,
        reason: String,
    },
    /// Request to give a device up, to be answered with [`PressureClient::answer_yield`].
    ResourceYield {
        device_id: String,
        target_state: String,
    },
    DeviceAdded {
        device_id: String,
        dev_node: String,
        sys_path: String,
    },
    DeviceRemoved {
        device_id: String,
    },
}

/// One rank's subscription to the pressure socket.
#[derive(Debug)]
pub struct PressureClient {
    stream: UnixStream,
    arbiter: VerifyingKey,
    /// Highest `(arbiter_epoch, seq)` accepted so far.
    highest: (u64, u64),
    requests: u64,
}

impl PressureClient {
    /// Subscribe as `rank` and trust changes that `arbiter` signed. `highest` is the last `(arbiter_epoch, seq)` that the rank saw, or zeros.
    ///
    /// # Errors
    ///
    /// [`FabricError::Transport`] when the hub cannot be reached or refuses the rank.
    pub fn connect(
        path: &Path,
        rank: RankId,
        arbiter: VerifyingKey,
        highest: (u64, u64),
    ) -> FabricResult<Self> {
        let mut stream = UnixStream::connect(path).map_err(|err| io_error(&err))?;
        write_message(
            &mut stream,
            &PressureMessage::Subscribe {
                rank,
                highest_seq: highest.1,
            },
        )?;
        match read_message(&mut stream)? {
            Some(PressureMessage::Subscribed) => Ok(Self {
                stream,
                arbiter,
                highest,
                requests: 0,
            }),
            _ => Err(FabricError::Transport(
                "the hub refused the subscription".into(),
            )),
        }
    }

    /// Wait for the next event, or return `None` when the hub has closed the socket.
    ///
    /// # Errors
    ///
    /// [`FabricError::Schema`] for a change that the arbiter did not sign, [`FabricError::StaleFence`] for one that is not newer than the last, and [`FabricError::InvalidState`] for a message that a hub does not send.
    pub fn next_event(&mut self) -> FabricResult<Option<PressureEvent>> {
        let Some(message) = read_message(&mut self.stream)? else {
            return Ok(None);
        };
        Ok(Some(match message {
            PressureMessage::TopologyChanged { envelope } => {
                PressureEvent::TopologyChanged(self.verify(&envelope)?)
            }
            PressureMessage::TopologyAckRefused {
                arbiter_epoch,
                seq,
                reason,
            } => PressureEvent::AckRefused {
                arbiter_epoch,
                seq,
                reason,
            },
            PressureMessage::ResourceYield {
                device_id,
                target_state,
            } => {
                self.requests += 1;
                PressureEvent::ResourceYield {
                    device_id,
                    target_state,
                }
            }
            PressureMessage::UdevAdd {
                device_id,
                dev_node,
                sys_path,
            } => PressureEvent::DeviceAdded {
                device_id,
                dev_node,
                sys_path,
            },
            PressureMessage::UdevRemove { device_id } => PressureEvent::DeviceRemoved { device_id },
            other => {
                return Err(FabricError::InvalidState(format!(
                    "a hub does not send {other:?}"
                )))
            }
        }))
    }

    fn verify(&mut self, envelope: &CoseSign1Envelope) -> FabricResult<TopologyChange> {
        let header = envelope.verify_ed25519(&self.arbiter, TOPOLOGY_CHANGE_AAD)?;
        if header.content_type.as_deref() != Some(TOPOLOGY_CHANGE_CONTENT_TYPE) {
            return Err(FabricError::InvalidState(format!(
                "signed content is {:?}, not a topology change",
                header.content_type
            )));
        }
        let change: TopologyChange = decode(&envelope.payload)?;
        let incoming = (change.arbiter_epoch, change.seq);
        if incoming <= self.highest {
            return Err(FabricError::StaleFence {
                have: token(self.highest),
                incoming: token(incoming),
            });
        }
        self.highest = incoming;
        Ok(change)
    }

    /// Tell the arbiter that this rank is ready for `change`. For a removal it no longer uses the device.
    pub fn acknowledge(&mut self, change: &TopologyChange) -> FabricResult<()> {
        write_message(
            &mut self.stream,
            &PressureMessage::TopologyAck {
                arbiter_epoch: change.arbiter_epoch,
                seq: change.seq,
            },
        )
    }

    /// Answer the last [`PressureEvent::ResourceYield`] with the bytes of device memory given back.
    pub fn answer_yield(&mut self, reclaimed_bytes: u64) -> FabricResult<()> {
        write_message(
            &mut self.stream,
            &PressureMessage::Ack {
                seq: self.requests,
                reclaimed_bytes,
            },
        )
    }
}

const fn token((persisted_gen, seq): (u64, u64)) -> fabric_schema::lease::FencingToken {
    fabric_schema::lease::FencingToken { persisted_gen, seq }
}

fn encode<T: Encode<()>>(value: &T) -> FabricResult<Vec<u8>> {
    minicbor::to_vec(value).map_err(|err| FabricError::InvalidState(format!("encode CBOR: {err}")))
}

fn decode<T: for<'b> Decode<'b, ()>>(bytes: &[u8]) -> FabricResult<T> {
    minicbor::decode(bytes).map_err(|err| FabricError::InvalidState(format!("decode CBOR: {err}")))
}

/// Write one frame.
///
/// # Errors
///
/// [`FabricError::InvalidState`] for a message above [`MAX_FRAME_BYTES`], and [`FabricError::Transport`] when the write fails. A frame may then be partly written, so the connection is unusable.
pub fn write_message(writer: &mut impl Write, message: &PressureMessage) -> FabricResult<()> {
    let body = encode(message)?;
    let length = u32::try_from(body.len())
        .ok()
        .filter(|length| *length as usize <= MAX_FRAME_BYTES)
        .ok_or_else(|| {
            FabricError::InvalidState(format!("frame of {} bytes is too large", body.len()))
        })?;
    let mut frame = length.to_be_bytes().to_vec();
    frame.extend(body);
    writer.write_all(&frame).map_err(|err| io_error(&err))
}

/// Read one frame, or return `None` when the peer closed the connection between frames.
///
/// # Errors
///
/// [`FabricError::InvalidState`] for a frame that is empty, above [`MAX_FRAME_BYTES`] or not a [`PressureMessage`], and [`FabricError::Transport`] when the read fails or a frame is cut short.
pub fn read_message(reader: &mut impl Read) -> FabricResult<Option<PressureMessage>> {
    let mut prefix = Vec::with_capacity(size_of::<u32>());
    reader
        .by_ref()
        .take(size_of::<u32>() as u64)
        .read_to_end(&mut prefix)
        .map_err(|err| io_error(&err))?;
    if prefix.is_empty() {
        return Ok(None);
    }
    let prefix = <[u8; 4]>::try_from(prefix.as_slice())
        .map_err(|_| FabricError::Transport("pressure socket: frame cut short".into()))?;
    let length = u32::from_be_bytes(prefix) as usize;
    if length == 0 || length > MAX_FRAME_BYTES {
        return Err(FabricError::InvalidState(format!(
            "frame of {length} bytes"
        )));
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).map_err(|err| io_error(&err))?;
    decode(&body).map(Some)
}

fn io_error(err: &io::Error) -> FabricError {
    FabricError::Transport(format!("pressure socket: {err}"))
}
