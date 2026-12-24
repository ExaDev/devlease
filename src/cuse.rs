//! Character device in the guest whose bytes come from a device on another host, over `CUSE` (`CONFIG_CUSE`).
//!
//! The kernel sends each file operation on the device as a FUSE request to whoever has `/dev/cuse` open. [`CuseBridge`] is the protocol without any I/O: it turns requests and remote bytes into [`Effect`]s. [`CuseDevice`] runs it on a real channel, with one remote stream for each open of the device.
//!
//! Only bytes travel. Every `ioctl` fails with `ENOTTY`, because its argument is a pointer that has no meaning on the other host. Line settings such as a baud rate are therefore made where the device is attached.
//!
//! Layouts and numbers are those of `include/uapi/linux/fuse.h`, in the byte order of the machine.

use std::collections::{BTreeMap, VecDeque};

use fabric_traits::{FabricError, FabricResult};

/// Most bytes in one read or write of the device.
pub const MAX_TRANSFER_BYTES: u32 = 64 * 1024;

/// Smallest buffer that holds any request: the kernel refuses a read into less than its own minimum of 8192 bytes beside the data of a write.
pub const REQUEST_BUFFER_BYTES: usize = MAX_TRANSFER_BYTES as usize + 8192;

const FUSE_KERNEL_VERSION: u32 = 7;
/// Protocol minor whose layouts this module uses.
const FUSE_KERNEL_MINOR_VERSION: u32 = 45;
/// First minor with `CUSE`.
const CUSE_MIN_MINOR_VERSION: u32 = 11;

const FUSE_OPEN: u32 = 14;
const FUSE_READ: u32 = 15;
const FUSE_WRITE: u32 = 16;
const FUSE_RELEASE: u32 = 18;
const FUSE_FSYNC: u32 = 20;
const FUSE_FLUSH: u32 = 25;
const FUSE_INTERRUPT: u32 = 36;
const FUSE_IOCTL: u32 = 39;
const FUSE_POLL: u32 = 40;
const CUSE_INIT: u32 = 4096;

const FUSE_NOTIFY_POLL: i32 = 1;
const FUSE_POLL_SCHEDULE_NOTIFY: u32 = 1;
const FOPEN_DIRECT_IO: u32 = 1;
const FOPEN_NONSEEKABLE: u32 = 1 << 2;

const IN_HEADER_BYTES: usize = 40;
const OUT_HEADER_BYTES: usize = 16;
/// `struct fuse_write_in`, before the data.
const WRITE_IN_BYTES: usize = 40;

const O_NONBLOCK: u32 = 0o4000;
const POLLIN: u32 = 0x0001 | 0x0040;
const POLLOUT: u32 = 0x0004 | 0x0100;
const POLLHUP: u32 = 0x0010;

/// Linux error numbers of the replies.
pub mod errno {
    pub const EINTR: i32 = 4;
    pub const EIO: i32 = 5;
    pub const EBADF: i32 = 9;
    pub const EAGAIN: i32 = 11;
    pub const ENOTTY: i32 = 25;
    pub const ENOSYS: i32 = 38;
}

/// Work that the protocol leaves to its caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    /// Write these bytes to the channel in one call.
    Reply(Vec<u8>),
    /// Open a remote stream for `handle`, then call [`CuseBridge::connected`].
    Connect { request: u64, handle: u64 },
    /// Send `data` on the stream of `handle` after all that was sent before, then call [`CuseBridge::sent`].
    Send {
        request: u64,
        handle: u64,
        data: Vec<u8>,
    },
    /// Close the stream of `handle`.
    Close { handle: u64 },
}

#[derive(Debug, Default)]
struct Handle {
    received: VecDeque<u8>,
    /// The remote stream has no more bytes.
    ended: bool,
    /// Blocked reads: request and size.
    reads: VecDeque<(u64, usize)>,
    /// Kernel handle to wake when the device becomes readable.
    poll: Option<u64>,
}

/// State of one device's channel.
#[derive(Debug)]
pub struct CuseBridge {
    device_name: String,
    last_handle: u64,
    handles: BTreeMap<u64, Handle>,
    /// Opens that wait for their remote stream, by request.
    opening: BTreeMap<u64, u64>,
    /// Writes that the remote stream has not taken yet, by request.
    writing: BTreeMap<u64, usize>,
}

/// Fields of a request at fixed offsets.
struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn bytes<const N: usize>(&self, offset: usize) -> FabricResult<[u8; N]> {
        self.0
            .get(offset..offset + N)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or_else(|| {
                FabricError::InvalidState(format!(
                    "CUSE request of {} bytes is cut short",
                    self.0.len()
                ))
            })
    }

    fn u32(&self, offset: usize) -> FabricResult<u32> {
        self.bytes(offset).map(u32::from_ne_bytes)
    }

    fn u64(&self, offset: usize) -> FabricResult<u64> {
        self.bytes(offset).map(u64::from_ne_bytes)
    }
}

impl CuseBridge {
    /// Serve a device that appears as `/dev/<device_name>`.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] for a name that is empty or not one path component.
    pub fn new(device_name: &str) -> FabricResult<Self> {
        if device_name.is_empty()
            || device_name.starts_with('.')
            || device_name.contains(['/', '\0', '='])
        {
            return Err(FabricError::InvalidState(format!(
                "'{device_name}' is not a device name"
            )));
        }
        Ok(Self {
            device_name: device_name.into(),
            last_handle: 0,
            handles: BTreeMap::new(),
            opening: BTreeMap::new(),
            writing: BTreeMap::new(),
        })
    }

    /// Bytes received for `handle` that no read has taken, or `None` when it is closed. A caller stops reading from the remote stream while this is high.
    #[must_use]
    pub fn unread(&self, handle: u64) -> Option<usize> {
        self.handles.get(&handle).map(|state| state.received.len())
    }

    /// Take one request from the channel.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] for a request that is malformed or that speaks an unknown protocol version. The channel is then unusable.
    pub fn request(&mut self, message: &[u8]) -> FabricResult<Vec<Effect>> {
        let header = Fields(message);
        if header.u32(0)? as usize != message.len() {
            return Err(FabricError::InvalidState(format!(
                "CUSE request of {} bytes has another length in its header",
                message.len()
            )));
        }
        let opcode = header.u32(4)?;
        let request = header.u64(8)?;
        let body = Fields(message.get(IN_HEADER_BYTES..).unwrap_or_default());
        match opcode {
            CUSE_INIT => self.initialize(request, &body),
            FUSE_OPEN => {
                self.last_handle += 1;
                self.opening.insert(request, self.last_handle);
                Ok(vec![Effect::Connect {
                    request,
                    handle: self.last_handle,
                }])
            }
            FUSE_READ => {
                let (handle, size) = (body.u64(0)?, body.u32(16)? as usize);
                let nonblocking = body.u32(32)? & O_NONBLOCK != 0;
                Ok(self.read(request, handle, size, nonblocking))
            }
            FUSE_WRITE => {
                let (handle, size) = (body.u64(0)?, body.u32(16)? as usize);
                let data = body.0.get(WRITE_IN_BYTES..).unwrap_or_default();
                if data.len() != size {
                    return Err(FabricError::InvalidState(format!(
                        "CUSE write of {size} bytes carries {}",
                        data.len()
                    )));
                }
                if !self.handles.contains_key(&handle) {
                    return Ok(vec![failure(request, errno::EBADF)]);
                }
                self.writing.insert(request, size);
                Ok(vec![Effect::Send {
                    request,
                    handle,
                    data: data.to_vec(),
                }])
            }
            FUSE_POLL => {
                let (handle, kernel_handle) = (body.u64(0)?, body.u64(8)?);
                let flags = body.u32(16)?;
                let Some(state) = self.handles.get_mut(&handle) else {
                    return Ok(vec![failure(request, errno::EBADF)]);
                };
                if flags & FUSE_POLL_SCHEDULE_NOTIFY != 0 {
                    state.poll = Some(kernel_handle);
                }
                let readable = state.ended || !state.received.is_empty();
                let ready =
                    if readable { POLLIN } else { 0 } | if state.ended { POLLHUP } else { POLLOUT };
                Ok(vec![reply(
                    request,
                    &[ready.to_ne_bytes(), 0_u32.to_ne_bytes()].concat(),
                )])
            }
            FUSE_RELEASE => {
                let handle = body.u64(0)?;
                self.handles.remove(&handle);
                Ok(vec![Effect::Close { handle }, reply(request, &[])])
            }
            FUSE_FLUSH | FUSE_FSYNC => Ok(vec![reply(request, &[])]),
            FUSE_INTERRUPT => Ok(self.interrupt(body.u64(0)?)),
            FUSE_IOCTL => Ok(vec![failure(request, errno::ENOTTY)]),
            _ => Ok(vec![failure(request, errno::ENOSYS)]),
        }
    }

    fn initialize(&self, request: u64, body: &Fields<'_>) -> FabricResult<Vec<Effect>> {
        let (major, minor) = (body.u32(0)?, body.u32(4)?);
        if major != FUSE_KERNEL_VERSION || minor < CUSE_MIN_MINOR_VERSION {
            return Err(FabricError::Unsupported(format!(
                "CUSE protocol {major}.{minor}"
            )));
        }
        // `struct cuse_init_out`. A zero device number asks the kernel for a free one.
        let mut out = Vec::new();
        for field in [
            major,
            minor.min(FUSE_KERNEL_MINOR_VERSION),
            0,
            0,
            MAX_TRANSFER_BYTES,
            MAX_TRANSFER_BYTES,
            0,
            0,
        ] {
            out.extend(field.to_ne_bytes());
        }
        out.extend([0; 40]);
        out.extend(format!("DEVNAME={}\0", self.device_name).as_bytes());
        Ok(vec![reply(request, &out)])
    }

    fn read(&mut self, request: u64, handle: u64, size: usize, nonblocking: bool) -> Vec<Effect> {
        let Some(state) = self.handles.get_mut(&handle) else {
            return vec![failure(request, errno::EBADF)];
        };
        if nonblocking && state.received.is_empty() && !state.ended {
            return vec![failure(request, errno::EAGAIN)];
        }
        state.reads.push_back((request, size));
        state.answer_reads()
    }

    /// A signal reached a process that waits for `request`. The kernel keeps the process waiting until the request has a reply.
    fn interrupt(&mut self, request: u64) -> Vec<Effect> {
        let mut found =
            self.opening.remove(&request).is_some() || self.writing.remove(&request).is_some();
        for state in self.handles.values_mut() {
            let before = state.reads.len();
            state.reads.retain(|(pending, _)| *pending != request);
            found |= state.reads.len() != before;
        }
        // Without a match the reply is on its way, and the kernel drops the interrupt.
        if found {
            vec![failure(request, errno::EINTR)]
        } else {
            Vec::new()
        }
    }

    /// Finish the open that [`Effect::Connect`] started, with a Linux error number when there is no stream.
    pub fn connected(&mut self, request: u64, handle: u64, result: Result<(), i32>) -> Vec<Effect> {
        if self.opening.remove(&request).is_none() {
            // The open was interrupted and has its reply.
            return vec![Effect::Close { handle }];
        }
        if let Err(code) = result {
            return vec![Effect::Close { handle }, failure(request, code)];
        }
        self.handles.insert(handle, Handle::default());
        let mut out = handle.to_ne_bytes().to_vec();
        out.extend((FOPEN_DIRECT_IO | FOPEN_NONSEEKABLE).to_ne_bytes());
        out.extend(0_i32.to_ne_bytes());
        vec![reply(request, &out)]
    }

    /// Finish the write that [`Effect::Send`] started, with a Linux error number when the stream refused the data. An interrupted write has its reply, although the stream may have taken the data.
    pub fn sent(&mut self, request: u64, result: Result<(), i32>) -> Vec<Effect> {
        let Some(size) = self.writing.remove(&request) else {
            return Vec::new();
        };
        match result {
            Err(code) => vec![failure(request, code)],
            Ok(()) => {
                let size = u32::try_from(size).unwrap_or(MAX_TRANSFER_BYTES);
                vec![reply(
                    request,
                    &[size.to_ne_bytes(), 0_u32.to_ne_bytes()].concat(),
                )]
            }
        }
    }

    /// Bytes arrived on the stream of `handle`.
    pub fn received(&mut self, handle: u64, data: &[u8]) -> Vec<Effect> {
        let Some(state) = self.handles.get_mut(&handle) else {
            return Vec::new();
        };
        state.received.extend(data);
        state.wake()
    }

    /// The stream of `handle` ended. Reads get what is left and then an end of file.
    pub fn ended(&mut self, handle: u64) -> Vec<Effect> {
        let Some(state) = self.handles.get_mut(&handle) else {
            return Vec::new();
        };
        state.ended = true;
        state.wake()
    }
}

impl Handle {
    fn wake(&mut self) -> Vec<Effect> {
        let mut effects = self.answer_reads();
        if self.ended || !self.received.is_empty() {
            if let Some(kernel_handle) = self.poll.take() {
                effects.push(notify_poll(kernel_handle));
            }
        }
        effects
    }

    fn answer_reads(&mut self) -> Vec<Effect> {
        let mut effects = Vec::new();
        while self.ended || !self.received.is_empty() {
            let Some((request, size)) = self.reads.pop_front() else {
                break;
            };
            let taken = size.min(self.received.len());
            let data: Vec<u8> = self.received.drain(..taken).collect();
            effects.push(reply(request, &data));
        }
        effects
    }
}

fn frame(code: i32, request: u64, body: &[u8]) -> Effect {
    let length =
        u32::try_from(OUT_HEADER_BYTES + body.len()).expect("a reply holds at most one transfer");
    let mut message = length.to_ne_bytes().to_vec();
    message.extend(code.to_ne_bytes());
    message.extend(request.to_ne_bytes());
    message.extend(body);
    Effect::Reply(message)
}

fn reply(request: u64, body: &[u8]) -> Effect {
    frame(0, request, body)
}

fn failure(request: u64, code: i32) -> Effect {
    frame(-code, request, &[])
}

/// Notifications have no request, and carry their code in the place of the error.
fn notify_poll(kernel_handle: u64) -> Effect {
    frame(FUSE_NOTIFY_POLL, 0, &kernel_handle.to_ne_bytes())
}

#[cfg(unix)]
pub use device::{CuseDevice, RemoteStream, CUSE_CHANNEL_PATH};

#[cfg(unix)]
mod device {
    use std::collections::BTreeMap;
    use std::io::{self, Read, Write};
    use std::net::{Shutdown, TcpStream};
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};

    use fabric_traits::{FabricError, FabricResult};
    use rustix::event::{poll, PollFd, PollFlags};
    use rustix::io::Errno;

    use super::{errno, CuseBridge, Effect, MAX_TRANSFER_BYTES, REQUEST_BUFFER_BYTES};

    /// Channel that creates a device each time it is opened.
    pub const CUSE_CHANNEL_PATH: &str = "/dev/cuse";

    /// Received bytes of one open at which reading from the remote stream pauses.
    const UNREAD_LIMIT: usize = 4 * MAX_TRANSFER_BYTES as usize;

    /// Byte stream to a device on another host. One thread reads while another writes.
    pub trait RemoteStream: Send + Sync + 'static {
        /// As [`Read::read`].
        fn receive(&self, buffer: &mut [u8]) -> io::Result<usize>;
        /// As [`Write::write_all`].
        fn send(&self, data: &[u8]) -> io::Result<()>;
        /// End the stream, and with it any call that is blocked on it.
        fn close(&self);
    }

    macro_rules! remote_stream {
        ($($stream:ty),*) => {$(
            impl RemoteStream for $stream {
                fn receive(&self, buffer: &mut [u8]) -> io::Result<usize> {
                    let mut stream = self;
                    stream.read(buffer)
                }

                fn send(&self, data: &[u8]) -> io::Result<()> {
                    let mut stream = self;
                    stream.write_all(data)
                }

                fn close(&self) {
                    // An error means that the peer has closed the stream already.
                    let _ = self.shutdown(Shutdown::Both);
                }
            }
        )*};
    }
    remote_stream!(TcpStream, UnixStream);

    type Connect<S> = Box<dyn Fn() -> io::Result<S> + Send + Sync>;

    struct Open<S> {
        stream: Arc<S>,
        writes: Sender<(u64, Vec<u8>)>,
    }

    struct State<S> {
        bridge: CuseBridge,
        open: BTreeMap<u64, Open<S>>,
        closing: bool,
    }

    struct Shared<S> {
        channel: OwnedFd,
        connect: Connect<S>,
        state: Mutex<State<S>>,
        /// Signalled when unread bytes were taken or an open ended.
        drained: Condvar,
    }

    /// Running device. It exists in the guest from the kernel's first request until this value is dropped.
    pub struct CuseDevice {
        stop: Option<OwnedFd>,
        server: Option<JoinHandle<FabricResult<()>>>,
    }

    impl CuseDevice {
        /// Create `/dev/<device_name>` through the kernel's own channel. Each open of it calls `connect` for a stream of its own.
        ///
        /// # Errors
        ///
        /// [`FabricError::Unsupported`] when the kernel has no `CUSE`, and otherwise as [`Self::serve`].
        pub fn create<S: RemoteStream>(
            device_name: &str,
            connect: impl Fn() -> io::Result<S> + Send + Sync + 'static,
        ) -> FabricResult<Self> {
            let channel = std::fs::File::options()
                .read(true)
                .write(true)
                .open(CUSE_CHANNEL_PATH)
                .map_err(|err| {
                    FabricError::Unsupported(format!("open {CUSE_CHANNEL_PATH}: {err}"))
                })?;
            Self::serve(channel.into(), device_name, connect)
        }

        /// As [`Self::create`], on a channel that is open already.
        ///
        /// # Errors
        ///
        /// [`FabricError::InvalidState`] for a bad device name, and [`FabricError::Transport`] when the server cannot start.
        pub fn serve<S: RemoteStream>(
            channel: OwnedFd,
            device_name: &str,
            connect: impl Fn() -> io::Result<S> + Send + Sync + 'static,
        ) -> FabricResult<Self> {
            let shared = Arc::new(Shared {
                channel,
                connect: Box::new(connect),
                state: Mutex::new(State {
                    bridge: CuseBridge::new(device_name)?,
                    open: BTreeMap::new(),
                    closing: false,
                }),
                drained: Condvar::new(),
            });
            let (stopped, stop) = rustix::pipe::pipe()
                .map_err(|err| FabricError::Transport(format!("create a pipe: {err}")))?;
            let server = thread::Builder::new()
                .name("cuse".into())
                .spawn(move || {
                    let result = shared.run(&stopped);
                    shared.close_all();
                    result
                })
                .map_err(|err| FabricError::Transport(format!("start a CUSE thread: {err}")))?;
            Ok(Self {
                stop: Some(stop),
                server: Some(server),
            })
        }

        /// Wait until the kernel ends the channel.
        ///
        /// # Errors
        ///
        /// The error that ended the server.
        pub fn join(mut self) -> FabricResult<()> {
            match self.server.take().map(JoinHandle::join) {
                Some(Ok(result)) => result,
                _ => Err(FabricError::Transport("the CUSE thread panicked".into())),
            }
        }
    }

    impl Drop for CuseDevice {
        fn drop(&mut self) {
            // Closing the write end wakes the server's `poll`.
            self.stop = None;
            if let Some(server) = self.server.take() {
                // The owner who drops the device no longer asks why it ended.
                let _ = server.join();
            }
        }
    }

    impl<S: RemoteStream> Shared<S> {
        fn run(self: &Arc<Self>, stopped: &OwnedFd) -> FabricResult<()> {
            let mut buffer = vec![0; REQUEST_BUFFER_BYTES];
            loop {
                let mut ready = [
                    PollFd::new(&self.channel, PollFlags::IN),
                    PollFd::new(stopped, PollFlags::IN),
                ];
                match poll(&mut ready, None) {
                    Ok(_) => {}
                    Err(Errno::INTR) => continue,
                    Err(err) => return Err(channel_error(err)),
                }
                if !ready[1].revents().is_empty() {
                    return Ok(());
                }
                let length = match rustix::io::read(&self.channel, &mut buffer) {
                    // The process that made the request was killed before the read.
                    Err(Errno::NOENT | Errno::INTR | Errno::AGAIN) => continue,
                    // The kernel has ended the channel.
                    Err(Errno::NODEV) | Ok(0) => return Ok(()),
                    Err(err) => return Err(channel_error(err)),
                    Ok(length) => length,
                };
                self.update(|bridge| bridge.request(&buffer[..length]))?;
            }
        }

        /// Change the protocol state and carry out what follows from it.
        fn update(
            self: &Arc<Self>,
            change: impl FnOnce(&mut CuseBridge) -> FabricResult<Vec<Effect>>,
        ) -> FabricResult<()> {
            let mut state = self
                .state
                .lock()
                .map_err(|_| FabricError::Transport("CUSE state lock poisoned".into()))?;
            for effect in change(&mut state.bridge)? {
                match effect {
                    // The state stays locked, so that replies leave in the order of the changes. The channel never blocks a writer.
                    Effect::Reply(message) => match rustix::io::write(&self.channel, &message) {
                        // The process no longer waits for this reply.
                        Ok(_) | Err(Errno::NOENT) => {}
                        Err(err) => return Err(channel_error(err)),
                    },
                    Effect::Connect { request, handle } => {
                        let shared = Arc::clone(self);
                        thread::Builder::new()
                            .name("cuse-reader".into())
                            .spawn(move || shared.open(request, handle))
                            .map_err(|err| {
                                FabricError::Transport(format!("start a CUSE thread: {err}"))
                            })?;
                    }
                    Effect::Send {
                        request,
                        handle,
                        data,
                    } => {
                        if let Some(open) = state.open.get(&handle) {
                            // The writer thread ends only after its sender has gone from `open`.
                            let _ = open.writes.send((request, data));
                        }
                    }
                    Effect::Close { handle } => {
                        if let Some(open) = state.open.remove(&handle) {
                            open.stream.close();
                        }
                    }
                }
            }
            drop(state);
            self.drained.notify_all();
            Ok(())
        }

        /// Connect the stream of one open, and then carry its incoming bytes. An error of the channel ends the server's own loop as well, so it is not reported here.
        fn open(self: &Arc<Self>, request: u64, handle: u64) {
            let stream = match (self.connect)() {
                Ok(stream) => Arc::new(stream),
                Err(err) => {
                    let code = err.raw_os_error().unwrap_or(errno::EIO);
                    let _ = self.update(|bridge| Ok(bridge.connected(request, handle, Err(code))));
                    return;
                }
            };
            let (writes, outgoing) = channel();
            {
                let Ok(mut state) = self.state.lock() else {
                    return;
                };
                if state.closing {
                    return;
                }
                state.open.insert(
                    handle,
                    Open {
                        stream: Arc::clone(&stream),
                        writes,
                    },
                );
            }
            let writer = {
                let (shared, stream) = (Arc::clone(self), Arc::clone(&stream));
                thread::Builder::new()
                    .name("cuse-writer".into())
                    .spawn(move || shared.send_all(&stream, &outgoing))
            };
            let connected = writer.map(drop).map_err(|_| errno::EAGAIN);
            if self
                .update(|bridge| Ok(bridge.connected(request, handle, connected)))
                .is_ok()
            {
                self.receive_all(&stream, handle);
            }
        }

        fn send_all(self: &Arc<Self>, stream: &S, outgoing: &Receiver<(u64, Vec<u8>)>) {
            while let Ok((request, data)) = outgoing.recv() {
                let result = stream
                    .send(&data)
                    .map_err(|err| err.raw_os_error().unwrap_or(errno::EIO));
                if self
                    .update(|bridge| Ok(bridge.sent(request, result)))
                    .is_err()
                {
                    return;
                }
            }
        }

        fn receive_all(self: &Arc<Self>, stream: &S, handle: u64) {
            let mut buffer = vec![0; MAX_TRANSFER_BYTES as usize];
            loop {
                {
                    let Ok(state) = self.state.lock() else {
                        return;
                    };
                    let full = |state: &mut State<S>| {
                        !state.closing
                            && state
                                .bridge
                                .unread(handle)
                                .is_some_and(|unread| unread >= UNREAD_LIMIT)
                    };
                    let Ok(state) = self.drained.wait_while(state, full) else {
                        return;
                    };
                    if state.closing || state.bridge.unread(handle).is_none() {
                        return;
                    }
                }
                let received = match stream.receive(&mut buffer) {
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    // A stream that failed gives no more bytes, like one that ended.
                    Err(_) | Ok(0) => None,
                    Ok(length) => Some(&buffer[..length]),
                };
                let updated = self.update(|bridge| {
                    Ok(match received {
                        Some(data) => bridge.received(handle, data),
                        None => bridge.ended(handle),
                    })
                });
                if received.is_none() || updated.is_err() {
                    return;
                }
            }
        }

        fn close_all(&self) {
            if let Ok(mut state) = self.state.lock() {
                state.closing = true;
                for open in std::mem::take(&mut state.open).into_values() {
                    open.stream.close();
                }
            }
            self.drained.notify_all();
        }
    }

    fn channel_error(err: Errno) -> FabricError {
        FabricError::Transport(format!("CUSE channel: {err}"))
    }
}
