//! `CUSE` protocol of a remote character device, and the server on a stand-in for the kernel's channel.

use devlease::cuse::{errno, CuseBridge, Effect, MAX_TRANSFER_BYTES};
use fabric_traits::FabricError;

const OPEN: u32 = 14;
const READ: u32 = 15;
const WRITE: u32 = 16;
const RELEASE: u32 = 18;
const FSYNC: u32 = 20;
const FLUSH: u32 = 25;
const INTERRUPT: u32 = 36;
const IOCTL: u32 = 39;
const POLL: u32 = 40;
const INIT: u32 = 4096;
const O_NONBLOCK: u32 = 0o4000;
const POLLIN: u32 = 0x0001;
const POLLOUT: u32 = 0x0004;
const POLLHUP: u32 = 0x0010;

fn request(opcode: u32, unique: u64, body: &[u8]) -> Vec<u8> {
    let mut message = u32::try_from(40 + body.len())
        .unwrap()
        .to_ne_bytes()
        .to_vec();
    message.extend(opcode.to_ne_bytes());
    message.extend(unique.to_ne_bytes());
    message.extend([0; 24]);
    message.extend(body);
    message
}

fn init(major: u32, minor: u32) -> Vec<u8> {
    request(INIT, 1, &words(&[major, minor, 0, 1]))
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

/// `struct fuse_read_in` and `struct fuse_write_in` share these offsets.
fn transfer(handle: u64, size: u32, flags: u32) -> Vec<u8> {
    let mut body = handle.to_ne_bytes().to_vec();
    body.extend(0_u64.to_ne_bytes());
    body.extend(words(&[size, 0]));
    body.extend(0_u64.to_ne_bytes());
    body.extend(words(&[flags, 0]));
    body
}

fn read(unique: u64, handle: u64, size: u32, flags: u32) -> Vec<u8> {
    request(READ, unique, &transfer(handle, size, flags))
}

fn write(unique: u64, handle: u64, data: &[u8]) -> Vec<u8> {
    let mut body = transfer(handle, u32::try_from(data.len()).unwrap(), 0);
    body.extend(data);
    request(WRITE, unique, &body)
}

fn poll(unique: u64, handle: u64, kernel_handle: u64, flags: u32) -> Vec<u8> {
    let mut body = handle.to_ne_bytes().to_vec();
    body.extend(kernel_handle.to_ne_bytes());
    body.extend(words(&[flags, POLLIN]));
    request(POLL, unique, &body)
}

/// Error, request and body of a message to the kernel.
fn parse(message: &[u8]) -> (i32, u64, Vec<u8>) {
    let word = |offset: usize| message[offset..offset + 4].try_into().unwrap();
    assert_eq!(u32::from_ne_bytes(word(0)) as usize, message.len());
    (
        i32::from_ne_bytes(word(4)),
        u64::from_ne_bytes(message[8..16].try_into().unwrap()),
        message[16..].to_vec(),
    )
}

fn replies(effects: &[Effect]) -> Vec<(i32, u64, Vec<u8>)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(message) => Some(parse(message)),
            _ => None,
        })
        .collect()
}

/// Bridge with one open handle.
fn opened() -> (CuseBridge, u64) {
    let mut bridge = CuseBridge::new("example0").unwrap();
    bridge.request(&init(7, 45)).unwrap();
    let effects = bridge.request(&request(OPEN, 2, &words(&[2, 0]))).unwrap();
    let [Effect::Connect { request: 2, handle }] = effects[..] else {
        panic!("an open must connect: {effects:?}");
    };
    let replies = replies(&bridge.connected(2, handle, Ok(())));
    assert_eq!((replies[0].0, replies[0].1), (0, 2));
    assert_eq!(replies[0].2[..8], handle.to_ne_bytes());
    assert_eq!(replies[0].2.len(), 16);
    (bridge, handle)
}

#[test]
fn init_names_the_device_and_bounds_transfers() {
    let mut bridge = CuseBridge::new("example0").unwrap();
    let replies = replies(&bridge.request(&init(7, 99)).unwrap());
    let (error, unique, body) = &replies[0];
    assert_eq!((*error, *unique), (0, 1));
    assert_eq!(
        body[..32],
        words(&[7, 45, 0, 0, MAX_TRANSFER_BYTES, MAX_TRANSFER_BYTES, 0, 0])
    );
    assert_eq!(&body[72..], b"DEVNAME=example0\0");
}

#[test]
fn an_unknown_protocol_version_ends_the_channel() {
    for (major, minor) in [(6, 45), (8, 0), (7, 10)] {
        let mut bridge = CuseBridge::new("example0").unwrap();
        assert!(matches!(
            bridge.request(&init(major, minor)),
            Err(FabricError::Unsupported(_))
        ));
    }
}

#[test]
fn a_device_name_is_one_path_component() {
    for name in ["", ".", "../null", "a/b", "a\0b", "a=b"] {
        assert!(CuseBridge::new(name).is_err(), "{name:?}");
    }
}

#[test]
fn a_blocked_read_gets_the_bytes_that_arrive() {
    let (mut bridge, handle) = opened();
    assert_eq!(bridge.request(&read(3, handle, 4, 0)).unwrap(), []);
    let first = replies(&bridge.received(handle, b"abcdef"));
    assert_eq!(first, [(0, 3, b"abcd".to_vec())]);
    let rest = replies(&bridge.request(&read(4, handle, 4, 0)).unwrap());
    assert_eq!(rest, [(0, 4, b"ef".to_vec())]);
    assert_eq!(bridge.unread(handle), Some(0));
}

#[test]
fn a_nonblocking_read_without_data_fails_and_later_data_stays() {
    let (mut bridge, handle) = opened();
    let empty = replies(&bridge.request(&read(3, handle, 4, O_NONBLOCK)).unwrap());
    assert_eq!(empty, [(-errno::EAGAIN, 3, vec![])]);
    assert_eq!(bridge.received(handle, b"ab"), []);
    let full = replies(&bridge.request(&read(4, handle, 4, O_NONBLOCK)).unwrap());
    assert_eq!(full, [(0, 4, b"ab".to_vec())]);
}

#[test]
fn the_end_of_the_stream_ends_every_read_after_the_last_bytes() {
    let (mut bridge, handle) = opened();
    bridge.received(handle, b"z");
    assert_eq!(bridge.ended(handle), []);
    for (unique, data) in [(3, &b"z"[..]), (4, b""), (5, b"")] {
        let reply = replies(&bridge.request(&read(unique, handle, 4, 0)).unwrap());
        assert_eq!(reply, [(0, unique, data.to_vec())]);
    }
}

#[test]
fn a_write_replies_only_when_the_stream_took_it() {
    let (mut bridge, handle) = opened();
    let effects = bridge.request(&write(3, handle, b"hello")).unwrap();
    assert_eq!(
        effects,
        [Effect::Send {
            request: 3,
            handle,
            data: b"hello".to_vec()
        }]
    );
    assert_eq!(replies(&bridge.sent(3, Ok(()))), [(0, 3, words(&[5, 0]))]);
    bridge.request(&write(4, handle, b"x")).unwrap();
    assert_eq!(
        replies(&bridge.sent(4, Err(errno::EIO))),
        [(-errno::EIO, 4, vec![])]
    );
}

#[test]
fn an_interrupt_ends_the_request_it_names_and_no_other() {
    let (mut bridge, handle) = opened();
    bridge.request(&read(3, handle, 4, 0)).unwrap();
    bridge.request(&read(5, handle, 4, 0)).unwrap();
    bridge.request(&write(7, handle, b"x")).unwrap();
    let interrupt = |unique: u64| request(INTERRUPT, unique | 1, &unique.to_ne_bytes());
    for unique in [3, 7] {
        let reply = replies(&bridge.request(&interrupt(unique)).unwrap());
        assert_eq!(reply, [(-errno::EINTR, unique, vec![])]);
        assert_eq!(bridge.request(&interrupt(unique)).unwrap(), []);
    }
    assert_eq!(bridge.sent(7, Ok(())), []);
    assert_eq!(
        replies(&bridge.received(handle, b"data")),
        [(0, 5, b"data".to_vec())]
    );
}

#[test]
fn an_interrupted_open_closes_the_stream_that_connects_later() {
    let mut bridge = CuseBridge::new("example0").unwrap();
    bridge.request(&request(OPEN, 2, &words(&[2, 0]))).unwrap();
    let reply = replies(
        &bridge
            .request(&request(INTERRUPT, 3, &2_u64.to_ne_bytes()))
            .unwrap(),
    );
    assert_eq!(reply, [(-errno::EINTR, 2, vec![])]);
    assert_eq!(
        bridge.connected(2, 1, Ok(())),
        [Effect::Close { handle: 1 }]
    );
    assert_eq!(bridge.unread(1), None);
}

#[test]
fn poll_reports_readiness_and_wakes_once() {
    let (mut bridge, handle) = opened();
    let ready = |effects: &[Effect]| {
        u32::from_ne_bytes(replies(effects)[0].2[..4].try_into().unwrap())
            & (POLLIN | POLLOUT | POLLHUP)
    };
    assert_eq!(
        ready(&bridge.request(&poll(3, handle, 77, 1)).unwrap()),
        POLLOUT
    );
    assert_eq!(
        replies(&bridge.received(handle, b"a")),
        [(1, 0, 77_u64.to_ne_bytes().to_vec())]
    );
    assert_eq!(bridge.received(handle, b"b"), []);
    assert_eq!(
        ready(&bridge.request(&poll(4, handle, 77, 0)).unwrap()),
        POLLIN | POLLOUT
    );
    bridge.ended(handle);
    assert_eq!(
        ready(&bridge.request(&poll(5, handle, 77, 0)).unwrap()),
        POLLIN | POLLHUP
    );
}

#[test]
fn a_released_handle_is_closed_and_unknown_after() {
    let (mut bridge, handle) = opened();
    let effects = bridge
        .request(&request(RELEASE, 3, &transfer(handle, 0, 0)[..24]))
        .unwrap();
    assert_eq!(effects[0], Effect::Close { handle });
    assert_eq!(replies(&effects), [(0, 3, vec![])]);
    for message in [
        read(4, handle, 1, 0),
        write(4, handle, b"x"),
        poll(4, handle, 1, 0),
    ] {
        let reply = replies(&bridge.request(&message).unwrap());
        assert_eq!(reply, [(-errno::EBADF, 4, vec![])]);
    }
}

#[test]
fn an_ioctl_never_travels() {
    let (mut bridge, handle) = opened();
    let mut body = handle.to_ne_bytes().to_vec();
    body.extend([0; 24]);
    let reply = replies(&bridge.request(&request(IOCTL, 3, &body)).unwrap());
    assert_eq!(reply, [(-errno::ENOTTY, 3, vec![])]);
    for opcode in [FLUSH, FSYNC] {
        let reply = replies(&bridge.request(&request(opcode, 4, &body)).unwrap());
        assert_eq!(reply, [(0, 4, vec![])]);
    }
    let reply = replies(&bridge.request(&request(9999, 5, &body)).unwrap());
    assert_eq!(reply, [(-errno::ENOSYS, 5, vec![])]);
}

#[test]
fn a_request_that_is_cut_short_is_refused() {
    let (mut bridge, handle) = opened();
    let whole = write(3, handle, b"data");
    for length in [0, 3, 39, 60, whole.len() - 1] {
        assert!(bridge.request(&whole[..length]).is_err(), "{length}");
        if length >= 40 {
            let mut relabelled = whole[..length].to_vec();
            relabelled[..4].copy_from_slice(&u32::try_from(length).unwrap().to_ne_bytes());
            assert!(bridge.request(&relabelled).is_err(), "{length} relabelled");
        }
    }
}

#[cfg(unix)]
mod server {
    use std::io::{self, Read, Write};
    use std::os::unix::net::{UnixDatagram, UnixStream};
    use std::sync::mpsc::{channel, Receiver};
    use std::time::Duration;

    use devlease::cuse::CuseDevice;

    use super::*;

    /// Bound on a wait that only a broken server reaches.
    const STUCK: Duration = Duration::from_secs(20);

    /// Server whose channel is a datagram socket, which keeps message boundaries as the kernel's channel does.
    fn serve() -> (CuseDevice, UnixDatagram, Receiver<UnixStream>) {
        let (kernel, channel_end) = UnixDatagram::pair().unwrap();
        kernel.set_read_timeout(Some(STUCK)).unwrap();
        let (peers, connected) = channel();
        let device = CuseDevice::serve(channel_end.into(), "example0", move || {
            let (near, far) = UnixStream::pair()?;
            far.set_read_timeout(Some(STUCK))?;
            peers.send(far).map_err(io::Error::other)?;
            Ok(near)
        })
        .unwrap();
        (device, kernel, connected)
    }

    fn receive(kernel: &UnixDatagram) -> (i32, u64, Vec<u8>) {
        let mut buffer = vec![0; 4096];
        let length = kernel.recv(&mut buffer).unwrap();
        parse(&buffer[..length])
    }

    fn open(kernel: &UnixDatagram, unique: u64) -> u64 {
        kernel
            .send(&request(OPEN, unique, &words(&[2, 0])))
            .unwrap();
        let (error, replied, body) = receive(kernel);
        assert_eq!((error, replied), (0, unique));
        u64::from_ne_bytes(body[..8].try_into().unwrap())
    }

    #[test]
    fn each_open_has_its_own_stream() {
        let (_device, kernel, connected) = serve();
        let first = open(&kernel, 2);
        let mut first_peer = connected.recv_timeout(STUCK).unwrap();
        let second = open(&kernel, 3);
        let mut second_peer = connected.recv_timeout(STUCK).unwrap();
        assert_ne!(first, second);

        kernel.send(&write(4, second, b"to second")).unwrap();
        assert_eq!(receive(&kernel), (0, 4, words(&[9, 0])));
        let mut buffer = [0; 9];
        second_peer.read_exact(&mut buffer).unwrap();
        assert_eq!(&buffer, b"to second");

        kernel.send(&read(5, first, 64, 0)).unwrap();
        first_peer.write_all(b"from first").unwrap();
        assert_eq!(receive(&kernel), (0, 5, b"from first".to_vec()));
    }

    #[test]
    fn a_release_closes_the_stream() {
        let (_device, kernel, connected) = serve();
        let handle = open(&kernel, 2);
        let mut peer = connected.recv_timeout(STUCK).unwrap();
        kernel
            .send(&request(RELEASE, 3, &transfer(handle, 0, 0)[..24]))
            .unwrap();
        assert_eq!(receive(&kernel), (0, 3, vec![]));
        assert_eq!(peer.read(&mut [0; 1]).unwrap(), 0);
    }

    #[test]
    fn a_peer_that_leaves_ends_a_blocked_read() {
        let (_device, kernel, connected) = serve();
        let handle = open(&kernel, 2);
        let peer = connected.recv_timeout(STUCK).unwrap();
        kernel.send(&read(3, handle, 64, 0)).unwrap();
        drop(peer);
        assert_eq!(receive(&kernel), (0, 3, vec![]));
    }

    #[test]
    fn an_open_without_a_remote_device_fails() {
        let (kernel, channel_end) = UnixDatagram::pair().unwrap();
        kernel.set_read_timeout(Some(STUCK)).unwrap();
        let _device = CuseDevice::serve(channel_end.into(), "example0", || {
            Err::<UnixStream, _>(io::Error::from_raw_os_error(19))
        })
        .unwrap();
        kernel.send(&request(OPEN, 2, &words(&[2, 0]))).unwrap();
        assert_eq!(receive(&kernel), (-19, 2, vec![]));
    }

    #[test]
    fn dropping_the_device_closes_every_stream() {
        let (device, kernel, connected) = serve();
        open(&kernel, 2);
        let mut peer = connected.recv_timeout(STUCK).unwrap();
        drop(device);
        assert_eq!(peer.read(&mut [0; 1]).unwrap(), 0);
    }

    #[test]
    fn a_peer_that_sends_without_a_reader_is_held_back() {
        let (_device, kernel, connected) = serve();
        let handle = open(&kernel, 2);
        let mut peer = connected.recv_timeout(STUCK).unwrap();
        peer.set_nonblocking(true).unwrap();
        // The device buffers a bounded amount, so a peer that sends more has to stop.
        let limit = 64 * MAX_TRANSFER_BYTES as usize;
        let block = vec![7; 4096];
        let mut taken = 0;
        let mut refusals = 0;
        while refusals < 100 && taken < limit {
            match peer.write(&block) {
                Ok(length) => (taken, refusals) = (taken + length, 0),
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    refusals += 1;
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => panic!("{err}"),
            }
        }
        assert!(taken < limit, "the device took all {taken} bytes");
        // Reading makes room again, and loses nothing.
        let mut read_back = 0;
        for unique in (4..).step_by(2) {
            kernel.send(&read(unique, handle, 1024, 0)).unwrap();
            let (error, _, data) = receive(&kernel);
            assert_eq!(error, 0);
            assert!(data.iter().all(|byte| *byte == 7));
            read_back += data.len();
            if read_back == taken {
                break;
            }
        }
    }
}
