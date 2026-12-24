//! Datapaths on a real kernel. These tests need root, `/dev/cuse` and `vhci-hcd`, so they run only when they are asked for.
#![cfg(target_os = "linux")]

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use devlease::cuse::CuseDevice;
use devlease::usbip::VhciController;
use rustix::event::{poll, PollFd, PollFlags};

const VENDOR: u16 = 0xf055;
const PRODUCT: u16 = 0x1234;

/// Poll for something that the kernel does on its own time. Only a broken path uses all the attempts.
fn wait_for<T>(what: &str, mut attempt: impl FnMut() -> Option<T>) -> T {
    for _ in 0..200 {
        if let Some(found) = attempt() {
            return found;
        }
        thread::sleep(Duration::from_millis(100));
    }
    panic!("no {what}");
}

#[test]
#[ignore = "needs root and /dev/cuse"]
fn a_cuse_device_carries_bytes_both_ways() {
    let device = CuseDevice::create("devlease-example0", || {
        let (near, mut far) = UnixStream::pair()?;
        // Remote device that answers each byte with its upper case.
        thread::spawn(move || {
            let mut buffer = [0; 4096];
            while let Ok(length) = far.read(&mut buffer) {
                buffer[..length].make_ascii_uppercase();
                if length == 0 || far.write_all(&buffer[..length]).is_err() {
                    return;
                }
            }
        });
        Ok(near)
    })
    .unwrap();
    let path = Path::new("/dev/devlease-example0");
    let open = |flags| {
        fs::File::options()
            .read(true)
            .write(true)
            .custom_flags(flags)
            .open(path)
    };
    let mut file = wait_for("device node", || open(0).ok());
    file.write_all(b"hello").unwrap();
    let mut buffer = [0; 5];
    file.read_exact(&mut buffer).unwrap();
    assert_eq!(&buffer, b"HELLO");

    let nonblocking = i32::try_from(rustix::fs::OFlags::NONBLOCK.bits()).unwrap();
    let mut file = open(nonblocking).unwrap();
    let empty = file.read(&mut buffer).unwrap_err();
    assert_eq!(empty.kind(), std::io::ErrorKind::WouldBlock);
    file.write_all(b"again").unwrap();
    let mut ready = [PollFd::new(&file, PollFlags::IN)];
    let limit = rustix::event::Timespec {
        tv_sec: 20,
        tv_nsec: 0,
    };
    assert_eq!(poll(&mut ready, Some(&limit)).unwrap(), 1);
    assert_eq!(file.read(&mut buffer).unwrap(), 5);
    assert_eq!(&buffer, b"AGAIN");
    drop(file);

    drop(device);
    wait_for("removal of the device node", || {
        (!path.exists()).then_some(())
    });
}

/// USB device that answers the requests by which a kernel learns what it is.
fn serve_usb_device(mut stream: TcpStream) {
    let mut request = [0; 40];
    stream.read_exact(&mut request).unwrap();
    let mut reply = vec![0x01, 0x11, 0x00, 0x03, 0, 0, 0, 0];
    reply.resize(8 + 256, 0);
    reply.extend(&request[8..]);
    // Bus 1, device 2, high speed.
    for number in [1_u32, 2, 3] {
        reply.extend(number.to_be_bytes());
    }
    reply.extend(VENDOR.to_be_bytes());
    reply.extend(PRODUCT.to_be_bytes());
    reply.resize(8 + 312, 0);
    stream.write_all(&reply).unwrap();

    let [vendor_low, vendor_high] = VENDOR.to_le_bytes();
    let [product_low, product_high] = PRODUCT.to_le_bytes();
    let device = [
        18,
        1,
        0x00,
        0x02,
        0xff,
        0,
        0,
        64,
        vendor_low,
        vendor_high,
        product_low,
        product_high,
        0,
        1,
        0,
        0,
        0,
        1,
    ];
    let configuration = [9, 2, 18, 0, 1, 1, 0, 0x80, 50, 9, 4, 0, 0, 0, 0xff, 0, 0, 0];
    let mut header = [0; 48];
    // The kernel closes the connection when the device is detached.
    while stream.read_exact(&mut header).is_ok() {
        let word =
            |offset: usize| u32::from_be_bytes(header[offset..offset + 4].try_into().unwrap());
        let (command, inbound, length) = (word(0), word(12) == 1, word(24) as usize);
        let setup = &header[40..];
        let mut answer = vec![0; 48];
        answer[4..8].copy_from_slice(&header[4..8]);
        if command == 2 {
            // The unlinked request was answered already, which a zero status says.
            answer[3] = 4;
        } else {
            answer[3] = 3;
            if !inbound {
                stream.read_exact(&mut vec![0; length]).unwrap();
            }
            let data = match (setup[0], setup[1], setup[3]) {
                (0x80, 6, 1) => Some(&device[..]),
                (0x80, 6, 2) => Some(&configuration[..]),
                // Device status, and requests without data such as the choice of the configuration.
                (0x80, 0, _) => Some(&[0, 0][..]),
                (0x00 | 0x01, _, _) => Some(&[][..]),
                _ => None,
            };
            match data {
                Some(data) => {
                    let data = &data[..data.len().min(length)];
                    answer[24..28]
                        .copy_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
                    answer.extend(data);
                }
                // A stalled endpoint: `EPIPE`.
                None => answer[20..24].copy_from_slice(&(-32_i32).to_be_bytes()),
            }
        }
        if stream.write_all(&answer).is_err() {
            return;
        }
    }
}

fn find_usb_device() -> Option<PathBuf> {
    let has = |path: &Path, name: &str, value: u16| {
        fs::read_to_string(path.join(name)).is_ok_and(|text| text.trim() == format!("{value:04x}"))
    };
    fs::read_dir("/sys/bus/usb/devices")
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .find(|path| has(path, "idVendor", VENDOR) && has(path, "idProduct", PRODUCT))
}

#[test]
#[ignore = "needs root and vhci-hcd"]
fn a_remote_usb_device_appears_and_leaves() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let host = thread::spawn(move || serve_usb_device(listener.accept().unwrap().0));
    let controller = VhciController::open().unwrap();
    assert!(find_usb_device().is_none());
    let attached = controller
        .attach(TcpStream::connect(address).unwrap(), "1-1")
        .unwrap();
    assert_eq!(attached.device().vendor_id, VENDOR);
    let device = wait_for("USB device", find_usb_device);
    wait_for("USB configuration", || {
        let value = fs::read_to_string(device.join("bConfigurationValue")).ok()?;
        (value.trim() == "1").then_some(())
    });
    attached.detach().unwrap();
    wait_for("removal of the USB device", || {
        find_usb_device().is_none().then_some(())
    });
    host.join().unwrap();
}
