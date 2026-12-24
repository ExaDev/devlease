//! `USB/IP` import and the attributes of `vhci-hcd`, against a stand-in host and a directory in place of sysfs.

use std::io::{self, Cursor, Read, Write};

use devlease::usbip::{import, parse_vhci_status, UsbSpeed, VhciHub, VhciPortState};
use fabric_traits::FabricError;

const HEADER: &str = "hub port sta spd dev      sockfd local_busid\n";

/// `OP_REP_IMPORT` for one device.
fn import_reply(status: u32, bus_id: &str, speed: u32) -> Vec<u8> {
    let mut reply = vec![0x01, 0x11, 0x00, 0x03];
    reply.extend(status.to_be_bytes());
    if status != 0 {
        return reply;
    }
    let mut device = b"/sys/devices/example".to_vec();
    device.resize(256, 0);
    device.extend(bus_id.as_bytes());
    device.resize(288, 0);
    for number in [3_u32, 7, speed] {
        device.extend(number.to_be_bytes());
    }
    for number in [0xf055_u16, 0x1234, 0x0100] {
        device.extend(number.to_be_bytes());
    }
    device.resize(312, 0);
    reply.extend(device);
    reply
}

/// Connection to a host that has its reply ready.
struct Host {
    asked: Vec<u8>,
    reply: Cursor<Vec<u8>>,
}

impl Host {
    fn new(reply: Vec<u8>) -> Self {
        Self {
            asked: Vec::new(),
            reply: Cursor::new(reply),
        }
    }
}

impl Read for Host {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.reply.read(buffer)
    }
}

impl Write for Host {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.asked.write(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn an_import_names_the_device_and_reads_its_identity() {
    let mut host = Host::new(import_reply(0, "1-2.3", 3));
    let device = import(&mut host, "1-2.3").unwrap();
    assert_eq!(
        (device.bus_number, device.device_number, device.speed),
        (3, 7, UsbSpeed::High)
    );
    assert_eq!((device.vendor_id, device.product_id), (0xf055, 0x1234));
    assert_eq!(device.device_id(), 0x0003_0007);
    let mut expected = vec![0x01, 0x11, 0x80, 0x03, 0, 0, 0, 0];
    expected.extend(b"1-2.3");
    expected.resize(40, 0);
    assert_eq!(host.asked, expected);
}

#[test]
fn an_import_refuses_what_it_did_not_ask_for() {
    let refused = import(&mut Host::new(import_reply(1, "1-1", 3)), "1-1");
    assert!(matches!(refused, Err(FabricError::Denied(_))));
    let other = import(&mut Host::new(import_reply(0, "1-2", 3)), "1-1");
    assert!(matches!(other, Err(FabricError::InvalidState(_))));
    let speed = import(&mut Host::new(import_reply(0, "1-1", 9)), "1-1");
    assert!(matches!(speed, Err(FabricError::Unsupported(_))));
    let mut version = import_reply(0, "1-1", 3);
    version[1] = 0;
    assert!(import(&mut Host::new(version), "1-1").is_err());
    let mut short = import_reply(0, "1-1", 3);
    short.pop();
    assert!(matches!(
        import(&mut Host::new(short), "1-1"),
        Err(FabricError::Transport(_))
    ));
    for bus_id in ["", "a\0b", &"1".repeat(32)] {
        let mut host = Host::new(Vec::new());
        assert!(import(&mut host, bus_id).is_err());
        assert!(host.asked.is_empty());
    }
}

#[test]
fn status_lines_name_hub_port_and_state() {
    let status = format!(
        "{HEADER}hs  0000 004 000 00000000 000000 0-0\nhs  0001 006 003 00030007 000005 1-1\nss  0008 005 000 00000000 000000 0-0\nss  0009 007 000 00000000 000000 0-0\n"
    );
    let ports = parse_vhci_status(&status).unwrap();
    let seen: Vec<_> = ports.iter().map(|p| (p.hub, p.number, p.state)).collect();
    assert_eq!(
        seen,
        [
            (VhciHub::High, 0, VhciPortState::Free),
            (VhciHub::High, 1, VhciPortState::InUse),
            (VhciHub::Super, 8, VhciPortState::Attaching),
            (VhciHub::Super, 9, VhciPortState::Failed),
        ]
    );
    for line in ["xs 0000 004", "hs 0000", "hs 0000 003", "hs zero 004"] {
        assert!(parse_vhci_status(&format!("{HEADER}{line}\n")).is_err());
    }
}

#[cfg(unix)]
mod controller {
    use std::fs;
    use std::net::{TcpListener, TcpStream};
    use std::path::Path;
    use std::thread;

    use devlease::usbip::VhciController;

    use super::*;

    fn sysfs(statuses: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for name in ["attach", "detach"] {
            fs::write(dir.path().join(name), "").unwrap();
        }
        for (index, lines) in statuses.iter().enumerate() {
            let name = match index {
                0 => "status".into(),
                _ => format!("status.{index}"),
            };
            fs::write(dir.path().join(name), format!("{HEADER}{lines}")).unwrap();
        }
        dir
    }

    /// Connection to a host that exports `bus_id` at `speed`.
    fn host(bus_id: &'static str, speed: u32) -> TcpStream {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.read_exact(&mut [0; 40]).unwrap();
            stream.write_all(&import_reply(0, bus_id, speed)).unwrap();
        });
        TcpStream::connect(address).unwrap()
    }

    fn attribute(dir: &Path, name: &str) -> Vec<String> {
        fs::read_to_string(dir.join(name))
            .unwrap()
            .split_whitespace()
            .map(Into::into)
            .collect()
    }

    #[test]
    fn a_device_goes_to_a_free_port_of_its_speed_on_any_controller() {
        let dir = sysfs(&[
            "hs 0000 006 003 00010002 000005 1-1\nss 0008 004 000 00000000 000000 0-0\n",
            "hs 0016 004 000 00000000 000000 0-0\nss 0024 004 000 00000000 000000 0-0\n",
        ]);
        let controller = VhciController::open_at(dir.path()).unwrap();
        for (speed, port) in [(3, 16), (5, 8)] {
            let stream = host("1-1", speed);
            let same_socket = stream.try_clone().unwrap();
            let attached = controller.attach(stream, "1-1").unwrap();
            assert!(same_socket.nodelay().unwrap());
            assert!(rustix::net::sockopt::socket_keepalive(&same_socket).unwrap());
            assert_eq!(attached.port(), port);
            let written = attribute(dir.path(), "attach");
            // The second column is this process's descriptor.
            assert_eq!(written[0], port.to_string());
            assert_eq!(written[2..], [(3 << 16 | 7).to_string(), speed.to_string()]);
            attached.detach().unwrap();
            assert_eq!(attribute(dir.path(), "detach"), [port.to_string()]);
            fs::write(dir.path().join("attach"), "").unwrap();
            fs::write(dir.path().join("detach"), "").unwrap();
        }
    }

    #[test]
    fn a_full_hub_is_refused_and_nothing_is_written() {
        let dir =
            sysfs(&["hs 0000 006 003 00010002 000005 1-1\nss 0008 004 000 00000000 000000 0-0\n"]);
        let controller = VhciController::open_at(dir.path()).unwrap();
        let refused = controller.attach(host("1-1", 3), "1-1");
        assert!(matches!(refused, Err(FabricError::InvalidState(_))));
        assert!(attribute(dir.path(), "attach").is_empty());
    }

    #[test]
    fn a_kernel_without_the_controller_is_named() {
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            VhciController::open_at(dir.path()),
            Err(FabricError::Unsupported(_))
        ));
    }
}
