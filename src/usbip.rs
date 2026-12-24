//! USB device of another host in this kernel, over `USB/IP` and the `vhci-hcd` virtual host controller.
//!
//! [`import`] asks the device's host for the device on a TCP connection. [`VhciController::attach`] hands that connection to the kernel, which from then on carries the USB requests on it. The formats are those of `tools/usb/usbip` and `drivers/usb/usbip/vhci_sysfs.c` in the kernel.

use std::io::{Read, Write};

use fabric_traits::{FabricError, FabricResult};

/// Protocol version 1.1.1.
const USBIP_VERSION: u16 = 0x0111;
const OP_REQ_IMPORT: u16 = 0x8003;
const OP_REP_IMPORT: u16 = 0x0003;
const BUS_ID_BYTES: usize = 32;
const DEVICE_PATH_BYTES: usize = 256;
/// `struct usbip_usb_device`.
const DEVICE_BYTES: usize = 312;

/// Speed of a USB device, with the numbers of the kernel's `enum usb_device_speed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum UsbSpeed {
    Low = 1,
    Full = 2,
    High = 3,
    Wireless = 4,
    Super = 5,
    SuperPlus = 6,
}

impl UsbSpeed {
    fn from_wire(value: u32) -> FabricResult<Self> {
        [
            Self::Low,
            Self::Full,
            Self::High,
            Self::Wireless,
            Self::Super,
            Self::SuperPlus,
        ]
        .into_iter()
        .find(|speed| *speed as u32 == value)
        .ok_or_else(|| FabricError::Unsupported(format!("USB speed {value}")))
    }

    /// Hub of the virtual controller that takes devices of this speed.
    #[must_use]
    pub const fn hub(self) -> VhciHub {
        match self {
            Self::Super | Self::SuperPlus => VhciHub::Super,
            Self::Low | Self::Full | Self::High | Self::Wireless => VhciHub::High,
        }
    }
}

/// Device that a host has exported to this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedDevice {
    pub bus_id: String,
    pub bus_number: u32,
    pub device_number: u32,
    pub speed: UsbSpeed,
    pub vendor_id: u16,
    pub product_id: u16,
}

impl ImportedDevice {
    /// Identity of the device on its own host, as `vhci-hcd` puts it into every request.
    #[must_use]
    pub const fn device_id(&self) -> u32 {
        self.bus_number << 16 | self.device_number
    }
}

/// Ask the `USB/IP` host at the other end of `stream` for the device `bus_id`. After success the stream carries the device's USB requests.
///
/// # Errors
///
/// [`FabricError::InvalidState`] for a bus id that does not fit or a malformed reply, [`FabricError::Denied`] when the host does not export the device, and [`FabricError::Transport`] when the connection fails.
pub fn import(stream: &mut (impl Read + Write), bus_id: &str) -> FabricResult<ImportedDevice> {
    if bus_id.is_empty() || bus_id.len() >= BUS_ID_BYTES || bus_id.contains('\0') {
        return Err(FabricError::InvalidState(format!(
            "'{bus_id}' is not a USB bus id"
        )));
    }
    let mut request = Vec::new();
    request.extend(USBIP_VERSION.to_be_bytes());
    request.extend(OP_REQ_IMPORT.to_be_bytes());
    request.extend(0_u32.to_be_bytes());
    request.extend(bus_id.as_bytes());
    request.resize(8 + BUS_ID_BYTES, 0);
    let transport = |err: std::io::Error| FabricError::Transport(format!("USB/IP: {err}"));
    stream.write_all(&request).map_err(transport)?;
    stream.flush().map_err(transport)?;

    let mut header = [0; 8];
    stream.read_exact(&mut header).map_err(transport)?;
    let (version, code) = (be16(&header, 0), be16(&header, 2));
    if version != USBIP_VERSION || code != OP_REP_IMPORT {
        return Err(FabricError::InvalidState(format!(
            "USB/IP reply {code:#06x} of version {version:#06x}"
        )));
    }
    let refusal = be32(&header, 4);
    if refusal != 0 {
        return Err(FabricError::Denied(format!(
            "the host does not export USB device '{bus_id}': status {refusal}"
        )));
    }
    let mut device = [0; DEVICE_BYTES];
    stream.read_exact(&mut device).map_err(transport)?;
    let name = &device[DEVICE_PATH_BYTES..DEVICE_PATH_BYTES + BUS_ID_BYTES];
    let name = name.split(|byte| *byte == 0).next().unwrap_or_default();
    if name != bus_id.as_bytes() {
        return Err(FabricError::InvalidState(format!(
            "asked for USB device '{bus_id}' and got '{}'",
            String::from_utf8_lossy(name)
        )));
    }
    let numbers = DEVICE_PATH_BYTES + BUS_ID_BYTES;
    let (bus_number, device_number) = (be32(&device, numbers), be32(&device, numbers + 4));
    if bus_number > 0xffff || device_number > 0xffff {
        return Err(FabricError::InvalidState(format!(
            "USB device number {bus_number}.{device_number}"
        )));
    }
    Ok(ImportedDevice {
        bus_id: bus_id.into(),
        bus_number,
        device_number,
        speed: UsbSpeed::from_wire(be32(&device, numbers + 8))?,
        vendor_id: be16(&device, numbers + 12),
        product_id: be16(&device, numbers + 14),
    })
}

fn be16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([bytes[offset], bytes[offset + 1]])
}

fn be32(bytes: &[u8], offset: usize) -> u32 {
    u32::from(be16(bytes, offset)) << 16 | u32::from(be16(bytes, offset + 2))
}

/// Root hub of the virtual controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VhciHub {
    High,
    Super,
}

/// Port of the virtual controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VhciPort {
    pub hub: VhciHub,
    pub number: u32,
    pub state: VhciPortState,
}

/// What a port of the virtual controller does, from the kernel's `enum usbip_device_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VhciPortState {
    Free,
    /// A device is attached and has no USB address yet.
    Attaching,
    InUse,
    Failed,
}

/// Parse a `status` attribute of the controller.
///
/// # Errors
///
/// [`FabricError::InvalidState`] for a line that the kernel does not write.
pub fn parse_vhci_status(status: &str) -> FabricResult<Vec<VhciPort>> {
    status
        .lines()
        .skip(1)
        .map(|line| {
            let mut columns = line.split_whitespace();
            let hub = match columns.next() {
                Some("hs") => Some(VhciHub::High),
                Some("ss") => Some(VhciHub::Super),
                _ => None,
            };
            let mut number = || columns.next().and_then(|column| column.parse::<u32>().ok());
            let port = number();
            let state = match number() {
                Some(4) => Some(VhciPortState::Free),
                Some(5) => Some(VhciPortState::Attaching),
                Some(6) => Some(VhciPortState::InUse),
                Some(7) => Some(VhciPortState::Failed),
                _ => None,
            };
            match (hub, port, state) {
                (Some(hub), Some(number), Some(state)) => Ok(VhciPort { hub, number, state }),
                _ => Err(FabricError::InvalidState(format!(
                    "vhci-hcd status line '{line}'"
                ))),
            }
        })
        .collect()
}

#[cfg(unix)]
pub use controller::{VhciAttachment, VhciController, VHCI_SYSFS_PATH};

#[cfg(unix)]
mod controller {
    use std::fs;
    use std::io;
    use std::net::TcpStream;
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use fabric_traits::{FabricError, FabricResult};
    use rustix::io::Errno;
    use rustix::net::sockopt;

    use super::{import, parse_vhci_status, ImportedDevice, VhciPort, VhciPortState};

    /// First controller of `vhci-hcd`, which has the attributes for all of them.
    pub const VHCI_SYSFS_PATH: &str = "/sys/devices/platform/vhci_hcd.0";

    /// Silence on a connection after which the kernel asks whether the host is still there.
    const KEEPALIVE_IDLE: Duration = Duration::from_secs(30);
    const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
    /// Unanswered questions after which the kernel detaches the device.
    const KEEPALIVE_PROBES: u32 = 3;

    /// Attributes of the kernel's virtual USB host controller.
    #[derive(Debug, Clone)]
    pub struct VhciController {
        sysfs: PathBuf,
    }

    /// Device that the virtual controller presents. It stays until [`Self::detach`], even when this value is dropped, because the kernel owns the connection.
    #[derive(Debug)]
    pub struct VhciAttachment {
        controller: VhciController,
        port: u32,
        device: ImportedDevice,
    }

    impl VhciController {
        /// Use the controller of this kernel.
        ///
        /// # Errors
        ///
        /// [`FabricError::Unsupported`] when `vhci-hcd` is not loaded.
        pub fn open() -> FabricResult<Self> {
            Self::open_at(Path::new(VHCI_SYSFS_PATH))
        }

        /// As [`Self::open`], for the attributes in `sysfs`.
        ///
        /// # Errors
        ///
        /// As [`Self::open`].
        pub fn open_at(sysfs: &Path) -> FabricResult<Self> {
            if !sysfs.join("attach").exists() {
                return Err(FabricError::Unsupported(format!(
                    "no vhci-hcd at '{}'",
                    sysfs.display()
                )));
            }
            Ok(Self {
                sysfs: sysfs.into(),
            })
        }

        /// Every port of every controller. Controller 0 reports in `status` and controller `n` in `status.n`.
        ///
        /// # Errors
        ///
        /// [`FabricError::Transport`] when an attribute cannot be read, and [`FabricError::InvalidState`] when it cannot be parsed.
        pub fn ports(&self) -> FabricResult<Vec<VhciPort>> {
            let mut ports = Vec::new();
            for index in 0_u32.. {
                let name = match index {
                    0 => "status".into(),
                    _ => format!("status.{index}"),
                };
                match fs::read_to_string(self.sysfs.join(&name)) {
                    Ok(status) => ports.extend(parse_vhci_status(&status)?),
                    Err(err) if index > 0 && err.kind() == io::ErrorKind::NotFound => break,
                    Err(err) => return Err(attribute_error("read", &name, &err)),
                }
            }
            Ok(ports)
        }

        /// Import `bus_id` from the `USB/IP` host at the other end of `stream`, and present it on a free port.
        ///
        /// # Errors
        ///
        /// The errors of [`import`], [`FabricError::InvalidState`] when no port for the device's speed is free, and [`FabricError::Transport`] when the kernel refuses the connection.
        pub fn attach(&self, mut stream: TcpStream, bus_id: &str) -> FabricResult<VhciAttachment> {
            configure(&stream)
                .map_err(|err| FabricError::Transport(format!("USB/IP connection: {err}")))?;
            let device = import(&mut stream, bus_id)?;
            let hub = device.speed.hub();
            for port in self.ports()? {
                if port.hub != hub || port.state != VhciPortState::Free {
                    continue;
                }
                let request = format!(
                    "{} {} {} {}",
                    port.number,
                    stream.as_raw_fd(),
                    device.device_id(),
                    device.speed as u32
                );
                match self.write("attach", &request) {
                    // The kernel holds its own reference to the connection, so `stream` may close.
                    Ok(()) => {
                        return Ok(VhciAttachment {
                            controller: self.clone(),
                            port: port.number,
                            device,
                        })
                    }
                    // Another process took the port after it was listed.
                    Err(err) if err.raw_os_error() == Some(Errno::BUSY.raw_os_error()) => {}
                    Err(err) => return Err(attribute_error("write", "attach", &err)),
                }
            }
            Err(FabricError::InvalidState(format!(
                "no free vhci-hcd port for a {:?} device",
                device.speed
            )))
        }

        /// Attributes take one value in one `write` call.
        fn write(&self, name: &str, value: &str) -> io::Result<()> {
            let file = fs::File::options()
                .write(true)
                .open(self.sysfs.join(name))?;
            rustix::io::write(&file, value.as_bytes())?;
            Ok(())
        }
    }

    impl VhciAttachment {
        #[must_use]
        pub const fn port(&self) -> u32 {
            self.port
        }

        #[must_use]
        pub const fn device(&self) -> &ImportedDevice {
            &self.device
        }

        /// Unplug the device and close its connection.
        ///
        /// # Errors
        ///
        /// [`FabricError::Transport`] when the kernel refuses, which it does when the port has no device any more.
        pub fn detach(self) -> FabricResult<()> {
            self.controller
                .write("detach", &self.port.to_string())
                .map_err(|err| attribute_error("write", "detach", &err))
        }
    }

    /// The kernel keeps these options after it has taken the connection. A host that vanished would otherwise hold its port for ever.
    fn configure(stream: &TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        sockopt::set_socket_keepalive(stream, true)?;
        sockopt::set_tcp_keepidle(stream, KEEPALIVE_IDLE)?;
        sockopt::set_tcp_keepintvl(stream, KEEPALIVE_INTERVAL)?;
        sockopt::set_tcp_keepcnt(stream, KEEPALIVE_PROBES)?;
        Ok(())
    }

    fn attribute_error(action: &str, name: &str, err: &io::Error) -> FabricError {
        FabricError::Transport(format!(
            "cannot {action} vhci-hcd attribute '{name}': {err}"
        ))
    }
}
