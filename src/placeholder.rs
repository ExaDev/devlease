//! Guest side of the placeholder device nodes that `kernel/devtmpfs-placeholder.patch` adds to the guest kernel.
//!
//! The `open` of a placeholder waits while the microVM moves to the device's host. [`PlaceholderDriver`] says which node a process wants. [`PlaceholderNode`] is the [`DevicePlaceholder`](crate::node_bound::DevicePlaceholder) that the migration unlinks and releases, after which the kernel looks the path up again and the process gets the real device.

/// Name of the driver in `/proc/devices`.
pub const PLACEHOLDER_DRIVER: &str = "devtmpfs_placeholder";

/// Major number of the character device driver `name` in the text of `/proc/devices`.
#[must_use]
pub fn character_major(proc_devices: &str, name: &str) -> Option<u32> {
    proc_devices
        .lines()
        .skip_while(|line| *line != "Character devices:")
        .skip(1)
        .take_while(|line| !line.is_empty())
        .find_map(|line| {
            let (major, driver) = line.trim_start().split_once(' ')?;
            (driver == name).then(|| major.parse().ok())?
        })
}

#[cfg(target_os = "linux")]
pub use driver::{PlaceholderDriver, PlaceholderNode};

#[cfg(target_os = "linux")]
mod driver {
    use std::fs::{self, File, Permissions};
    use std::io;
    use std::num::NonZeroU8;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use fabric_traits::{FabricError, FabricResult};
    use rustix::event::{poll, PollFd, PollFlags, Timespec};
    use rustix::fs::{makedev, mknodat, FileType, Mode, OFlags, CWD};
    use rustix::io::Errno;

    use super::{character_major, PLACEHOLDER_DRIVER};
    use crate::node_bound::{DevicePlaceholder, PlaceholderRelease};

    /// Control channel of the driver. The driver keeps one list of wanted nodes, so a guest has one supervisor.
    #[derive(Debug)]
    pub struct PlaceholderDriver {
        control: Arc<File>,
        major: u32,
    }

    /// One placeholder node.
    #[derive(Debug)]
    pub struct PlaceholderNode {
        control: Arc<File>,
        path: PathBuf,
        device: u64,
        minor: NonZeroU8,
    }

    impl PlaceholderDriver {
        /// Open the control channel. The caller needs `CAP_SYS_ADMIN` and `CAP_MKNOD`.
        ///
        /// # Errors
        ///
        /// [`FabricError::Unsupported`] when the kernel does not have the driver, and [`FabricError::Transport`] when its channel cannot be opened.
        pub fn open() -> FabricResult<Self> {
            let devices = fs::read_to_string("/proc/devices")
                .map_err(|err| FabricError::Transport(format!("read /proc/devices: {err}")))?;
            let major = character_major(&devices, PLACEHOLDER_DRIVER).ok_or_else(|| {
                FabricError::Unsupported(format!("the kernel has no {PLACEHOLDER_DRIVER} driver"))
            })?;
            let path = PathBuf::from(format!("/dev/.{PLACEHOLDER_DRIVER}.{}", std::process::id()));
            make_node(&path, makedev(major, 0), 0o600)?;
            let control = rustix::fs::open(
                &path,
                OFlags::RDWR | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            );
            // The open channel does not need its name.
            fs::remove_file(&path).map_err(|err| node_error("remove", &path, &err))?;
            let control =
                control.map_err(|err| node_error("open", &path, &io::Error::from(err)))?;
            Ok(Self {
                control: Arc::new(control.into()),
                major,
            })
        }

        /// Put a placeholder at `path`. Each node needs its own `minor`.
        ///
        /// # Errors
        ///
        /// [`FabricError::Transport`] when the node cannot be made, which includes a node that is there already.
        pub fn place(&self, path: &Path, minor: NonZeroU8) -> FabricResult<PlaceholderNode> {
            let device = makedev(self.major, u32::from(minor.get()));
            make_node(path, device, 0o666)?;
            Ok(PlaceholderNode {
                control: Arc::clone(&self.control),
                path: path.into(),
                device,
                minor,
            })
        }

        /// Wait until a process opens a placeholder, and return the minor of that node, or `None` after `timeout` or a signal. A node that is opened again before its release may be returned again.
        ///
        /// # Errors
        ///
        /// [`FabricError::Transport`] when the control channel fails.
        pub fn wanted(&self, timeout: Duration) -> FabricResult<Option<NonZeroU8>> {
            let failed =
                |err: Errno| FabricError::Transport(format!("{PLACEHOLDER_DRIVER}: {err}"));
            let timeout = Timespec::try_from(timeout).map_err(|_| failed(Errno::INVAL))?;
            let mut ready = [PollFd::new(&*self.control, PollFlags::IN)];
            match poll(&mut ready, Some(&timeout)) {
                // A signal ends the wait early, and the caller waits again as after a timeout.
                Ok(0) | Err(Errno::INTR) => return Ok(None),
                Ok(_) => {}
                Err(err) => return Err(failed(err)),
            }
            let mut minor = [0; 4];
            match rustix::io::read(&*self.control, &mut minor) {
                // A release took the entry between the two calls.
                Err(Errno::AGAIN) => Ok(None),
                Err(err) => Err(failed(err)),
                Ok(_) => Ok(u8::try_from(u32::from_ne_bytes(minor))
                    .ok()
                    .and_then(NonZeroU8::new)),
            }
        }
    }

    #[async_trait]
    impl DevicePlaceholder for PlaceholderNode {
        async fn unlink(&self) -> FabricResult<()> {
            match fs::symlink_metadata(&self.path) {
                Ok(node) if node.rdev() == self.device => fs::remove_file(&self.path)
                    .map_err(|err| node_error("remove", &self.path, &err)),
                // The real device has the path already.
                Ok(_) => Ok(()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(err) => Err(node_error("read", &self.path, &err)),
            }
        }

        async fn release(&self, outcome: PlaceholderRelease) -> FabricResult<()> {
            let result = match outcome {
                PlaceholderRelease::Retry => 0,
                PlaceholderRelease::Failed => -Errno::NODEV.raw_os_error(),
            };
            let minor = u32::from(self.minor.get());
            let answer = [minor.to_ne_bytes(), result.to_ne_bytes()].concat();
            rustix::io::write(&*self.control, &answer)
                .map(drop)
                .map_err(|err| node_error("release", &self.path, &err.into()))
        }
    }

    /// Make a character device node with exactly `mode`, whatever the umask of the process is.
    fn make_node(path: &Path, device: u64, mode: u32) -> FabricResult<()> {
        mknodat(
            CWD,
            path,
            FileType::CharacterDevice,
            Mode::RUSR | Mode::WUSR,
            device,
        )
        .map_err(io::Error::from)
        .and_then(|()| fs::set_permissions(path, Permissions::from_mode(mode)))
        .map_err(|err| node_error("make", path, &err))
    }

    fn node_error(action: &str, path: &Path, err: &io::Error) -> FabricError {
        FabricError::Transport(format!(
            "cannot {action} device node '{}': {err}",
            path.display()
        ))
    }
}
