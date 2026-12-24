//! Placeholder device nodes in front of a device that arrives later.

use devlease::placeholder::{character_major, PLACEHOLDER_DRIVER};

#[test]
fn the_major_comes_from_the_character_devices_only() {
    let devices = "Character devices:\n  1 mem\n 10 misc\n240 devtmpfs_placeholder\n\nBlock devices:\n  7 loop\n240 other\n";
    assert_eq!(character_major(devices, PLACEHOLDER_DRIVER), Some(240));
    assert_eq!(character_major(devices, "mem"), Some(1));
    assert_eq!(character_major(devices, "loop"), None);
    assert_eq!(character_major(devices, "devtmpfs"), None);
}

/// These tests need root and a kernel with the driver, so they run only when they are asked for.
#[cfg(target_os = "linux")]
mod live {
    use std::fs::{self, File, Permissions};
    use std::io::{self, Read};
    use std::num::NonZeroU8;
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use devlease::node_bound::{DevicePlaceholder, PlaceholderRelease};
    use devlease::placeholder::{PlaceholderDriver, PlaceholderNode};
    use rustix::fs::{makedev, mknodat, FileType, Mode, CWD};

    /// Bound on a wait that only a broken driver reaches.
    const STUCK: Duration = Duration::from_secs(20);
    /// `/dev/zero`, which stands for the real device.
    const ZERO: (u32, u32) = (1, 5);
    const NODEV: i32 = 19;

    /// The driver has one list of wanted nodes, so the tests take turns.
    static DRIVER: Mutex<()> = Mutex::new(());

    struct Guest {
        driver: PlaceholderDriver,
        node: PlaceholderNode,
        minor: NonZeroU8,
        path: PathBuf,
        _turn: MutexGuard<'static, ()>,
    }

    impl Guest {
        fn new(name: &str, minor: u8) -> Self {
            let turn = DRIVER.lock().unwrap_or_else(PoisonError::into_inner);
            let driver = PlaceholderDriver::open().unwrap();
            let path = PathBuf::from(format!("/dev/devlease-{name}"));
            let minor = NonZeroU8::new(minor).unwrap();
            let node = driver.place(&path, minor).unwrap();
            Self {
                driver,
                node,
                minor,
                path,
                _turn: turn,
            }
        }

        /// Wait until an `open` is reported.
        fn wait_for_open(&self) {
            assert_eq!(self.driver.wanted(STUCK).unwrap(), Some(self.minor));
        }

        /// The device arrives as `devtmpfs` presents it: a new node under the same name.
        fn hotplug(&self) {
            block_on(self.node.unlink());
            let (major, minor) = ZERO;
            mknodat(
                CWD,
                &self.path,
                FileType::CharacterDevice,
                Mode::RUSR | Mode::WUSR,
                makedev(major, minor),
            )
            .unwrap();
            fs::set_permissions(&self.path, Permissions::from_mode(0o666)).unwrap();
        }

        fn release(&self, outcome: PlaceholderRelease) {
            block_on(self.node.release(outcome));
        }
    }

    impl Drop for Guest {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn block_on(step: impl std::future::Future<Output = fabric_traits::FabricResult<()>>) {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(step)
            .unwrap();
    }

    fn assert_is_zero_device(mut file: File) {
        let (major, minor) = ZERO;
        let metadata = file.metadata().unwrap();
        assert!(metadata.file_type().is_char_device());
        assert_eq!(metadata.rdev(), makedev(major, minor));
        let mut buffer = [7; 8];
        file.read_exact(&mut buffer).unwrap();
        assert_eq!(buffer, [0; 8]);
    }

    fn open_in_thread(path: &Path) -> JoinHandle<io::Result<File>> {
        let path = path.to_owned();
        thread::spawn(move || File::options().read(true).write(true).open(path))
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn a_blocked_open_gets_the_device_that_arrives() {
        let guest = Guest::new("arrives", 1);
        let openers = [open_in_thread(&guest.path), open_in_thread(&guest.path)];
        guest.wait_for_open();
        // The second `open` may come before or after the first was reported.
        thread::sleep(Duration::from_millis(500));
        assert!(openers.iter().all(|opener| !opener.is_finished()));
        guest.hotplug();
        thread::sleep(Duration::from_millis(500));
        assert!(openers.iter().all(|opener| !opener.is_finished()));
        guest.release(PlaceholderRelease::Retry);
        for opener in openers {
            assert_is_zero_device(opener.join().unwrap().unwrap());
        }
        assert_eq!(guest.driver.wanted(Duration::ZERO).unwrap(), None);
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn an_open_fails_when_the_device_does_not_arrive() {
        let guest = Guest::new("fails", 2);
        let opener = open_in_thread(&guest.path);
        guest.wait_for_open();
        guest.release(PlaceholderRelease::Failed);
        let refused = opener.join().unwrap().unwrap_err();
        assert_eq!(refused.raw_os_error(), Some(NODEV));

        // The answer ends the opens before it, and none after it.
        let opener = open_in_thread(&guest.path);
        guest.wait_for_open();
        guest.hotplug();
        guest.release(PlaceholderRelease::Retry);
        assert_is_zero_device(opener.join().unwrap().unwrap());
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn a_nonblocking_open_returns_and_still_asks_for_the_device() {
        let guest = Guest::new("nonblocking", 3);
        let nonblocking = i32::try_from(rustix::fs::OFlags::NONBLOCK.bits()).unwrap();
        let refused = File::options()
            .read(true)
            .custom_flags(nonblocking)
            .open(&guest.path)
            .unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::WouldBlock);
        guest.wait_for_open();
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn a_process_that_waits_can_be_killed() {
        let guest = Guest::new("killed", 4);
        let mut child = Command::new("cat")
            .arg(&guest.path)
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        guest.wait_for_open();
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn unlink_leaves_the_real_device_alone() {
        let guest = Guest::new("unlink", 5);
        guest.hotplug();
        block_on(guest.node.unlink());
        assert_is_zero_device(File::options().read(true).open(&guest.path).unwrap());
    }

    #[test]
    #[ignore = "needs root and the placeholder driver"]
    fn an_io_uring_open_gets_the_device_that_arrives() {
        let guest = Guest::new("uring", 6);
        let path = guest.path.clone();
        let opener = thread::spawn(move || open_with_io_uring(&path));
        guest.wait_for_open();
        thread::sleep(Duration::from_millis(500));
        assert!(!opener.is_finished());
        guest.hotplug();
        guest.release(PlaceholderRelease::Retry);
        assert_is_zero_device(opener.join().unwrap().unwrap());
    }

    #[allow(unsafe_code)]
    fn open_with_io_uring(path: &Path) -> io::Result<File> {
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let mut ring = io_uring::IoUring::new(1)?;
        let at_cwd = io_uring::types::Fd(-100);
        let open = io_uring::opcode::OpenAt::new(at_cwd, path.as_ptr()).build();
        // SAFETY: `path` outlives the request, because the call below returns only after its completion.
        unsafe { ring.submission().push(&open) }.unwrap();
        ring.submit_and_wait(1)?;
        let result = ring.completion().next().unwrap().result();
        if result < 0 {
            return Err(io::Error::from_raw_os_error(-result));
        }
        // SAFETY: the completed request made this descriptor, and nothing else has it.
        Ok(unsafe { File::from_raw_fd(result) })
    }
}
