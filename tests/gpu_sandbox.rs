//! The shared-GPU sandbox, run for real: what a workload inside it can and cannot do.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeMap;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Output;

use devlease::gpu_sandbox::{strip_guest_shim_dirs, ProbedSandbox, SandboxRequest};
use fabric_schema::gpu::{GpuDispatchPath, GpuSandbox};
use fabric_traits::FabricError;

struct Host {
    _root: tempfile::TempDir,
    workspace: PathBuf,
    secret: PathBuf,
    sandbox: ProbedSandbox,
}

impl Host {
    /// A workspace beside a file that belongs to the host. A host without a working sandbox fails the test.
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().canonicalize().unwrap().join("workspace");
        fs::create_dir(&workspace).unwrap();
        let secret = workspace.with_file_name("secret");
        fs::write(&secret, "host-only").unwrap();
        let sandbox = ProbedSandbox::probe(&workspace).unwrap();
        Self {
            _root: root,
            workspace,
            secret,
            sandbox,
        }
    }

    fn request(&self, script: &str, args: &[&str]) -> SandboxRequest {
        let mut argv = vec!["/bin/sh".into(), "-c".into(), script.into(), "sh".into()];
        argv.extend(args.iter().map(|arg| (*arg).to_owned()));
        SandboxRequest {
            argv,
            env: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
            workspace: self.workspace.clone(),
            working_dir: PathBuf::new(),
            share_network: false,
        }
    }

    fn run(&self, request: &SandboxRequest) -> Output {
        self.sandbox
            .command(
                GpuDispatchPath::TrustedPoolSandbox {
                    sandbox: self.sandbox.kind(),
                },
                request,
            )
            .unwrap()
            .output()
            .unwrap()
    }

    fn sh(&self, script: &str, args: &[&str]) -> Output {
        self.run(&self.request(script, args))
    }
}

fn stdout(output: &Output) -> &str {
    assert!(output.status.success(), "{output:?}");
    std::str::from_utf8(&output.stdout).unwrap().trim_end()
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn the_probe_names_the_sandbox_of_this_operating_system() {
    let expected = if cfg!(target_os = "linux") {
        GpuSandbox::LinuxBubblewrap
    } else {
        GpuSandbox::MacosSeatbelt
    };
    assert_eq!(Host::new().sandbox.kind(), expected);
}

#[test]
fn a_workspace_that_cannot_be_opened_fails_the_probe() {
    let root = tempfile::tempdir().unwrap();
    assert!(ProbedSandbox::probe(&root.path().join("absent")).is_err());
}

#[test]
fn the_workspace_is_the_working_directory_and_is_written_through_to_the_host() {
    let host = Host::new();
    fs::create_dir(host.workspace.join("sub")).unwrap();
    fs::write(host.workspace.join("sub/in"), "data").unwrap();
    let request = SandboxRequest {
        working_dir: "sub".into(),
        ..host.request("cat in && cat in in > out", &[])
    };
    assert_eq!(stdout(&host.run(&request)), "data");
    assert_eq!(
        fs::read_to_string(host.workspace.join("sub/out")).unwrap(),
        "datadata"
    );
}

#[test]
fn files_outside_the_workspace_are_out_of_reach() {
    let host = Host::new();
    let secret = text(&host.secret);
    assert_eq!(
        fs::read_to_string(secret).unwrap(),
        "host-only",
        "the test process itself can read the file"
    );
    assert!(!host.sh("cat \"$1\"", &[secret]).status.success());
    let sibling = host.secret.with_file_name("written");
    host.sh("echo x > \"$1\"", &[text(&sibling)]);
    assert!(!sibling.exists());
    host.sh("echo x >> \"$1\"", &[secret]);
    assert_eq!(fs::read_to_string(secret).unwrap(), "host-only");
    assert!(!host
        .sh("echo x > /usr/share/devlease-sandbox-test", &[])
        .status
        .success());
}

#[test]
fn a_symbolic_link_does_not_lead_out_of_the_workspace() {
    let host = Host::new();
    std::os::unix::fs::symlink(&host.secret, host.workspace.join("link")).unwrap();
    assert_eq!(
        fs::read_to_string(host.workspace.join("link")).unwrap(),
        "host-only"
    );
    assert!(!host.sh("cat link", &[]).status.success());
}

#[test]
fn host_processes_cannot_be_signalled() {
    let host = Host::new();
    let mut bystander = std::process::Command::new("/bin/sleep")
        .arg("600")
        .spawn()
        .unwrap();
    let pid = bystander.id().to_string();
    let signalled = host.sh("kill -9 \"$1\"", &[&pid]);
    let still_running = bystander.try_wait().unwrap().is_none();
    bystander.kill().unwrap();
    bystander.wait().unwrap();
    assert!(!signalled.status.success());
    assert!(still_running);
}

#[test]
fn the_network_is_absent_unless_it_is_shared() {
    let host = Host::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let connect = "exec 3<>/dev/tcp/127.0.0.1/$1";
    let mut request = host.request("", &[]);
    request.argv = ["/bin/bash", "-c", connect, "bash", &port]
        .map(str::to_owned)
        .to_vec();
    assert!(!host.run(&request).status.success());
    request.share_network = true;
    let shared = host.run(&request);
    assert!(shared.status.success(), "{shared:?}");
}

#[test]
fn the_environment_holds_only_the_request_without_shims() {
    let host = Host::new();
    let mut request = host.request("env", &[]);
    request.argv = vec!["/usr/bin/env".into()];
    for (name, value) in [
        ("KEPT", "a value"),
        ("LD_PRELOAD", "/run/fabric/lib/libfabric_remexec.so"),
        ("LD_AUDIT", "/run/fabric/lib/audit.so"),
        ("DYLD_INSERT_LIBRARIES", "/run/fabric/lib/x.dylib"),
        ("FABRIC_GPU_NATIVE", "1"),
        ("LD_LIBRARY_PATH", "/run/fabric/lib:/opt/cuda/lib64"),
    ] {
        request.env.insert(name.into(), value.into());
    }
    let output = host.run(&request);
    let seen: BTreeMap<&str, &str> = stdout(&output)
        .lines()
        .filter_map(|line| line.split_once('='))
        // Variables that the launchers set themselves.
        .filter(|(name, _)| !matches!(*name, "PWD" | "__CF_USER_TEXT_ENCODING"))
        .collect();
    assert_eq!(
        seen,
        BTreeMap::from([
            ("KEPT", "a value"),
            ("LD_LIBRARY_PATH", "/opt/cuda/lib64"),
            ("PATH", "/usr/bin:/bin"),
        ])
    );
}

// macOS needs no such test: it ignores loader variables when it starts a system program such as its own launcher.
#[cfg(target_os = "linux")]
#[test]
fn a_loader_variable_does_not_reach_the_launcher() {
    let host = Host::new();
    let mut request = host.request("true", &[]);
    request
        .env
        .insert("LD_LIBRARY_PATH".into(), "/workspace/lib".into());
    let command = host
        .sandbox
        .command(
            GpuDispatchPath::TrustedPoolSandbox {
                sandbox: host.sandbox.kind(),
            },
            &request,
        )
        .unwrap();
    if cfg!(target_os = "linux") {
        assert!(command
            .get_envs()
            .all(|(name, _)| name != "LD_LIBRARY_PATH"));
    }
    // macOS removes loader variables from the environment of its own launcher, and does not read this one.
}

#[cfg(target_os = "linux")]
#[test]
fn only_nvidia_nodes_of_the_host_are_visible() {
    let host = Host::new();
    let output = host.sh("ls /dev", &[]);
    let standard = [
        "console", "core", "fd", "full", "null", "ptmx", "pts", "random", "shm", "stderr", "stdin",
        "stdout", "tty", "urandom", "zero",
    ];
    for node in stdout(&output).lines() {
        assert!(
            standard.contains(&node) || node.starts_with("nv"),
            "unexpected node {node}"
        );
    }
}

#[test]
fn a_request_is_refused_when_the_policy_chose_another_path() {
    let host = Host::new();
    let other = match host.sandbox.kind() {
        GpuSandbox::LinuxBubblewrap => GpuSandbox::MacosSeatbelt,
        GpuSandbox::MacosSeatbelt => GpuSandbox::LinuxBubblewrap,
    };
    for path in [
        GpuDispatchPath::CudaApiRemoting,
        GpuDispatchPath::MetalComputeRpc,
        GpuDispatchPath::NodeBoundVfioMigration,
        GpuDispatchPath::TrustedPoolSandbox { sandbox: other },
    ] {
        assert!(matches!(
            host.sandbox.command(path, &host.request("true", &[])),
            Err(FabricError::Denied(_))
        ));
    }
}

#[test]
fn a_malformed_request_is_refused() {
    let host = Host::new();
    let path = GpuDispatchPath::TrustedPoolSandbox {
        sandbox: host.sandbox.kind(),
    };
    for working_dir in ["..", "sub/../..", "/etc"] {
        let request = SandboxRequest {
            working_dir: working_dir.into(),
            ..host.request("true", &[])
        };
        assert!(matches!(
            host.sandbox.command(path, &request),
            Err(FabricError::InvalidState(_))
        ));
    }
    let empty = SandboxRequest {
        argv: Vec::new(),
        ..host.request("true", &[])
    };
    assert!(matches!(
        host.sandbox.command(path, &empty),
        Err(FabricError::InvalidState(_))
    ));
}

#[test]
fn only_the_shim_directory_leaves_a_library_path() {
    assert_eq!(
        strip_guest_shim_dirs(
            "/run/fabric/lib:/usr/lib::/run/fabric/lib/extra:/run/fabric/library"
        ),
        "/usr/lib:/run/fabric/library"
    );
}
