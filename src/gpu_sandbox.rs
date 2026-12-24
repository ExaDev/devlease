//! Process sandbox for a workload that shares the host's GPU with other processes.
//!
//! The only way to a [`Command`] is [`ProbedSandbox::command`], and the only way to a [`ProbedSandbox`] is a successful [`ProbedSandbox::probe`]. A host whose sandbox does not work therefore has no way to start the workload.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use fabric_schema::gpu::{GpuDispatchPath, GpuSandbox};
use fabric_traits::{FabricError, FabricResult};

const BWRAP: &str = "/usr/bin/bwrap";
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";
const SEATBELT_PROFILE: &str = include_str!("gpu_sandbox.seatbelt.sb");

/// Directory at which a Linux sandbox shows the workspace.
pub const LINUX_WORKSPACE_DIR: &str = "/workspace";

/// Directory of the guest's CUDA forwarding libraries, which must not hide the host's real ones.
const GUEST_SHIM_DIR: &str = "/run/fabric/lib";

/// Host paths that a Linux workload can read, besides the workspace. The ones a host lacks are left out.
const LINUX_READABLE_PATHS: &[&str] = &[
    "/usr",
    "/opt",
    "/etc/alternatives",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/nvidia",
    "/etc/OpenCL",
    "/etc/ssl/certs",
    "/etc/vulkan",
    "/run/nvidia-persistenced",
    "/sys/bus",
    "/sys/class",
    "/sys/dev",
    "/sys/devices",
    "/sys/module",
];

/// Top-level directories that are links into `/usr` on most distributions and real directories on the others.
const LINUX_USR_LINKS: &[&str] = &["/bin", "/sbin", "/lib", "/lib32", "/lib64"];

/// Files that name resolution needs once the network is shared.
const LINUX_RESOLVER_PATHS: &[&str] = &["/etc/hosts", "/etc/nsswitch.conf", "/etc/resolv.conf"];

/// Name prefixes of the device nodes that NVIDIA's desktop, server and Tegra drivers create.
const NVIDIA_NODE_PREFIXES: &[&str] = &["nvidia", "nvhost", "nvmap"];

/// Process that a sandbox runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxRequest {
    /// Program and its arguments.
    pub argv: Vec<String>,
    /// The whole environment of the process; nothing is taken from the host's environment. Library preloads, the guest's CUDA forwarding libraries and the opt-in variable are removed.
    pub env: BTreeMap<String, String>,
    /// The one host directory that the process can write.
    pub workspace: PathBuf,
    /// Working directory, relative to `workspace`.
    pub working_dir: PathBuf,
    /// Give the process the host's network. Without it the process has no network at all.
    pub share_network: bool,
}

/// Proof that this host's sandbox starts processes.
#[derive(Debug)]
pub struct ProbedSandbox {
    kind: GpuSandbox,
}

impl ProbedSandbox {
    /// Start `true` in the sandbox of this operating system, with `workspace_root` as its workspace and the same restrictions as a workload.
    ///
    /// # Errors
    ///
    /// [`FabricError::Unsupported`] when this operating system has no sandbox, or when its sandbox does not start. The message carries what the sandbox printed.
    pub fn probe(workspace_root: &Path) -> FabricResult<Self> {
        let kind = if cfg!(target_os = "linux") {
            GpuSandbox::LinuxBubblewrap
        } else if cfg!(target_os = "macos") {
            GpuSandbox::MacosSeatbelt
        } else {
            return Err(FabricError::Unsupported(
                "this operating system has no sandbox for shared GPUs".into(),
            ));
        };
        let request = SandboxRequest {
            argv: vec!["/usr/bin/true".into()],
            env: BTreeMap::new(),
            workspace: workspace_root.to_path_buf(),
            working_dir: PathBuf::new(),
            share_network: false,
        };
        let output = launcher(kind, &request)?
            .stdin(Stdio::null())
            .output()
            .map_err(|err| FabricError::Unsupported(format!("{kind:?} is not installed: {err}")))?;
        if !output.status.success() {
            return Err(FabricError::Unsupported(format!(
                "{kind:?} does not start ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(Self { kind })
    }

    /// Kind to report in [`crate::gpu_policy::GpuBinding::HostDriver`].
    #[must_use]
    pub const fn kind(&self) -> GpuSandbox {
        self.kind
    }

    /// Build the command that runs `request` in the sandbox under a `path` that the GPU policy decided. The caller chooses the standard streams.
    ///
    /// # Errors
    ///
    /// [`FabricError::Denied`] when `path` does not name this sandbox, [`FabricError::InvalidState`] when `request` has no program or a working directory outside the workspace, and [`FabricError::Transport`] when the workspace or the device directory cannot be read.
    pub fn command(
        &self,
        path: GpuDispatchPath,
        request: &SandboxRequest,
    ) -> FabricResult<Command> {
        if path != (GpuDispatchPath::TrustedPoolSandbox { sandbox: self.kind }) {
            return Err(FabricError::Denied(format!(
                "the GPU policy decided {path:?}, not {:?}",
                self.kind
            )));
        }
        launcher(self.kind, request)
    }
}

fn launcher(kind: GpuSandbox, request: &SandboxRequest) -> FabricResult<Command> {
    if request.argv.is_empty() {
        return Err(FabricError::InvalidState(
            "a sandboxed GPU workload needs a program".into(),
        ));
    }
    if !request
        .working_dir
        .components()
        .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(FabricError::InvalidState(format!(
            "working directory '{}' is not inside the workspace",
            request.working_dir.display()
        )));
    }
    let workspace = fs::canonicalize(&request.workspace)
        .map_err(|err| io_error("open the workspace", &request.workspace, &err))?;
    match kind {
        GpuSandbox::LinuxBubblewrap => bubblewrap(request, &workspace),
        GpuSandbox::MacosSeatbelt => Ok(seatbelt(request, &workspace)),
    }
}

fn bubblewrap(request: &SandboxRequest, workspace: &Path) -> FabricResult<Command> {
    let mut command = Command::new(BWRAP);
    command.args([
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
    ]);
    if !request.share_network {
        command.arg("--unshare-net");
    }
    let resolver: &[&str] = if request.share_network {
        LINUX_RESOLVER_PATHS
    } else {
        &[]
    };
    for path in LINUX_READABLE_PATHS.iter().chain(resolver) {
        command.args(["--ro-bind-try", path, path]);
    }
    for path in LINUX_USR_LINKS {
        match fs::read_link(path) {
            Ok(target) => command.arg("--symlink").arg(target).arg(path),
            Err(_) => command.args(["--ro-bind-try", path, path]),
        };
    }
    command.args(["--proc", "/proc", "--dev", "/dev"]);
    for node in nvidia_nodes(Path::new("/dev"))? {
        command.arg("--dev-bind").arg(&node).arg(&node);
    }
    command.args(["--tmpfs", "/tmp", "--bind"]);
    command.arg(workspace).arg(LINUX_WORKSPACE_DIR);
    command
        .arg("--chdir")
        .arg(Path::new(LINUX_WORKSPACE_DIR).join(&request.working_dir));

    command.env_clear();
    for (name, value) in workload_env(&request.env) {
        // The launcher runs outside the sandbox with this environment, so a variable that changes how it loads code is set inside instead. Every other variable stays out of the argument list, which all users of the host can read.
        if changes_code_loading(&name) {
            command.arg("--setenv").arg(name).arg(value);
        } else {
            command.env(name, value);
        }
    }
    command.arg("--").args(&request.argv);
    Ok(command)
}

fn seatbelt(request: &SandboxRequest, workspace: &Path) -> Command {
    let mut parameter = std::ffi::OsString::from("WORKSPACE=");
    parameter.push(workspace);
    let mut command = Command::new(SANDBOX_EXEC);
    command
        .arg("-D")
        .arg(parameter)
        .arg("-D")
        .arg(if request.share_network {
            "SHARE_NETWORK=yes"
        } else {
            "SHARE_NETWORK=no"
        })
        .args(["-p", SEATBELT_PROFILE])
        .args(&request.argv)
        .current_dir(workspace.join(&request.working_dir))
        .env_clear()
        .envs(workload_env(&request.env));
    command
}

fn nvidia_nodes(dev: &Path) -> FabricResult<Vec<PathBuf>> {
    let mut nodes = Vec::new();
    for entry in fs::read_dir(dev).map_err(|err| io_error("list", dev, &err))? {
        let entry = entry.map_err(|err| io_error("list", dev, &err))?;
        let name = entry.file_name();
        if NVIDIA_NODE_PREFIXES
            .iter()
            .any(|prefix| name.to_string_lossy().starts_with(prefix))
        {
            nodes.push(entry.path());
        }
    }
    nodes.sort();
    Ok(nodes)
}

fn workload_env(requested: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    requested
        .iter()
        .filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "LD_PRELOAD" | "LD_AUDIT" | "FABRIC_GPU_NATIVE"
            ) && !name.starts_with("DYLD_")
        })
        .filter_map(|(name, value)| {
            if name != "LD_LIBRARY_PATH" {
                return Some((name.clone(), value.clone()));
            }
            let value = strip_guest_shim_dirs(value);
            (!value.is_empty()).then(|| (name.clone(), value))
        })
        .collect()
}

/// Remove the guest's CUDA forwarding libraries from a library search path. Empty entries, which mean the working directory, are removed too.
#[must_use]
pub fn strip_guest_shim_dirs(library_path: &str) -> String {
    library_path
        .split(':')
        .filter(|entry| !entry.is_empty() && !Path::new(entry).starts_with(GUEST_SHIM_DIR))
        .collect::<Vec<_>>()
        .join(":")
}

/// Whether glibc loads code, locales or message catalogues from places that this variable names. These are the ones that it ignores in a set-user-ID program.
fn changes_code_loading(name: &str) -> bool {
    name.starts_with("LD_")
        || name.starts_with("MALLOC_")
        || matches!(
            name,
            "GCONV_PATH"
                | "GETCONF_DIR"
                | "GLIBC_TUNABLES"
                | "HOSTALIASES"
                | "LOCALDOMAIN"
                | "LOCPATH"
                | "NIS_PATH"
                | "NLSPATH"
                | "RESOLV_HOST_CONF"
                | "RES_OPTIONS"
                | "TMPDIR"
                | "TZDIR"
        )
}

fn io_error(action: &str, path: &Path, err: &io::Error) -> FabricError {
    FabricError::Transport(format!("cannot {action} '{}': {err}", path.display()))
}
