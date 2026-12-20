//! Live `/run/fabric/runtimes/*.sock` `AF_UNIX` plugin transport with length-prefixed
//! `minicbor` RPC framing (compatible with `fabric-node`'s plugin ABI), zero-copy
//! `cas-direct` `SCM_RIGHTS` FD passing via `rustix::net`, and Windows DirectML descriptor contract.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fabric_schema::lease::Digest32;
use fabric_schema::runtime::{
    AttestationProfile, LivenessAndIdleSource, MediaType, RuntimeCapabilities, RuntimeId,
    StatePresenterKind,
};
use fabric_traits::{FabricError, FabricResult};
use minicbor::{Decode, Encode};
use serde::{Deserialize, Serialize};

/// Default runtime plugin socket directory watched by `fabric-node`.
pub const DEFAULT_RUNTIME_SOCK_DIR: &str = "/run/fabric/runtimes";

/// Maximum framed `minicbor` payload size (matches `fabric-node::plugin_supervisor`).
pub const MAX_PLUGIN_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Maximum `cas-direct` payload size accepted in a single `SCM_RIGHTS` header datagram.
pub const MAX_CAS_HEADER_BYTES: usize = 64 * 1024;

/// Maximum file descriptors transferred in a single `cas-direct` `SCM_RIGHTS` message.
pub const MAX_CAS_DIRECT_FDS: usize = 8;

/// Canonical Windows DirectML runtime ID used in `ExaDev/fabric` (`gate_i4.rs`).
pub const WINDOWS_DIRECTML_RUNTIME_ID: &str = "ext.microsoft/directml-winrs";

/// Legacy alias referenced in milestone notes for Windows DirectML.
pub const WINDOWS_DIRECTML_LEGACY_ALIAS: &str = "ext.win/directml";

/// Canonical socket path `<dir>/<org>.<name>.sock` matching `fabric-node` discovery.
#[must_use]
pub fn runtime_socket_path(dir: &Path, runtime_id: &RuntimeId) -> PathBuf {
    let file_stem = runtime_id.as_str().replace('/', ".").replace(':', "_");
    dir.join(format!("{file_stem}.sock"))
}

/// Discover `*.sock` runtime plugin endpoints under `dir` in deterministic sorted order.
pub fn discover_runtime_sockets(dir: &Path) -> FabricResult<Vec<PathBuf>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let entries = fs::read_dir(dir)
        .map_err(|e| FabricError::Transport(format!("read_dir '{}': {e}", dir.display())))?;
    let mut socks = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|e| FabricError::Transport(format!("dir entry '{}': {e}", dir.display())))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("sock") {
            socks.push(path);
        }
    }
    socks.sort();
    Ok(socks)
}

/// Header sent alongside zero-copy `SCM_RIGHTS` FDs for `cas-direct` tensor/buffer handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
#[cbor(map)]
pub struct CasDirectFdHeader {
    #[n(1)]
    pub digest: Digest32,
    #[n(2)]
    pub byte_len: u64,
    #[n(3)]
    pub media_type: String,
    #[n(4)]
    pub read_only: bool,
    #[n(5)]
    pub fd_count: u32,
}

/// Minimal `minicbor` plugin RPC request subset interoperable with `fabric-node` tag numbers.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum PluginRpcRequest {
    #[n(0)]
    GetCapabilities,
}

/// Minimal `minicbor` plugin RPC response subset interoperable with `fabric-node` tag numbers.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub enum PluginRpcResponse {
    #[n(0)]
    Capabilities(#[n(0)] RuntimeCapabilities),
    #[n(3)]
    Ack,
    #[n(4)]
    Error(#[n(0)] String),
}

/// Encode a length-prefixed big-endian `minicbor` frame (identical to `fabric-node` framing).
pub fn encode_cbor_frame<T: Encode<()>>(msg: &T) -> FabricResult<Vec<u8>> {
    let body = minicbor::to_vec(msg)
        .map_err(|e| FabricError::InvalidState(format!("plugin CBOR encode: {e}")))?;
    if body.len() > MAX_PLUGIN_FRAME_BYTES {
        return Err(FabricError::InvalidState(format!(
            "plugin frame exceeds {MAX_PLUGIN_FRAME_BYTES} bytes"
        )));
    }
    let len = u32::try_from(body.len())
        .map_err(|_| FabricError::InvalidState("plugin frame size overflow".into()))?;
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode a length-prefixed big-endian `minicbor` frame.
pub fn decode_cbor_frame<T: for<'b> Decode<'b, ()>>(frame: &[u8]) -> FabricResult<T> {
    if frame.len() < 4 {
        return Err(FabricError::InvalidState(
            "plugin frame shorter than 4-byte length prefix".into(),
        ));
    }
    let len = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if len > MAX_PLUGIN_FRAME_BYTES {
        return Err(FabricError::InvalidState(format!(
            "plugin frame length {len} exceeds maximum {MAX_PLUGIN_FRAME_BYTES}"
        )));
    }
    if frame.len() != 4 + len {
        return Err(FabricError::InvalidState(format!(
            "plugin frame length mismatch: header={len} actual={}",
            frame.len() - 4
        )));
    }
    minicbor::decode(&frame[4..])
        .map_err(|e| FabricError::InvalidState(format!("plugin CBOR decode: {e}")))
}

/// Send a `cas-direct` header together with `fds` via `AF_UNIX` `SCM_RIGHTS` in one `sendmsg`.
#[cfg(unix)]
pub fn send_cas_direct_fds(
    sock: &std::os::unix::net::UnixStream,
    header: &CasDirectFdHeader,
    fds: &[std::os::fd::BorrowedFd<'_>],
) -> FabricResult<()> {
    use rustix::io::IoSlice;
    use rustix::net::{sendmsg, SendAncillaryBuffer, SendAncillaryMessage, SendFlags};
    use std::mem::MaybeUninit;

    if fds.is_empty() {
        return Err(FabricError::InvalidState(
            "cas-direct SCM_RIGHTS requires at least one FD".into(),
        ));
    }
    if fds.len() > MAX_CAS_DIRECT_FDS {
        return Err(FabricError::InvalidState(format!(
            "cas-direct SCM_RIGHTS FD count {} exceeds max {MAX_CAS_DIRECT_FDS}",
            fds.len()
        )));
    }
    if header.fd_count as usize != fds.len() {
        return Err(FabricError::InvalidState(format!(
            "cas-direct header fd_count={} does not match passed fds={}",
            header.fd_count,
            fds.len()
        )));
    }

    let frame = encode_cbor_frame(header)?;
    if frame.len() > MAX_CAS_HEADER_BYTES {
        return Err(FabricError::InvalidState(format!(
            "cas-direct header frame {} exceeds max {MAX_CAS_HEADER_BYTES}",
            frame.len()
        )));
    }

    let iov = [IoSlice::new(&frame)];
    let mut cmsg_space =
        [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_CAS_DIRECT_FDS))];
    let mut control = SendAncillaryBuffer::new(&mut cmsg_space);
    if !control.push(SendAncillaryMessage::ScmRights(fds)) {
        return Err(FabricError::Transport(
            "failed to encode SCM_RIGHTS ancillary buffer".into(),
        ));
    }

    let sent = sendmsg(sock, &iov, &mut control, SendFlags::empty())
        .map_err(|e| FabricError::Transport(format!("sendmsg SCM_RIGHTS: {e}")))?;
    if sent != frame.len() {
        return Err(FabricError::Transport(format!(
            "short sendmsg SCM_RIGHTS: sent={sent} expected={}",
            frame.len()
        )));
    }
    Ok(())
}

/// Receive a `cas-direct` header and its attached `SCM_RIGHTS` file descriptors in one `recvmsg`.
#[cfg(unix)]
pub fn recv_cas_direct_fds(
    sock: &std::os::unix::net::UnixStream,
    max_fds: usize,
) -> FabricResult<(CasDirectFdHeader, Vec<std::os::fd::OwnedFd>)> {
    use rustix::io::IoSliceMut;
    use rustix::net::{recvmsg, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags};
    use std::mem::MaybeUninit;

    if max_fds == 0 || max_fds > MAX_CAS_DIRECT_FDS {
        return Err(FabricError::InvalidState(format!(
            "max_fds={max_fds} must be within 1..={MAX_CAS_DIRECT_FDS}"
        )));
    }

    let mut buf = vec![0u8; MAX_CAS_HEADER_BYTES];
    let mut iov = [IoSliceMut::new(&mut buf)];
    let mut cmsg_space =
        [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_CAS_DIRECT_FDS))];
    let mut control = RecvAncillaryBuffer::new(&mut cmsg_space);

    #[cfg(target_os = "linux")]
    let flags = RecvFlags::CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = RecvFlags::empty();

    let msg = recvmsg(sock, &mut iov, &mut control, flags)
        .map_err(|e| FabricError::Transport(format!("recvmsg SCM_RIGHTS: {e}")))?;

    if msg.flags.contains(ReturnFlags::TRUNC) || msg.flags.contains(ReturnFlags::CTRUNC) {
        return Err(FabricError::Transport(
            "recvmsg SCM_RIGHTS truncated payload or control buffer".into(),
        ));
    }

    let mut received_fds = Vec::new();
    for item in control.drain() {
        if let RecvAncillaryMessage::ScmRights(fds) = item {
            received_fds.extend(fds);
        }
    }

    if received_fds.len() > max_fds {
        return Err(FabricError::Denied(format!(
            "received {} SCM_RIGHTS FDs exceeding max_fds={max_fds}",
            received_fds.len()
        )));
    }

    let header: CasDirectFdHeader = decode_cbor_frame(&buf[..msg.bytes])?;
    if header.fd_count as usize != received_fds.len() {
        return Err(FabricError::InvalidState(format!(
            "cas-direct fd_count mismatch: header={} received={}",
            header.fd_count,
            received_fds.len()
        )));
    }

    Ok((header, received_fds))
}

/// Cross-platform Windows DirectML accelerator descriptor contract (`ext.microsoft/directml-winrs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectMlDescriptor {
    pub runtime_id: RuntimeId,
    pub legacy_alias: String,
    pub endpoint: String,
    pub device_name: String,
    pub adapter_luid: u64,
    pub dedicated_vram_bytes: u64,
    pub shared_system_memory_bytes: u64,
    pub supports_cas_direct: bool,
    pub supports_remote_rpc: bool,
}

impl DirectMlDescriptor {
    /// Construct a DirectML descriptor for a `windows://` bridge endpoint.
    pub fn from_endpoint(
        endpoint: impl Into<String>,
        device_name: impl Into<String>,
        adapter_luid: u64,
        dedicated_vram_bytes: u64,
        shared_system_memory_bytes: u64,
    ) -> FabricResult<Self> {
        let endpoint = endpoint.into();
        if !endpoint.starts_with("windows://") {
            return Err(FabricError::Unsupported(format!(
                "DirectML endpoint must use windows:// scheme, got '{endpoint}'"
            )));
        }
        Ok(Self {
            runtime_id: RuntimeId::new(WINDOWS_DIRECTML_RUNTIME_ID)?,
            legacy_alias: WINDOWS_DIRECTML_LEGACY_ALIAS.to_string(),
            endpoint,
            device_name: device_name.into(),
            adapter_luid,
            dedicated_vram_bytes,
            shared_system_memory_bytes,
            supports_cas_direct: true,
            supports_remote_rpc: true,
        })
    }

    /// Export [`RuntimeCapabilities`] matching `ExaDev/fabric` (`fabric-adopt`).
    #[must_use]
    pub fn capabilities(&self) -> RuntimeCapabilities {
        let mut extra = BTreeMap::new();
        extra.insert("bridge_endpoint".into(), self.endpoint.as_bytes().to_vec());
        extra.insert("backend_sdk".into(), b"windows-rs-directml".to_vec());
        extra.insert("legacy_alias".into(), self.legacy_alias.as_bytes().to_vec());
        extra.insert(
            "adapter_luid".into(),
            self.adapter_luid.to_le_bytes().to_vec(),
        );
        extra.insert(
            "dedicated_vram_bytes".into(),
            self.dedicated_vram_bytes.to_le_bytes().to_vec(),
        );
        RuntimeCapabilities {
            runtime_id: self.runtime_id.clone(),
            supported_media_types: vec![MediaType(
                "application/vnd.microsoft.directml.tensor+cas".into(),
            )],
            state_presenters: vec![StatePresenterKind::CasDirect],
            liveness_and_idle_source: LivenessAndIdleSource::RuntimeReported,
            attestation_profile: AttestationProfile::SignedWorkerQuote,
            max_concurrent_claims: 16,
            extra,
        }
    }
}
