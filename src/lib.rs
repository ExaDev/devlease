#![forbid(unsafe_code)]
//! `devlease` — Linux /dev/* Capability & Remote Accelerator Engine for Fabric
//!
//! Serves synthetic /sys/class metadata and netlink udev add/remove events alongside rename-safe /dev/* stubs (seccomp_unotify ADDFD), virtio-gpu 2D/SW (and CVM SW/VKMS over DTLS/SRTP), RemoteDeviceTransport (USB/IP, serial/waypipe, marshaled RPCs for multi-device pooling with fail-closed node-bound fallback on pointer-ioctls), NodeBoundHandler VFIO hotplug, and 2-phase topology_changed/topology_ack hot-add and resource_yield/driver C-R.
//!
//! Instrumentation adheres strictly to the OpenTelemetry API boundary.

/// Crate scaffold version aligned with Track 0 contract freeze.
pub const CONTRACT_REVISION: &str = "track-0-scaffold";
