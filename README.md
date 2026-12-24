# `devlease` — Linux `/dev/*` Capability & Remote Accelerator Engine for Fabric

Public, independently published pure-Rust component repository for **[Fabric](https://github.com/ExaDev/fabric)** (Workstream **W5**, Section 6; tracked in [`ExaDev/fabric#8`](https://github.com/ExaDev/fabric/issues/8)).

## Scope & Strict Architectural Boundary

- **In Scope:** Serves synthetic `/sys/class` metadata and netlink `udev` `add`/`remove` events alongside rename-safe `/dev/*` stubs (`seccomp_unotify` `ADDFD`), `virtio-gpu` 2D/SW (and CVM SW/`VKMS` over DTLS/SRTP), and 2-phase `topology_changed`/`topology_ack` hot-add and `resource_yield`/`driver-C/R`, implementing `RemoteDeviceTransport` (USB/IP, serial/`waypipe`, marshaled RPCs for multi-device pooling with fail-closed `node-bound` fallback on pointer-`ioctl`s) and consuming `NodeBoundHandler` (VFIO hotplug, evacuation, dormant gating).
- **GPU dispatch:** `gpu_policy` alone decides how a GPU workload reaches a device: CUDA API remoting, the Metal compute RPC, `node-bound` VFIO migration of the microVM (`node_bound`), or an opt-in process sandbox on a shared host GPU (`gpu_sandbox`) for a trusted pool under `SignedArtifactOnly`. There is no unsandboxed path. On distributions that restrict unprivileged user namespaces, `bwrap` needs an AppArmor profile that grants it `userns`; without one the probe fails and the host offers no sandbox.
- **GPU execution on the device's host:** `cuda` runs a guest's driver calls through `libcuda`, with one context for each session and no access to another session's memory or handles. `metal_compute` compiles and runs explicit Metal kernels. `gpu_rpc` serves both to the guest's request protocol.
- **Hot-add and drain:** `pressure` serves `/run/fabric/pressure.sock`. Ranks subscribe, get signed topology changes and synthetic `udev` events, and acknowledge `(arbiter_epoch, seq)`. No rank loses a device before all have acknowledged or the grace period has ended; after that, a checkpointable device is checkpointed first and any other waits until its workloads are terminated.
- **Remote devices in the guest:** `cuse` presents a byte-stream device of another host as a character device through `CUSE` (`CONFIG_CUSE`). `usbip` imports a USB device of another host and attaches it to the kernel's `vhci-hcd` controller.
- **Observability Boundary:** Instruments strictly against the **OpenTelemetry Rust API** (`traces`/`metrics`/`logs`) and W3C Trace Context—zero OTLP SDK or collector coupling.
- **Out of Scope:** Vendor hardware drivers, VMM internals, and mesh routing.
- **Language Policy:** 100% pure Rust in git (all bindings, eBPF, and tooling compiled/emitted from Rust).
