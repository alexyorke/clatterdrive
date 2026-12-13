[Documentation](README.md) / Engineering history / September 19, 2026

# Head movement and write completion

This review asked two questions. What should cause a click? When can a caller assume that a write has finished? The answers below describe the September changes. The [current firmware guide](firmware.md) covers later work on individual media passes, head switches and servo current.

## Which sounds belong in healthy I/O?

[Seagate’s listening guide](https://www.seagate.com/support/kb/identifying-hard-drive-sounds-and-determining-what-they-mean/) describes a steady whir, light seek clicks, a harder parking click and amplification by the surface under the drive. Those observations support separate spindle, actuator, parking and chassis contributions.

Healthy heads [fly above the platter](https://opendsa-server.cs.vt.edu/ODSA/Books/fu/comp502/fall-2020/Franklin_Fall_2020/html/Diskdrive.html). The change removed a recurring head-to-media contact impulse from normal reads, writes and metadata operations. The load transient represents release from the ramp and suspension. Parking still excites a mechanical stop.

The September approximation tied track changes to `60 / RPM / transfer_duty` seconds. At full duty, a track passes in 8.333 ms at 7,200 RPM and 11.111 ms at 5,400 RPM. The formula accounted for spindle speed but omitted skew, partial tracks and prefetch. Foreground commands now use explicit track boundaries.

## When does a write finish?

| Boundary | Behavior established by the review |
| --- | --- |
| Synchronous [block adapter](../clatterdrive/block_frontend.py) | It holds the simulation and backing-store operation together. Reads, flushes, discard and close wait for the active backing write. This limits concurrency on that adapter. WebDAV keeps its own queue. |
| Backing store | A short read raises an error. A successful close flushes the store and rejects later I/O. The caller can retry a failed close flush. |
| [Allocation sidecar](../clatterdrive/fs/persistence.py) | The writer creates a unique temporary sibling, flushes Python buffers, calls `os.fsync` and replaces the previous file. A write, flush or replace failure propagates and triggers cleanup. A failure before replacement preserves the previous state and leaves the simulator dirty for retry. |

A sidecar update protects the map as a single file. It cannot commit the host file contents and allocation state together. Directory durability after power loss depends on the host filesystem. Multiple processes sharing a volume have no coordination. See [Python’s fsync reference](https://docs.python.org/3/library/os.html#os.fsync) and [Windows file caching](https://learn.microsoft.com/en-us/windows/win32/fileio/file-caching).

## Regression coverage

The review tested healthy I/O, spindle-dependent timing, recovery from a sidecar flush failure, ordering while a backing write blocks, short reads and calls after close. The audio reference bounds and golden tolerances stayed unchanged.

[Next review · runtime physics](physics-audit.md) · [How to stop and restart a volume](usage.md#stop-and-restart)
