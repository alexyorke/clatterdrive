[Documentation](README.md) / Engineering history / October 22, 2026

# Code audit and regression evidence

This report covers the review that began at [a31a051](https://github.com/alexyorke/clatterdrive/commit/a31a051) on `master`. It records the changes and checks from that revision. For current build instructions, use [Development](development.md).

## Scope

The review covered tracked, hand-maintained Python code, both desktop launchers, unit and UI tests, tools, scripts, configuration, workflows, container files, the reference manifest and the two hand-written HTML pages present then. Reviewers traced suspected defects to their callers and added regression cases. They excluded generated HTML and JSON, recordings, images, lockfile internals and third-party packages from line-by-line review.

The first ten new regression cases failed on the baseline. The corrections below address specific behaviors. The audit did not establish acoustic fidelity or test every environment.

## What changed

| Area | Failure or risk | Correction |
| --- | --- | --- |
| Physical I/O | A cache hit could bypass range validation and speculative reads could exceed the volume. | Validate before cache and readiness checks. Bound read-ahead by physical capacity. |
| Scheduling | Adjacent partial-block requests could merge into too few blocks. A head-position lookup could kill dispatch. | Preserve block coverage, reject unusable depths, tolerate advisory lookup failures and count a merged dispatch once. |
| Power | Shutdown during startup could leave pollers waiting. Idle transitions could race foreground work. | Report startup failures and stopped access. Serialize idle decisions, preserve the original idle clock through slowdown and give expired standby timers priority over calibration. |
| Filesystem | Negative ranges, empty writes and removed descendants produced inconsistent state. | Reject negative ranges, skip empty writes and reconcile missing descendants during root scans. |
| Writeback | A dequeued write could disappear from pending counts. Competing drains could mask failures. | Track writes through completion, serialize drainers, retain failed batches and surface background errors to synchronization before retry. |
| WebDAV | Custom destinations and recursive copies could escape the intended tree or overlap the source. | Retain WsgiDAV containment checks, preflight links and junctions, and reject normalized overlapping destinations before mutation. Concurrent changes by another local writer remain a risk. |
| Audio and shutdown | A failed worker stop could close an active recording. An exception could skip later cleanup. | Keep the recorder alive until its worker stops, reject negative frame counts before moving the clock and run all server cleanup callbacks. |
| Launchers | A malformed status line or split UTF-8 could hide readiness. Invalid capacities could reach the backend. | Validate finite capacity, ignore unrelated output, buffer Swift output through newline boundaries, drain profile output and use IPv6 loopback for wildcard IPv6 shutdown. |
| Build and test tools | Child output could fill pipes or prevent a readiness timeout. Native failures could be ignored under Windows PowerShell. | Drain a bounded log tail continuously. Check startup deadlines even for silent children and propagate native failures from build, signing, restore and test scripts. |
| Calibration | Incorrect alignment direction, filtered window weights and short clips distorted analysis. | Correct cross-correlation direction, retain matching weights and zero-pad short FFT windows while preserving duration. |

The review used the [Seagate IronWolf Pro manual, Rev. D](https://www.seagate.com/files/www-content/product-content/ironwolf/en-us/docs/100835984d.pdf) to distinguish unload, reduced RPM and standby. It used [Linux VFS writeback error handling](https://docs.kernel.org/filesystems/vfs.html#handling-errors-during-writeback) as a reference for surfacing failures. The simulator provides a narrower completion model than a kernel filesystem.

## Verification record

| Stage | Result on the review host |
| --- | --- |
| Baseline | 221 passing tests |
| Targeted checks | 67 filesystem, scheduler and disk tests, 57 power-state tests, 46 writeback and virtual-drive tests, 66 audio and app tests. The groups overlap. |
| First full pass | 245 tests in 59.08 s and all six startup benchmark checks |
| Follow-up | 282 tests in 61.64 s, including 24 repeated COPY/MOVE workflows. Lint and type checks passed on 72 files. |
| Windows | 11 launcher tests and one source WebDAV run using paths with spaces. The run exercised MKCOL, PUT, GET, DELETE, audio, event recording and shutdown. |

The patch kept the existing audio fixtures, acceptance thresholds and five-second HTTP timeout. Cross-platform and packaged checks belonged to CI. The Windows host had no Swift toolchain.

## Unresolved at the end of this review

A MOVE request timed out in two parallel runs, then passed in isolation, 12 repeated workflows, the 23-test WebDAV suite and the final full run. The subprocess pipe fix applied to the end-to-end harness. The intermittent in-process issue needed a separate [HTTP timeout investigation](http-timeout-investigation-2026-10-22.md).

Other candidates at the time included stale optional environment settings, startup head-load telemetry, background scans, property-tree URLs, Windows UI shutdown coordination and calibration input validation. Treat these as historical leads. Reproduce them on the current revision before opening a bug.
