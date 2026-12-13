[Documentation](README.md) / Engineering history / October 22–23, 2026

# Intermittent HTTP timeouts on Windows

**Finding.** Three requests missed the five-second deadline while waiting inside host filesystem calls. Other Python threads kept running. The lower-level cause of the stall remains unknown. The evidence does not identify a disk, driver or filter. This investigation added diagnostics and kept the existing HTTP deadline.

The baseline was [07646da](https://github.com/alexyorke/clatterdrive/commit/07646da) on Windows with Python 3.12.10. Times below are Pacific. See [the original audit](code-audit-2026-10-22.md) for the earlier intermittent MOVE failure.

## Triage a recurrence

1. Record the revision, OS, Python version, worker count, request method, response status and whether the command ran elevated. Keep the bounded HTTP error body and pytest report.
2. Check `.tmp_tests/http-timeouts/` for watchdog snapshots. Pair the early stack with the timeout stack. Compare the **capture** time with the **save** time. A slow file write can delay the diagnostic itself.
3. Check the heartbeat and the request, scheduler and writeback stacks together. A watchdog warning can also occur on an operation that eventually succeeds.
4. Use a unique repository-local pytest base directory per run. The [test script](../scripts/test.ps1) does this automatically. Avoid sharing temporary directories between administrator and normal sessions.
5. If a reproduction requires system-wide tracing, use the [bounded capture procedure](#bounded-storage-capture). Review private paths before sharing any excerpt. Do not commit ETL recordings, stack dumps or raw reports.

A stalled MOVE might already have changed files. Inspect both paths before considering another operation. Longer deadlines, automatic replay, disabling filters or skipping containment and durability checks would obscure the cause.

## What the stacks showed

At approximately 23:18 on October 22, three independent workers recorded the same request-thread location at the one-second watchdog and the five-second timeout.

| Request | Frozen location | Early / timeout snapshot IDs |
| --- | --- | --- |
| Directory MOVE | `ntpath.realpath` during WsgiDAV containment checks | `66cf6c8d90cd44099a0973248e9e84be` / `14db19c7e8e54c859f0530f5cb8aca23` |
| Directory MOVE | `os.rename` called by `shutil.move` | `6c48f6689ff642b99e9029b11ad27536` / `593715b3e97e4e128e44f6aed5a03845` |
| Range GET | `os.path.isfile` during `mimetypes.init` | `4d567cc592d342e8900a13cca9800ab8` / `29b8d55c73c44431a9c7aedc6e5ce3e1` |

These identifiers refer to private `timeout-ID.txt` files and the local `http-investigation-v5.xml` report. The revised watchdog freezes frame locations before accessing the filesystem. The earlier diagnostic held live frames, which could advance before formatting.

Heartbeat gaps peaked at 63–79 ms. Scheduler and writeback workers were idle. Early snapshots captured at monotonic time 264462.5 reached disk around 264480.6, roughly 18 seconds later. Timeout snapshots took another 14 seconds to save. No matching sleep, wake or system error appeared. An online and healthy NVMe status could not rule out intermittent delays.

The investigation varied worker counts between 4 and 16, repeated 100 operations on one server with 10 ms dirty expiry, ran audio work concurrently and tried restarting after an idle minute. An isolated performance assertion passed on rerun. None of these runs identified the underlying component.

## Capture history

| Time | Evidence | Interpretation |
| --- | --- | --- |
| Oct 22, 23:36 | A circular administrator capture covered a 48-pass run with a PUT 500 and a DELETE 403. The 3.81 GB file contained 26,577,911 events. | Neither failure was a timeout. The earliest retained classic FileIo record was at 23:38, after the failures. Zero lost events did not guarantee coverage of the original interval. |
| Oct 23, 00:00 | Three 50-test rounds passed. A 7.97 GB file-mode recording lost 318,897,149 events. | Four one-second alerts caught three temporary-file closes and one rename. All completed. Heavy tracing could itself have changed timing. |
| 00:06 | DiskIO.light and FileIO.light recorded 634 MB and lost 73,224 events. All 50 tests passed. | The lighter built-in profiles still lost data. The helper detected and reported the warning. |
| 00:11 | The custom profile recorded 513 MB. All 50 tests passed in 12.293 s. FileIo began before testing. `tracerpt` counted 5,230,299 events with zero lost. | A useful short baseline. Some records did not match the installed decoder schema. Event count and successful decoding are separate checks. |
| 00:14–00:15 | Six rounds passed, 300 tests total. The 2.22 GB recording showed no stop-time loss warning and no new watchdog snapshots. | No failing request was available for attribution. A full payload decode was still outstanding. |

The first two HTTP errors lacked useful response bodies. The test helper now reports bounded bodies and lets pytest configure logging. Both cases passed separately, then ten repeated suites passed, followed by 283 full-suite tests in 43.57 seconds. Those results leave the cause of the two errors open.

Regular-user reruns also exposed a distinct `WinError 5` on shared pytest cleanup. Four rounds of 50 passed before the fifth was interrupted. An isolated base directory then allowed all 50 tests to exit cleanly in 12 seconds. This addressed cleanup permissions only.

## Bounded storage capture

The maintained [capture helper](../scripts/capture-http.ps1) uses [HttpStorage](../scripts/http-storage.wprp). It collects DiskIO, DiskIOInit, FileIO, FileIOInit, loader and process/thread events with 256 buffers of 1,024 KiB. It omits the original broad profiles, minifilter callbacks and stack walks. An earlier non-administrator attempt failed with `0xc5585011`.

Only collect a system trace on a test host where you have permission. It can expose unrelated paths and processes and consume several GB. Check for an active recording first and leave other sessions alone. From an administrator PowerShell in the project root, start with one round.

```powershell
wpr -status
.\scripts\capture-http.ps1 -Rounds 1
```

The helper writes a unique directory under `.tmp_tests`, stops after the first failed round and saves the recording from the same session. Check the stop log, event losses, decoder warnings and timestamps before drawing conclusions. Use a longer bounded run such as `-Rounds 6` only when there is a specific reproduction to test. Compare against the same workload without elevation or tracing.

[Microsoft’s WPR introduction](https://learn.microsoft.com/en-us/windows-hardware/test/wpt/introduction-to-wpr) · [Test workflow](development.md#python-checks)
