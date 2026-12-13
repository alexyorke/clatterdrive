[Documentation](README.md) / Real-time audio

# Diagnose playback gaps

A realistic waveform and smooth playback are separate problems. At 44.1 kHz a 1,024-frame buffer lasts **23.22 ms**. If the audio callback needs another block before the renderer can supply it, the listener can hear a gap.

## Measure your machine

Stop other simulator instances and heavy tests. In a [prepared checkout](usage.md#start-from-source), run the offline benchmark.

```sh
uv run python -m tools.audio_realtime_benchmark
```

This exercises planning and rendering for 200 chunks of mixed requests. Check the median, 95th percentile, maximum and missed deadlines. If the 95th percentile reaches the buffer budget, the command exits with a failure. A passing run can still contain occasional slow chunks.

For a device test, turn down the output volume first. The next command plays repeated seeks for 30 seconds.

```sh
uv run python -m tools.audio_realtime_benchmark --live --seconds 30
```

| Result | Interpretation | Next check |
| --- | --- | --- |
| High `p95_ms` offline | Planning and synthesis are too slow for the current budget. | Repeat under a lighter load. Compare the same chunk size and workload. |
| `buffer_underruns` | The callback found an empty queue and supplied silence. | Check slow chunks, CPU contention and any worker error. |
| `device_underflows` | The device reported an output underflow. | Try the same workload on another output and note the device index. |
| `render_error` | The producer failed. | Keep the error and reproduce with a short, isolated workload. |
| Clean counters with an audible click | The click may be part of the model or occur farther along the output path. | [Capture a WAV and trace](usage.md#record-a-session). Check whether the click occurs at a seek or park during offline playback. |

A live underrun, device underflow or producer error fails the live check. The test covers the configured output and a specific workload. Include the device, OS, buffer timing and counters when reporting a gap.

## From motion to a buffer

1. The [firmware controller](firmware.md) computes motion for each contiguous media pass. The [renderer](../clatterdrive/audio/core.py) interpolates current, velocity and position. Torque changes excite the arm and enclosure. A hand-authored event without controller inputs uses an analytical fallback.
2. Shaft angle advances at the audio sample rate. Servo feedback uses 256 observations per revolution. The motor and drag balance at equilibrium. Power transitions interpolate sampled RPM. A standalone spin command uses the separate motor model.
3. Each resonator runs as a compiled second-order filter. For state matrix A the denominator is `[1, -trace(A), det(A)]`. The initial delays represent the previous displacement and velocity. The conversion follows [SciPy’s difference equations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lfilter.html).
4. The renderer processes noise, rotor harmonics, source routing and output filtering in blocks. If startup changes state inside a block, it splits the noise calculation at that sample and retains the filter state.
5. The [playback worker](../clatterdrive/audio/engine.py) synthesizes audio, writes the optional WAV and keeps four chunks queued. This adds about 93 ms of lookahead plus device latency. After the first fill, the next block uses the preceding wall-clock interval to preserve spacing between newly arrived commands.
6. The device callback copies prepared samples. It leaves synthesis, file writes and error recovery to the producer, following the [sounddevice callback guidance](https://python-sounddevice.readthedocs.io/en/0.5.1/api/streams.html). The engine reports worker and device issues through `playback_health()`.

## Regression coverage and historical timing

[Renderer tests](../tests/test_audio_performance.py) compare the fast and scalar paths at 22.05, 44.1 and 48 kHz across profiles, irregular buffers, seeks, parking and an in-block startup transition. The waveform checks use absolute tolerance 1e-10 and relative tolerance 1e-8. Other tests exercise partial copies, underrun silence, queue limits and cleanup after device failure. [Motion tests](../tests/test_drive_motion.py) cover deadlines, short seeks above idle and buffer boundaries.

On September 20, 2026, a Windows host measured a 5.90 ms median, 12.02 ms p95 and 19.86 ms maximum across 200 chunks with zero misses. A 30-second headphone test reported no underruns, underflows or producer error. The earlier renderer took roughly 48 ms per chunk at the median on that machine. These figures describe that revision and host. Measure the current checkout on your own system before tuning it.
