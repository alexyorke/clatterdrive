[Documentation](README.md) / Firmware and physics

# How ClatterDrive turns commands into sound

A file read can produce a click, a series of clicks or no sound above the motor hum. A cache hit avoids arm movement. A miss sends the arm to a track, waits for a sector and transfers the requested blocks. An operation that crosses a surface boundary can require multiple passes.

**One simulation drives timing and sound.** The WebDAV provider and raw block adapter share a behavioral model of a disk controller. Python code schedules requests, manages caches, changes power states and solves the motor and actuator motion. Each media pass supplies timing to the storage layer and motion inputs to the audio renderer.

| What you hear | What drives it | How to examine it |
| --- | --- | --- |
| A rising whine at startup | Shaft phase and speed, motor harmonics, airflow and bearing noise | [Power-on WAV](audio/spinup-idle-park.wav) |
| A brief click during a read | The voice coil accelerates and brakes the arm. Its reaction excites the enclosure. | [Step through a seek](https://alexyorke.github.io/clatterdrive/audio/lab/) |
| A burst of chatter | Many requests visit different tracks. Directory and journal work adds more passes. | [Compare workloads](https://alexyorke.github.io/clatterdrive/audio/workloads/) |
| A distinct final knock | The arm unloads onto the ramp. The motor can continue spinning. | [Standby and wake WAV](audio/idle-standby-wake.wav) |

The project runs no proprietary ROM and uses no recorded sound effects. The model omits the vendor CPU, bus signaling, preamplifier and error-correction codec. Treat the results as an audible experiment. A drive name describes a profile, with several parameters estimated from different devices.

## Reproduce the comparison

From a [prepared checkout](usage.md#start-from-source), run a benchmark and open its WAV.

```sh
uv run python -m tools.firmware_benchmark --profile seagate_ironwolf_pro_16tb --seed 719 --wav ironwolf.wav --trace ironwolf.json
uv run python -m tools.firmware_benchmark --profile wd_ultrastar_hc550 --seed 719 --wav ultrastar.wav --trace ultrastar.json
```

Both drives idle for two seconds, seek randomly for four seconds, pause for half a second and read 192 MiB in order. Fixed request spacing explains the steady cadence. The [experiment guide](experiments.md) gives expected values and a trace reader. The [sound library](index.html) also includes irregular workloads. The standby demo compresses the power cycle. The startup demo keeps the desktop spin-up duration and shortens the idle interval before parking.

## Calibration against product manuals

The table compares the change from idle to seeking in dB. The two test runs use different random LBAs and excitation noise. The same model and fitted parameters apply to both. See the [numeric reports](firmware-results.json) for controller timing, coil loss, peak current and streaming results.

| Profile and reference | Published typical difference | Fit sequence, seed 113 | Second sequence, seed 719 |
| --- | ---: | ---: | ---: |
| Desktop proxy, [three-disk Barracuda 7200.14, §2.6 and §2.10](https://www.seagate.com/files/www-content/product-content/barracuda-fam/desktop-hdd/barracuda-7200-14/en-us/docs/100686584l.pdf) | 2 dB | 2.02 dB | 2.08 dB |
| [Seagate IronWolf Pro 16 TB, Rev B, table 18](https://www.seagate.com/content/dam/seagate/assets/products/nas-drives/ironwolf-pro-hard-drive/files/Seagate_IronWolf_Pro_SATA_Product_Manual_24-20-16-12TB_206815300B.pdf) | 4 dB | 4.00 dB | 4.03 dB |
| [Western Digital Ultrastar DC HC550 SATA, §6.7](https://documents.westerndigital.com/content/dam/doc-library/en_us/assets/public/western-digital/product/data-center-drives/ultrastar-dc-hc500-series/product-manual-ultrastar-dc-hc550-sata-oem-spec.pdf) | 16 dB | 15.99 dB | 15.85 dB |

The manuals describe sound power under controlled conditions. This test computes a dimensionless ratio of A-weighted PCM mean squares using the [IEC 61672 frequency response](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/pdf/Ansys_Sound_Analysis_and_Specification_Users_Guide.pdf#page=185). It subtracts the last second of idle in logarithmic units from the four-second seek interval. The bare-drive mounting profile is used at 44.1 kHz. A single coupling gain per drive fits the relative level. Other mounts can change it. The remaining three generic profiles use estimated gains.

The WD workload adds half a revolution to the seek time in the request-spacing calculation. The Seagate workload adds one revolution, split between its access-time assumption and rotational latency. Random LBAs sample the formatted geometry. This approximates each vendor's seek workload. The second sequence checks that the fit generalizes to other requests. It cannot establish microphone SPL, timbre, a specific unit's mechanical resonances or compliance with ISO 7779. The [enterprise startup checks](reference-calibration/startup_reference_summary.json) exercise a separate synthesis path with a target speed. Passing those six checks says little about the exact waveform of a live power transition.

## Follow a request to its sector

1. **Tag selection.** The queue exposes at most the configured device depth or 32 tags. Overlapping ranges with a writer retain dependency order. Flushes and the simulator's synchronous operations form conservative ordering boundaries. Eligible tags are scored against one spindle and cache snapshot, with expired deadlines taking priority. A failed estimate retains the fallback scheduling path. This draws on the [Intel and Seagate NCQ paper](https://www.seagate.com/docs/pdf/whitepaper/D2c_tech_paper_intc-stx_sata_ncq.pdf).
2. **Controller memory.** A full cache hit produces no media event. Read-ahead fills only as complete blocks pass under the head, stops at the track end or a known fault, and can continue a partially read block without waiting another revolution. The predictor sees the host span even on partial hits. Dirty writes, pressure, expiry, draining and persistence are modeled by the virtual drive layer. A bare flush carries no mock sector. A force-unit-access write waits for its media plan to finish. See [write-back semantics](https://docs.kernel.org/block/writeback_cache_control.html).
3. **Physical address.** Eight zones approximate the higher outer-track capacity. Each block has an absolute angular address, including cumulative surface and cylinder skew. The phase advances during decoding, movement, settling, rotation, transfers and completion. The drive splits commands at every track and zone boundary. One full track takes one revolution, 8.333 ms at 7,200 RPM. A switch consumes part of the skew interval. A missed sector costs the remaining turn. See [DIXtrac, CMU-CS-99-176](https://pdl.cmu.edu/ftp/DriveChar/cs-99-176.pdf).
4. **Actuation.** The controller builds a bounded-acceleration reference with smoothed edges. Each servo wedge samples displacement and velocity error, adds acceleration feedforward and computes an amplifier voltage. The electrical plant integrates an RL coil under held voltage and back EMF. Mean current supplies torque against inertia and pivot damping. The current integral also gives copper loss. The gate requires consecutive low-error, low-velocity samples, with tighter limits for writing. A head change includes a small alignment trim. One media event carries enough inputs to reproduce the same cached servo solution in either renderer.
5. **Recovery.** Optional weak sectors are physical addresses. A failed pass returns to that sector on the next revolution. Multiple defects divide the request into independent passes. This changes time and telemetry only. No real data is corrupted. Healthy media is the default. For a reproducible example, pass `weak_sectors={4: 2, 7: 1}` to `HDDLatencyModel` and read ten blocks starting at 2. Three retry turns add 25 ms at 7,200 RPM. The legacy `enable_retry_recovery=True` option supplies a small demonstration map. No field failure rate is inferred.

## Measured inputs, estimates and limits

| Subsystem | Evidence and assumptions |
| --- | --- |
| Voice coil | [Wang et al., 2015](https://onlinelibrary.wiley.com/doi/10.1155/2015/989854) give 0.026 N·m/A and 1.309×10⁻⁶ kg·m² for an experimental actuator. These are representative inputs for all profiles. The 12 V supply, 4.6 Ω, 0.35 mH, 1.15 A limit, friction, arm geometry and gains are estimates. |
| Servo samples | A [real desktop HDD study, §IV](https://skoge.folk.ntnu.no/prost/proceedings/acc11/data/papers/1147.pdf) reports 256 servo sectors at 7,200 RPM. That yields 30,720 observations per second. The 52.7 nm reference pitch is borrowed from a [different dual-stage benchmark](https://masahiromae.github.io/pdf/presentation/202309_IEEJMEC_Mae.pdf). The current single-stage plant omits piezoelectric fine positioning, read-channel noise and learned repeatable runout. Reported residuals are ideal model errors. |
| Spindle | The shaft obeys `J dω/dt = τ − bω − cω abs(ω)`. The controller solves a constant torque per stage to reach the specified speed within its timing budget. It integrates phase across power samples. The [IronWolf hardware fit](../clatterdrive/hardware_priors.py) supplies estimated inertia and drag constrained by electrical and mechanical priors. Other stacks use effective platter masses and estimated loss. This is an inverse timing model. It cannot predict startup current or stall from first principles. |
| Acoustics | The signed torque changes drive damped arm, cover, base, desk and enclosure modes, following the relationship between [seek current and acoustic excitation](https://www.jstage.jst.go.jp/article/jsmeintmovic/6.1/0/6.1_320/_article/-char/en). Shaft orders track phase. Airflow and bearing noise follow speed through loading and unloading. Modal frequencies, radiation, phase jitter and ramp contact gains are engineering estimates. Stereo room response and absolute sound pressure are outside this model. |
| Addressing | The configured virtual volume maps across the simulated stroke. Its cylinder count and 4 KiB block geometry are scaled, even with a 16 TB drive profile. Track pitch controls the fine positioning tolerance independently. Exact manufacturer format, defect slipping and platter layout are unknown. The IronWolf profile uses the Rev B table 4 maximum as a media-rate input. The summary table gives different sustained rates. Switches and skew further reduce delivered throughput. |

## Read the controller output

For each pass, `emitted_at` is in seconds. Add `transfer_delay_ms / 1000` to locate its first transferred byte. The delay includes acquisition and `rotation_ms`. A command may span several records with increasing `command_offset_ms`. The `media_lba`, `surface`, `media_phase`, `track_delta` and `target_track` fields locate the motion. `peak_current_a`, `coil_loss_j`, `position_error_nm` and `retry_pass` describe the controller outcome. Physical telemetry bypasses the older hand-authored event approximations. See [the controller](../clatterdrive/hdd/firmware.py), [servo solver](../clatterdrive/servo.py) and [regression tests](../tests/test_firmware.py).
