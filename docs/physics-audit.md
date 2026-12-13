[Documentation](README.md) / Engineering history / September 19, 2026

# Runtime physics audit

The audit covered 31 runtime Python modules, roughly 10,900 lines at the time. It checked whether the model followed physical constraints and preserved event timing. It also sampled launcher settings, tests and tools. The [current model](firmware.md) adds a sampled servo, head switches, zone skew and explicit retries to this earlier work.

## Coverage

| Subsystem | Modules read | Main question |
| --- | ---: | --- |
| Audio | 7 | Do filters and resonators behave consistently across sample rates and during parking? |
| Disk model | 4 | Are throughput units, transitions, cache state and read-ahead consistent? |
| Profiles and priors | 2 | Are the queue depth and terminology plausible? |
| Scheduling and events | 3 | Does the renderer receive enough information about physical movement? |
| Filesystem | 5 | Do metadata assumptions preserve earlier persistence fixes? |
| Frontends and configuration | 7 | Does WebDAV exercise the intended disk path? |
| Runtime | 3 | Do supporting utilities affect the physical model? |

## Corrections and evidence

### Power and parking

The [IronWolf manual, section 2.5.4](https://www.seagate.com/content/dam/seagate/migrated-assets/www-content/product-content/ironwolf/en-us/docs/100804010b.pdf) distinguishes unloaded heads at full speed from standby with a stopped spindle. The revised unload preserves RPM. Parking completes movement and settling, reaches the parked state and excites the stop. Transition telemetry follows elapsed time. A cancelled transition can no longer finish over a newer one. Repeated startup samples preserve the envelope, and a request that waited for readiness avoids another spin-up.

### Throughput and queueing

The [IronWolf Pro manual, table 4](https://www.seagate.com/content/dam/seagate/assets/products/nas-drives/ironwolf-pro-hard-drive/files/Seagate_IronWolf_Pro_SATA_Product_Manual_24-20-16-12TB_206815300B.pdf) gives sustained transfer rates in decimal MB/s. Using binary MiB/s had overstated the rate by 4.86%. The correction updated transfer times and inferred sectors per turn while preserving volume capacity units.

The [Intel and Seagate NCQ paper](https://www.seagate.com/docs/pdf/whitepaper/D2c_tech_paper_intc-stx_sata_ncq.pdf) defines 32 command tags. Two SATA presets previously permitted 64. The model now caps these at 32, separates seeking from rotational wait and retains the adaptive read-ahead window across calls.

### Signal generation

The renderer scales modal excitation with the time step. Noise filters and transient envelopes keep their time constants at other sample rates. The earlier startup filters used 22,050 Hz as a reference and the running filters used 44,100 Hz. A stopped rotor produces no periodic excitation. See [Smith on modal expansion](https://www.dsprelated.com/freebooks/pasp/Modal_Expansion.html) and [Sachs on single-pole filters](https://www.dsprelated.com/showarticle/779/ten-little-algorithms-part-2-the-single-pole-low-pass-filter).

Physical events gained signed displacement, target position, positioning delay and initial track fraction. Small seeks keep their actual size. Transfers start after positioning and end at their computed duration. A full cache hit emits no transfer. The workload mapper stopped adding duplicate seeks and applying extra force based on fragmentation, directory size, queue depth or repetition. Hand-authored events retained their compatibility path.

## Evidence from that revision

The Windows run passed 210 tests, six startup checks, lint and type checks across 66 source files, and a source WebDAV end-to-end run with audio and event traces. Metadata correlation was 0.999605 and RMS difference was 0.007083. The review did not exercise packaged launchers, mapped drives or speaker playback.

The startup and power-cycle demo fixtures and their documentation copies changed. The metadata fixture and independent recording stayed fixed. The comparison encoded both sides as PCM16 because even a single quantization step could change a magnitude-weighted spectral statistic. Acceptance limits stayed fixed.

## What remained uncertain

That revision used a proxy for sequential boundaries and limited spans for cache capacity. It lacked vendor-specific servo timing and full position telemetry for some background work. Subsequent changes address several of those gaps. The following still require caution.

- Published timing and sound power cannot determine individual mode gains, mounting response, thermal behavior, head aerodynamics or manufacturing tolerances.
- A volume’s virtual block layout, directory growth, journal and writeback clustering approximate a filesystem. Host files and simulated allocation state have separate durability boundaries.
- Storage readiness, the standalone startup reference and accelerated playback cover different timing paths. Compare like workloads before interpreting a result.

[Earlier reliability review](realism-reliability-notes.md) · [Current playback checks](realtime-audio.md)
