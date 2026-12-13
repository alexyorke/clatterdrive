# ClatterDrive documentation

[Open the listening page](https://alexyorke.github.io/clatterdrive/) · [Project README](../README.md) · [Report an issue](https://github.com/alexyorke/clatterdrive/issues)

## Pick a starting point

| Goal | Open in a browser from a checkout | Read on GitHub |
| --- | --- | --- |
| Hear the motor start and the heads park | [Sound library](index.html) | [First recording](../README.md#make-your-first-recording) |
| Inspect a seek or compare two disks | [Drive Lab](audio/lab/index.html) | [Firmware model and sources](firmware.md) |
| Compare file operations | [Workloads](audio/workloads/index.html) | [Experiment recipes](experiments.md) |
| Change the sound of a click | [Seek synth](mh-thrash-lab.html) | [Synth parameters](experiments.md#build-a-click-loop) |
| Run a local volume | [Command builder](start.html) | [Setup and troubleshooting](usage.md) · [Configuration](configuration.md) |

The HTML pages work directly from a local `docs` folder. GitHub’s file viewer shows their source. Use the [published site](https://alexyorke.github.io/clatterdrive/) for playback online.

## Develop and verify

- [Developer guide](development.md) covers the source layout, checks, desktop packaging and site maintenance.
- [macOS testing](macos-vm.md) covers the hosted runners, a local VM and interactive checks.
- [Real-time playback](realtime-audio.md) explains latency, underruns and the offline benchmark.
- [Controller measurements](firmware-results.json) and [enterprise startup checks](reference-calibration/startup_reference_summary.json) measure different parts of the model. The [startup chart](reference-calibration/startup_reference_summary.svg) visualizes the latter.

## Historical engineering notes

These reports describe the code and checks at the time of each investigation. Use the current [firmware guide](firmware.md) for the implemented model.

- September 19, 2026 · [Mechanical assumptions and persistence](realism-reliability-notes.md) and [runtime physics audit](physics-audit.md)
- October 22, 2026 · [Code audit and regression evidence](code-audit-2026-10-22.md)
- October 22–23, 2026 · [Investigation of intermittent HTTP timeouts on Windows](http-timeout-investigation-2026-10-22.md)
