[Documentation](README.md) / Development

# Build, test and contribute

Choose the smallest loop that covers your change. Editing the listening site needs a browser. The backend uses Python 3.12+ and [uv](https://docs.astral.sh/uv/). Building a desktop launcher also requires its native toolchain.

## Find the right code

| Follow a request | Start here |
| --- | --- |
| Parse CLI options, select presets and launch | [Entry point](../clatterdrive/__main__.py) · [Configuration](../clatterdrive/config.py) · [Profiles](../clatterdrive/profiles.py) · [Server](../clatterdrive/app.py) |
| Turn WebDAV operations into simulated disk work | [Provider](../clatterdrive/webdav/provider.py) · [Virtual disk](../clatterdrive/hdd/) · [Filesystem](../clatterdrive/fs/) · [Persistence](../clatterdrive/fs/persistence.py) |
| Use the synchronous raw block API | [Block adapter](../clatterdrive/block_frontend.py). This is a Python extension point. The project ships no kernel driver. |
| Trace scheduling, rotation and motion | [Latency](../clatterdrive/hdd/latency.py) · [Firmware](../clatterdrive/hdd/firmware.py) · [Servo](../clatterdrive/servo.py) · [Events](../clatterdrive/storage_events.py) |
| Follow an event to the speakers | [Renderer](../clatterdrive/audio/core.py) · [Physical model](../clatterdrive/audio/physics.py) · [Playback](../clatterdrive/audio/engine.py) |
| Check the origin of a constant | [Calibration](../clatterdrive/audio/calibration.py) · [Hardware priors](../clatterdrive/hardware_priors.py) · [Source notes](firmware.md) |
| Change a launcher, its packaging or CI | [Launchers](../launcher/) · [Build scripts](../scripts/) · [Workflows](../.github/workflows/) |

## Python checks

Run from the repository root. Use the locked dependencies and keep generated experiments in `.runtime/`.

```sh
uv sync --locked --group dev
uv run ruff check .
uv run python -m mypy .
uv run python -m pytest -n 4
```

For a quicker pass, replace the last command with `uv run python -m pytest tests/test_firmware.py` or a relevant test module. For the complete Python checks in PowerShell, run `.\scripts\ci.ps1 -PythonOnly -SkipE2E`. The [lint script](../scripts/lint.ps1) includes compilation and Vulture. The [test script](../scripts/test.ps1) also checks the audio benchmark. On Windows, `.\scripts\test-e2e.ps1` tests real WebDAV transfers, WAV output, the event trace and shutdown.

For the headless container path, run `uv run python -m tools.docker_webdav_audio_smoke` with Docker running. It uses `.runtime/docker-e2e/`. Desktop UI and mounted-drive tests need the corresponding OS.

## Update the listening site

Open `docs/index.html` directly. The site uses local styles, audio and ordinary scripts so the same files work from GitHub Pages, a checkout and the desktop bundles. For HTTP testing from the repo root, run `uv run python -m http.server 8000 --bind 127.0.0.1 --directory docs` and visit `http://127.0.0.1:8000/`. Stop it with Ctrl+C. This static preview is separate from WebDAV.

| Change | Edit and regenerate |
| --- | --- |
| Home page, navigation or command builder | Edit [index.html](index.html), [listen.js](listen.js), [shared styles](site.css), [start.html](start.html) or [start.js](start.js). Preserve the relative paths on all five pages. |
| Drive Lab | Edit [the player](audio/lab/index.html) and [lab.js](audio/lab/lab.js). [Build a standalone preview](experiments.md#make-a-shareable-drive-lab). Use `uv run python -m tools.generate_drive_lab --output-dir docs/audio/lab` to regenerate the published WAVs, traces and `recordings.js` with seed 719. Rebuild waveform previews after audio changes. |
| Seek synth | Edit [mh-thrash-lab.html](mh-thrash-lab.html). The local reference fitter reads its `const defaults` block. Check that Reset and the fitter still agree. |
| Workload page only | Edit [the template](../tools/workloads.html) or descriptions in [the generator](../tools/capture_workload_audio.py), then run `uv run python -m tools.capture_workload_audio --page-only`. |
| New workload runs | Use `uv run python -m tools.capture_workload_audio --output-dir .runtime/review` first. Omitting the output option replaces the published clips, JSON and page. Writeback batches can vary. |
| Startup, standby and metadata demos | Run `uv run python -m tools.generate_readme_demo_samples`. This updates the fixtures in `samples/` and their copies in `docs/audio/`. Review audio changes separately from copy changes. |
| Waveform previews | After a home-page WAV changes, run `uv run python -m tools.listening_peaks` to rebuild `docs/audio/peaks.js`. |

Run `uv run python -m pytest tests/test_docs.py`. Also check a phone-sized viewport, keyboard focus, seeking, switching drives during playback, synth rendering, WAV and JSON downloads, and a generated command. Try the downloaded site with the network disconnected. The external reading links require a connection.

## Desktop builds

### Windows

Use Windows x64, PowerShell, uv and the .NET 8 SDK. These commands restore dependencies, test the WPF launcher and create a portable ZIP.

```powershell
.\scripts\bootstrap.ps1
.\scripts\test-ui.ps1
.\scripts\package-windows.ps1
.\scripts\test-e2e.ps1 -Packaged -FromZip
```

Extract `.runtime\package\ClatterDrive-windows-x64.zip` and run `Start ClatterDrive.cmd`. For a local build without the ZIP, use `.\scripts\build-windows.ps1`. To create an MSI, run `.\scripts\build-installer.ps1`.

- `.\scripts\ci.ps1` runs the local Windows checks. Command Prompt wrappers such as `scripts\ci.cmd` are also available.
- Add `-IncludeUiE2E -IncludeMappedDrive` to the CI or release test script for interactive UI and WebClient checks. These need a desktop session.
- Installer tests install and uninstall software. Use the hosted workflow or a disposable Windows VM. Inside that VM only, set `$env:CLATTERDRIVE_INSTALLER_E2E_VM = "1"` and run `.\scripts\test-installer.ps1 -IncludeUiE2E -IncludeMappedDrive`.

### macOS

Use macOS with the Swift toolchain and Xcode command line tools. The bootstrap checks Swift, disk image tools, signing and WebDAV support.

```sh
bash scripts/bootstrap-macos.sh
bash scripts/test-macos.sh
bash scripts/build-macos.sh
bash scripts/package-macos.sh
bash scripts/test-macos-e2e.sh --include-mount
bash scripts/test-macos-e2e.sh --packaged --from-dmg --include-mount
```

Find `ClatterDrive-macos-arm64.dmg` or `ClatterDrive-macos-x64.dmg` under `.runtime/package/`. Signing and notarization depend on release credentials. For both architectures see [macOS testing](macos-vm.md).

## Audio validation

- `uv run python -m tools.trace_audio_scenarios` produces diagnostic traces. `uv run python -m tools.audit_audio_stack` checks the audio model.
- `uv run python -m tools.audio_physics_benchmark` checks the enterprise startup reference. [Firmware experiments](experiments.md) cover seek levels and streaming. [Playback checks](realtime-audio.md) test whether the renderer meets its deadlines.
- `uv run python -m tools.calibrate_ironwolf_physics` fits the mechanical prior and writes local results under `.runtime/`.
- `tools.fit_mh_reference` is optional. It requires `hdd-sample-best-window.wav` and `hdd-sample-best-window-events.json` in `.runtime/local_refs/`. Those local reference files are excluded from Git. Neither the browser synth nor normal playback needs them.

## Send a useful change

Include the command or workload that demonstrates the problem, the drive and mount, and what changed. For an audio change, give the seed, before/after measurements and an audible cue. Keep private traces, machine paths and local reference recordings out of reports. Explain any change to a benchmark threshold or checked-in WAV. The pull request workflows exercise Python, backend transfers, Docker and desktop packaging. Interactive Windows desktop checks also run in the [nightly workflow](../.github/workflows/nightly-windows-desktop.yml).
