# ClatterDrive

> [!WARNING]
> `ClatterDrive` is a novelty project for entertainment purposes. Contributions are welcome, but this is not a serious or trustworthy HDD simulator, and it should not be treated as accurate for storage, acoustics, or performance work.

`ClatterDrive` makes a normal directory feel and sound more like a mechanical hard drive.

- It exposes a directory over WebDAV.
- It injects HDD-like latency into reads, writes, metadata churn, standby/wake, and write-back behavior.
- It synthesizes drive noise procedurally from the same runtime events.
- It does **not** use prerecorded HDD sound effects.

The [firmware and physics notes](docs/firmware.md) explain the scheduling,
read-ahead, recovery, spindle and sampled voice-coil models. They include
manual references, [calibration results](docs/firmware-results.json) and
the differences between modeled behavior and real hardware. The controller
is an open behavioral implementation. It runs no proprietary firmware.

To hear a single drive idle, perform random seeks, then stream a 192 MiB read,
run the following command. It writes a WAV and a matching controller trace.

```powershell
uv run python -m tools.firmware_benchmark --profile seagate_ironwolf_pro_16tb --seed 719 --wav drive.wav --trace drive.json
```

## Audio Demo

- [Open Drive Lab](docs/audio/lab/index.html) to compare the Ultrastar and IronWolf models with synchronized arm position and voice-coil current.
- [Listen in the browser](https://alexyorke.github.io/clatterdrive/)
- [Open the local listening page](docs/index.html) or [compare four file workloads](docs/audio/workloads/index.html).

Listen for the change in pitch as the spindle accelerates, the paired
clicks as the arm accelerates and brakes, and the sharper stop when the
arm parks. The metadata demo uses timed requests to the same drive model
as WebDAV. The seven-second standby demo compresses the power cycle.

Checked-in sample renders:

| Scenario | Why it sounds different | File |
| --- | --- | --- |
| Spin-up, idle, park | Desk-coupled startup/body with a final park transient | [spinup-idle-park.wav](samples/spinup-idle-park.wav) |
| Idle, standby, wake | Quieter state change, then wake-up and renewed activity | [idle-standby-wake.wav](samples/idle-standby-wake.wav) |
| Metadata storm | Brighter, busier short/medium seeks on a barer mounting profile | [metadata-storm.wav](samples/metadata-storm.wav) |

## Quick Start

On Windows, install Python 3.12+ and [`uv`](https://docs.astral.sh/uv/), then use the repo scripts. They handle stale local virtual environments and keep uv cache/temp paths repo-local when this machine's global uv state is unusable.

```powershell
scripts\bootstrap.ps1 -PythonOnly
uv run python main.py
```

After bootstrap, any of these start the backend:

```powershell
uv run python -m clatterdrive
uv run clatterdrive
```

The explicit backend commands are:

```powershell
uv run clatterdrive serve
uv run clatterdrive profiles --json
uv run clatterdrive doctor --json
```

Capacity, filesystem layout, and persistent simulated allocation state can be selected on the command line:

```powershell
uv run clatterdrive serve --capacity-gb 40 --filesystem-profile ntfs_like
uv run clatterdrive serve --state-path C:\path\to\volume-state.json
```

Supported simulated capacities are greater than zero and up to 256 GB. Unless `--state-path` is supplied, state is stored atomically beside the backing directory as `<backing-directory>.clatterdrive-state.json`; the sidecar is outside the served WebDAV tree.

Default URL:

- `http://127.0.0.1:8080`

## Windows App

The Windows-first desktop path is a native WPF launcher plus a packaged Python backend. It is not Tkinter, Electron, or a browser shell.

Preferred portable zip:

```powershell
scripts\package-windows.ps1
```

Unzip `.runtime\package\ClatterDrive-windows-x64.zip`, then double-click `Start ClatterDrive.cmd`. No installer is required. The portable start command keeps the default backing folder inside `sample-backing` next to the app.

Local developer build without creating the zip:

```powershell
scripts\build-windows.ps1
```

Optional MSI installer:

```powershell
scripts\build-installer.ps1
```

The packaged launcher lets a non-developer choose the backing folder, volume capacity, filesystem and drive/acoustic profiles, persistent-state path, port, audio mode/device, start/stop the backend, open the WebDAV URL, copy the `net use` command, copy the unmount command, and inspect logs.

Installer E2E intentionally refuses to run on an unmarked local host because it installs and uninstalls the app. Run it in GitHub Actions, or inside a disposable Windows VM with `CLATTERDRIVE_INSTALLER_E2E_VM=1`:

```powershell
scripts\test-installer.ps1 -IncludeUiE2E -IncludeMappedDrive
```

## macOS App

The macOS desktop path is a native SwiftUI launcher plus a packaged Python backend. Build and package it on macOS, not from Windows or Linux:

```bash
bash scripts/build-macos.sh
bash scripts/package-macos.sh
```

The release artifacts are architecture-specific DMGs:

- `ClatterDrive-macos-arm64.dmg`
- `ClatterDrive-macos-x64.dmg`

Run macOS checks on a Mac or on GitHub-hosted macOS runners:

```bash
bash scripts/test-macos.sh
bash scripts/test-macos-e2e.sh --include-mount
bash scripts/test-macos-e2e.sh --packaged --from-dmg --include-mount
```

For an on-demand macOS build server, run the manually triggerable `macOS App CI` workflow in GitHub Actions. It uses GitHub-hosted macOS runners to build and test both architecture-specific DMGs, then exposes them as workflow artifacts without requiring a release tag.

The macOS launcher copies `mount_webdav` and unmount commands instead of auto-mounting. Signing and notarization are conditional in release builds when Apple Developer ID secrets are configured; otherwise DMGs are unsigned internal builds.

See [docs/macos-vm.md](docs/macos-vm.md) for the VM decision. Short version: use GitHub-hosted macOS first; a local macOS VM is only appropriate on Apple hardware.

On an Apple Silicon Mac, the repeatable local VM path is:

```bash
bash scripts/test-macos-tart.sh
```

## Using It

The simulator serves `backing_storage/` by default. Use the WebDAV URL, not the backing directory directly, or you will bypass the latency/audio path.

Windows options:

- open `http://127.0.0.1:8080/` in Explorer as a network location
- upload/download with `curl.exe`
- map it as a WebDAV drive, for example `net use X: \\127.0.0.1@8080\DavWWWRoot /persistent:no`

Windows `curl.exe` example:

```powershell
$demoName = "demo-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
$uploadPath = Join-Path $env:TEMP "clatterdrive-upload.bin"
$downloadPath = Join-Path $env:TEMP "clatterdrive-download.bin"

"hello from clatterdrive" | Set-Content -Path $uploadPath -Encoding ascii

curl.exe -X MKCOL "http://127.0.0.1:8080/$demoName/"
curl.exe -T $uploadPath "http://127.0.0.1:8080/$demoName/file.bin"
curl.exe "http://127.0.0.1:8080/$demoName/file.bin" --output $downloadPath
```

Notes:

- `MKCOL` only works for a directory that does not already exist. If you reuse a name like `demo/`, `405 Method Not Allowed` is expected.
- The `C:\path\to\...` strings were placeholders; replace them with real paths, or use the temp-file example above as-is.
- `curl.exe --output` will fail if the parent directory does not exist.

WSL option:

- use `davfs2` and disable client-side locks for this server

Verified in WSL 2 (Ubuntu 22.04) on this machine:

```bash
sudo apt-get update
sudo apt-get install -y davfs2
mkdir -p ~/.davfs2 ~/mnt/clatterdrive
cat > ~/.davfs2/clatterdrive.conf <<'EOF'
use_locks 0
delay_upload 0
EOF
sudo mount -t davfs http://127.0.0.1:8080/ ~/mnt/clatterdrive -o uid=$(id -u),gid=$(id -g),file_mode=0644,dir_mode=0755,conf=$HOME/.davfs2/clatterdrive.conf
echo "hello from wsl davfs" > /tmp/clatterdrive-src.txt
cp /tmp/clatterdrive-src.txt ~/mnt/clatterdrive/wsl-copy-test.txt
cat ~/mnt/clatterdrive/wsl-copy-test.txt
cmp -s /tmp/clatterdrive-src.txt ~/mnt/clatterdrive/wsl-copy-test.txt && echo matches=true
```

WSL notes:

- `davfs2` will prompt for a username and password; press Enter for both because the local server is anonymous.
- `use_locks 0` is currently required for `davfs2` writes against this server. Without it, `davfs2` tries to lock a not-yet-created path and uploads fail with `Input/output error`.

macOS options:

- Finder: `Go -> Connect to Server...` and enter `http://127.0.0.1:8080/`
- Terminal with the built-in WebDAV client:

```bash
mkdir -p ~/mnt/clatterdrive
mount_webdav http://127.0.0.1:8080/ ~/mnt/clatterdrive
cp /path/to/local-file ~/mnt/clatterdrive/
cat ~/mnt/clatterdrive/local-file
```

macOS note:

- the macOS E2E script verifies the standard built-in `mount_webdav` path on GitHub-hosted macOS runners; this Windows host cannot execute it locally.

If live audio is enabled, directory creation and listing, uploads, downloads, overwrites, deletes, fragmented reads, and wake-from-standby activity all feed the audio model.

## Useful Environment Variables

- `FAKE_HDD_HOST`: bind to a different interface
- `FAKE_HDD_PORT`: use a different port
- `FAKE_HDD_BACKING_DIR`: use a different backing directory
- `FAKE_HDD_AUDIO=off`: disable live audio
- `FAKE_HDD_AUDIO_DEVICE`: pick an explicit output device index/name for PortAudio
- `FAKE_HDD_AUDIO_TEE_PATH`: record rendered output to a WAV, even when live audio is off
- `FAKE_HDD_EVENT_TRACE_PATH`: export a structured storage-event JSON trace on shutdown
- `FAKE_HDD_TRACE_EVENTS=on`: print compact event debug lines to stderr
- `FAKE_HDD_COLD_START=off`: start already ready
- `FAKE_HDD_ASYNC_POWER_ON=off`: disable background startup sequencing
- `FAKE_HDD_DRIVE_PROFILE`: choose a drive preset
- `FAKE_HDD_ACOUSTIC_PROFILE`: choose an installation/acoustic preset
- `FAKE_HDD_CAPACITY_GB`: choose the simulated volume capacity, up to 256 GB
- `FAKE_HDD_FILESYSTEM_PROFILE`: choose the simulated metadata layout
- `FAKE_HDD_STATE_PATH`: override the persistent allocation-state sidecar path

Current drive presets:

- `desktop_7200_internal`
- `archive_5900_internal`
- `enterprise_7200_bare`
- `wd_ultrastar_hc550`
- `seagate_ironwolf_pro_16tb`
- `external_usb_enclosure`

Current acoustic presets:

- `bare_drive_lab`
- `mounted_in_case`
- `external_enclosure`
- `drive_on_desk`

Current filesystem presets:

- `generic_journaled`
- `ntfs_like`
- `ext4_like`
- `apfs_like`

Example:

```powershell
$env:FAKE_HDD_DRIVE_PROFILE = "archive_5900_internal"
$env:FAKE_HDD_ACOUSTIC_PROFILE = "drive_on_desk"
uv run python main.py
```

## Docker

Docker is mainly for the headless WebDAV/latency path. Native host execution is better for live audio.

```powershell
docker compose up --build
```

Or:

```powershell
docker build -t clatterdrive .
docker run --rm -p 8080:8080 -e FAKE_HDD_AUDIO=off -v "${PWD}/backing_storage:/data" clatterdrive
```

Audible container output needs an explicit host-audio bridge; Docker does not expose your speakers automatically. The supported path is a host PulseAudio/PipeWire server that the container can reach via `PULSE_SERVER`.

Example:

```powershell
$env:FAKE_HDD_AUDIO = "live"
$env:PULSE_SERVER = "host.docker.internal"
docker compose up --build
```

If your host audio server requires a specific PortAudio device, also set:

```powershell
$env:FAKE_HDD_AUDIO_DEVICE = "0"
```

If you do not already have a PulseAudio/PipeWire network endpoint on the host, use the native host run instead of Docker for audible playback.

Headless Docker smoke test for WebDAV plus rendered audio artifacts:

```powershell
uv run python -m tools.docker_webdav_audio_smoke
```

This writes temporary artifacts under `.runtime/docker-e2e/`, uploads and downloads through WebDAV, then verifies both the event trace and tee WAV are nonempty.
It also exercises large transfer, many-small-file, fragmented, and large-directory-listing workloads.

## Real-time playback

For playback deadline measurements, run `uv run python -m tools.audio_realtime_benchmark`.
Add `--live --seconds 30` to test the actual output device (this plays sound).
Stop other simulator instances first. See [real-time audio notes](docs/realtime-audio.md)
for the optimized renderer, buffering tradeoff, and validation scope.

## Repo Layout

- [clatterdrive](clatterdrive): packaged application code
- [tools](tools): repo-local generators, profilers, trace exporters, audits, and fitting utilities
- [samples](samples): checked-in demo WAVs
- [docs](docs): GitHub Pages demo assets plus the internal MH tuning lab
- [tests](tests): test suite

Key files:

- [main.py](main.py): thin startup entrypoint
- [clatterdrive/app.py](clatterdrive/app.py): server startup and wiring
- [clatterdrive/webdav/provider.py](clatterdrive/webdav/provider.py): WebDAV interception layer
- [clatterdrive/block_frontend.py](clatterdrive/block_frontend.py): raw block-I/O extension API for future WinFsp, FUSE, NBD, or driver adapters
- [clatterdrive/hdd/latency.py](clatterdrive/hdd/latency.py): HDD timing and power-state model
- [clatterdrive/fs/persistence.py](clatterdrive/fs/persistence.py): validated, atomic simulated-volume state persistence
- [clatterdrive/hardware_priors.py](clatterdrive/hardware_priors.py): source-backed hardware priors and bounded calibration helpers
- [clatterdrive/audio/core.py](clatterdrive/audio/core.py): audio plant and render logic
- [clatterdrive/audio/calibration.py](clatterdrive/audio/calibration.py): per-drive audio calibration provenance and reference-bucket mapping
- [clatterdrive/audio/physics.py](clatterdrive/audio/physics.py): labeled physical-state, plausible-model, and artistic-calibration audio primitives
- [clatterdrive/audio/engine.py](clatterdrive/audio/engine.py): runtime audio shell

## Development

One-command local PR gate:

```powershell
scripts\ci.ps1
```

Backend-only quick gate:

```powershell
scripts\ci.ps1 -PythonOnly -SkipE2E
```

Optional desktop and mapped-drive E2E additions:

```powershell
scripts\ci.ps1 -IncludeUiE2E -IncludeMappedDrive
```

Individual checks:

```powershell
scripts\bootstrap.ps1
scripts\lint.ps1
scripts\test.ps1
scripts\test-e2e.ps1
scripts\test-ui.ps1
```

macOS checks:

```bash
bash scripts/bootstrap-macos.sh
bash scripts/test-macos.sh
bash scripts/test-macos-e2e.sh --include-mount
```

Release-package E2E:

```powershell
scripts\test-release.ps1 -IncludeUiE2E -IncludeMappedDrive
```

Double-click/Command Prompt wrappers are available beside each PowerShell script, for example:

```cmd
scripts\ci.cmd
```

CI runs the same scripts on GitHub Actions. The normal PR workflows cover Linux/Windows Python lint/type/unit tests, backend E2E, WPF launcher build/tests, PyInstaller packaging, packaged smoke, macOS SwiftUI launcher tests, macOS DMG packaging, `mount_webdav` E2E, and Docker smoke.

The nightly/release desktop workflow is for checks that need real Windows desktop and WebClient behavior: extracted-package launcher FlaUI, bundled-backend start/stop, `net use`, mapped-drive write/read/delete, and clean shutdown. That runner can be a small Windows 11 VM or a physical Windows machine. Windows Docker containers are fine for backend/headless smoke, but they are not an accurate replacement for WPF UI automation or WebClient mapped-drive behavior because they do not provide the same interactive desktop and shell integration.

Regenerate the public sample clips:

```powershell
uv run python -m tools.generate_readme_demo_samples
```

Audio traces and audits:

```powershell
uv run python -m tools.trace_audio_scenarios
uv run python -m tools.audit_audio_stack
uv run python -m tools.audio_physics_benchmark
```

The normal Python test gate also runs the matched enterprise-startup benchmark. It fails on absolute onset, spin-up timing, spectral-centroid, low-frequency balance, or modulation bounds; it does not rely only on comparison with an older generated render.

Internal calibration tooling:

```powershell
uv run python -m tools.fit_mh_reference
uv run python -m tools.calibrate_ironwolf_physics
```

Notes:

- `tools.fit_mh_reference` is internal calibration tooling for the MH thrash lab, not part of the normal runtime path.
- It requires a local reference bundle under `.runtime/local_refs/` that is intentionally not tracked in git.
- `tools.calibrate_ironwolf_physics` fits the Seagate IronWolf Pro 16TB source-backed hardware prior and writes its report under `.runtime/`.

## Limits

See [mechanics and reliability review](docs/realism-reliability-notes.md) for
the physical sources, updated sound assumptions, and persistence guarantees.
The [runtime physics audit](docs/physics-audit.md) records source coverage,
additional corrections, and the remaining measurement-dependent approximations.

- This is not a real block device or kernel filesystem.
- A tested raw block adapter API now shares the same latency and NCQ model, but no privileged WinFsp, FUSE, NBD, or kernel integration is bundled.
- Out-of-band edits to the backing tree are only partially reconciled.
- WebDAV locks are in-memory and exist to satisfy clients like the Windows WebClient; they are not persisted across restart.
- The simulated allocation map and filesystem metadata survive clean restarts through the JSON sidecar. They are not a crash-consistent replica of the host filesystem.
- Zoned transfer rates, platter/head geometry, rotational phase, seek-distance calibration, request ordering, and filesystem metadata profiles are modeled, but this is not a reference-grade HDD/acoustics model without per-unit measured drive constants and transfer functions.
- The audio model is explicitly labeled by tier: physical state covers runtime variables such as spindle phase/RPM and actuator position/velocity; physical model covers normalized mechanics, source routing, modal radiation, and gain staging; artistic calibration is kept as an audit tier for any future nonphysical exception.
