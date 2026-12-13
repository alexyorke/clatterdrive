# ClatterDrive

**Hear a hard drive at work, even on an SSD.** ClatterDrive gives an ordinary folder the timing and sound of a mechanical disk. Open it over WebDAV, copy a file and hear the arm move. The same simulated controller schedules the reads and writes and drives the audio. Every sound is synthesized.

**[Listen in your browser](https://alexyorke.github.io/clatterdrive/)** · [Compare two drives](https://alexyorke.github.io/clatterdrive/audio/lab/) · [Build a click loop](https://alexyorke.github.io/clatterdrive/mh-thrash-lab.html) · [Generate a command](https://alexyorke.github.io/clatterdrive/start.html)

<a href="https://alexyorke.github.io/clatterdrive/"><img src="docs/drive.svg" width="425" alt="An open drive with the platter and voice coil labeled. Open the sound library."></a>

## Try it without installing anything

| Experiment | What to listen for |
| --- | --- |
| [Spin up and park](docs/audio/spinup-idle-park.wav) · 16.5 s | The rising motor pitch settles into a hum. A short burst of activity ends with a distinct parking click. |
| [Drive Lab](https://alexyorke.github.io/clatterdrive/audio/lab/) · about 8 s per drive | Random seeks start at 2 s. At 6.5 s the arm returns to the outside for a long read. Pause and step through the changes in coil current. |
| [Four file workloads](https://alexyorke.github.io/clatterdrive/audio/workloads/) | Compare one 4 MiB write with 96 small files. Listen for how often the drive returns to the journal. |
| [Seek synth](https://alexyorke.github.io/clatterdrive/mh-thrash-lab.html) | Change the rhythm and the ringing of the drive body, then save a WAV and the settings. This browser experiment isolates the clicks. |

For offline playback, open [docs/index.html](docs/index.html) in a browser from a checkout or an extracted desktop package. Keep the `docs` folder intact. The library plays renders of the simulator. The synth generates its own audio in JavaScript.

## Make your first recording

Use [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/) in PowerShell or a terminal. The project requires Python 3.12 or newer. On Debian and Ubuntu, install `libportaudio2` if PortAudio is missing.

```sh
git clone https://github.com/alexyorke/clatterdrive.git
cd clatterdrive
uv sync --locked
uv run python -m tools.firmware_benchmark --profile seagate_ironwolf_pro_16tb --seed 719 --wav drive.wav --trace drive.json
```

Open `drive.wav`. This runs without a server or speakers. In `drive.json`, find the first event with a `media_lba`. It starts just after 2 seconds. The terminal reports about **4 dB** between idle and seeking for this preset. [Change one variable at a time](docs/experiments.md) to explore the other five models.

## Use it as a local drive

> [!IMPORTANT]
> Use a fresh folder and disposable files. WebDAV clients can change or delete real files. Access is anonymous. Keep the server on `127.0.0.1` and run only one instance per folder. ClatterDrive is an experiment, unsuitable for important storage or hardware diagnosis.

In the project folder, start the server. If you already have a desktop build, [start from the launcher](docs/usage.md#desktop-apps) instead.

```sh
uv run clatterdrive doctor
uv run clatterdrive serve --host 127.0.0.1 --backing-dir .runtime/demo
```

In a **second terminal** in the same folder, send a file, then read it back. Use `curl.exe` in Windows PowerShell. The first request can wait while the disk spins up.

```sh
curl -fsS -T README.md http://127.0.0.1:8080/demo.md
curl -fsS http://127.0.0.1:8080/demo.md
```

The second command prints this README. Repeating the upload replaces `demo.md`. Accessing the backing folder directly bypasses the simulation. Stop the server with **Ctrl+C** after disconnecting any mounted clients.

- **No sound device?** Add `--audio off --audio-tee-path .runtime/session.wav --event-trace-path .runtime/events.json` to the server command. Wait for a clean shutdown before opening the files.
- **Prefer a file manager?** [Connect Explorer, Finder or davfs2](docs/usage.md#mount-the-drive).
- **Want a different sound?** Try `--drive-profile archive_5900_internal --acoustic-profile drive_on_desk`. [See all settings](docs/configuration.md).

## How close is it to a drive?

At 7,200 RPM one turn takes 8.33 ms. A cache hit can avoid movement entirely. On a miss, a simulated servo accelerates and brakes the arm, waits for the sector and transfers the data. Changes in torque excite the arm, cover and mounting surface.

The controller models firmware behavior in Python. It runs no vendor ROM. The audio code distinguishes [physical-state, plausible-model and artistic-calibration](clatterdrive/audio/physics.py) terms. The [calibration report](docs/firmware.md) compares changes in level with published values. It cannot predict absolute loudness, the exact sound of a particular drive or the performance of a real storage system.

## Keep exploring

| I want to… | Start here |
| --- | --- |
| Mount a folder, use Docker or troubleshoot | [Using ClatterDrive](docs/usage.md) |
| Look up flags, defaults, presets and environment variables | [Configuration](docs/configuration.md) |
| Run controlled comparisons and read an event trace | [Experiments](docs/experiments.md) |
| Understand scheduling, cache, motion and sound | [Firmware and physics](docs/firmware.md) · [Real-time playback](docs/realtime-audio.md) |
| Build desktop apps, contribute or update the site | [Development](docs/development.md) · [macOS testing](docs/macos-vm.md) |
| Find technical reviews and known limitations | [Documentation index](docs/README.md) |
