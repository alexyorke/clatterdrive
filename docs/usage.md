[Documentation](README.md) / Using ClatterDrive

# Run a local drive

ClatterDrive exposes a folder through WebDAV. A client sends ordinary file requests to a local HTTP address. The simulator adds mechanical delays and sound while the host filesystem stores the bytes.

**Use disposable data.** Every client that can reach the server can change files without signing in. Keep the listener on loopback, pick an empty folder and keep downloads, traces and other private files outside it. Avoid links to other folders. Use one server per volume.

## Start from source

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). From a new terminal, run the following once. Skip the first two lines if you already have the repository open.

```sh
git clone https://github.com/alexyorke/clatterdrive.git
cd clatterdrive
uv sync --locked
```

From the repository root, check the environment and run a disposable volume. `doctor` checks the configured port, so run it before starting the server.

```sh
uv run clatterdrive doctor --backing-dir .runtime/demo
uv run clatterdrive serve --host 127.0.0.1 --port 8080 --backing-dir .runtime/demo
```

The server prints `http://127.0.0.1:8080`. Audio begins with the motor winding up. The server can accept requests before the drive finishes starting. For an immediate start add `--ready`. For a silent server add `--audio off`.

## Desktop apps

If you have a packaged build, choose a fresh backing folder, leave the port at 8080, pick an audio output and start the backend. The launcher shows the URL, mount commands and logs. Check the displayed port before copying any commands below.

- **Windows x64** — Extract the complete portable ZIP to a writable folder. Run `Start ClatterDrive.cmd`. It defaults to `sample-backing` next to the app. Keep the `backend` folder beside the launcher.
- **macOS** — Choose the arm64 DMG for Apple silicon or x64 for Intel. Open the disk image and copy ClatterDrive to Applications. Open a trusted build. If macOS blocks an unsigned build, use the source setup above.
- **Linux** — Use the source commands or [headless Docker](#docker).

Need to make the packages? See [desktop builds](development.md#desktop-builds).

## Verify one upload

Open a second terminal at the repository root. If you only have the desktop app, run the example from a folder containing a disposable text file named `README.md`. The server stores a copy named `demo.md`. This example replaces any existing copy with that name.

**Windows PowerShell**

```powershell
curl.exe -fsS -T README.md http://127.0.0.1:8080/demo.md
curl.exe -fsS http://127.0.0.1:8080/demo.md
```

**macOS or Linux**

```sh
curl -fsS -T README.md http://127.0.0.1:8080/demo.md
curl -fsS http://127.0.0.1:8080/demo.md
```

A successful upload can be silent in the terminal. The download prints the contents. A repeat read can hit a cache and produce little sound. A client may also buffer writes until it closes the file.

## Mount the drive

Mounting is optional. Use the same URL and port as the server. Copy files **through the mount** to hear activity. Disconnect the mount before stopping the server.

### Windows Explorer

Choose an unused letter. This example uses X. Run the first line to connect, then open X in Explorer. Run the second line only when finished.

```powershell
net use X: \\127.0.0.1@8080\DavWWWRoot /persistent:no
net use X: /delete
```

Windows mapping depends on the WebClient service. Check `Get-Service WebClient` if available. If the service is missing, disabled or blocked by policy, use curl. A successful curl transfer isolates the problem to the client or mount.

### macOS Finder

In Finder, choose **Go → Connect to Server**, enter `http://127.0.0.1:8080/` and connect as a guest if prompted. Eject the volume in Finder when finished. For a terminal mount, use an empty mount point.

```sh
mkdir -p "$HOME/mnt/clatterdrive"
mount_webdav http://127.0.0.1:8080/ "$HOME/mnt/clatterdrive"
```

After closing any files, leave the mounted directory and run `umount "$HOME/mnt/clatterdrive"`.

### Linux or WSL with davfs2

Install `davfs2` using your distribution’s package manager. Verify the curl example **from that Linux environment**. Loopback reachability between Windows and WSL varies. Running the server in the same environment avoids forwarding the port.

Use a separate client configuration. Disabling locks here avoids a lock request for a file that does not exist yet. Immediate uploads make the timing easier to hear.

```sh
mkdir -p "$HOME/mnt/clatterdrive" "$HOME/.davfs2"
printf 'use_locks 0\ndelay_upload 0\n' > "$HOME/.davfs2/clatterdrive.conf"
sudo mount -t davfs http://127.0.0.1:8080/ "$HOME/mnt/clatterdrive" -o "uid=$(id -u),gid=$(id -g),file_mode=0644,dir_mode=0755,conf=$HOME/.davfs2/clatterdrive.conf"
```

Press Enter at the anonymous username and password prompts. Wait for uploads to complete, then run `sudo umount "$HOME/mnt/clatterdrive"`.

## Record a session

With the first server stopped, run this from the project folder. Copy a few small files over WebDAV, then a larger one. Disconnect the client and press Ctrl+C once.

```sh
uv run clatterdrive serve --host 127.0.0.1 --backing-dir .runtime/demo --audio off --audio-tee-path .runtime/session.wav --event-trace-path .runtime/events.json
```

Once the process exits, open `.runtime/session.wav` and [read the event trace](experiments.md#read-a-trace). Change `off` to `live` to hear playback during recording. Copy the results elsewhere before running again. A new recording overwrites the previous output, and continuous WAV capture consumes disk space.

## Stop and restart

1. Finish writes and disconnect file clients.
2. Click **Stop** in the launcher or press Ctrl+C in the server terminal. Wait for shutdown so queued writes, the WAV and the trace finish.
3. Keep the backing folder with its allocation file, for example `.runtime/demo` and `.runtime/demo.clatterdrive-state.json`. Restart with the same capacity and filesystem profile. Use a different folder to start fresh.

The JSON sidecar stores simulated layout. File contents live in the folder. Neither replaces the other. There is no single crash-safe transaction across both. WebDAV locks last only for the server session. Direct edits to the backing folder bypass the drive and can leave the simulated layout stale.

## Docker

For headless use, run these commands from the checkout. The first run creates two named volumes for the real files and the simulator state. The port mapping limits host access to loopback.

```sh
docker build -t clatterdrive .
docker run --rm --name clatterdrive-demo -p 127.0.0.1:8080:8080 -v clatterdrive-files:/data -v clatterdrive-runtime:/runtime -e FAKE_HDD_STATE_PATH=/runtime/volume.json -e FAKE_HDD_AUDIO=off clatterdrive
```

Try the same curl upload. Stop from another terminal with `docker stop -t 30 clatterdrive-demo`. The container exits and the volumes persist.

The [Compose file](../compose.yaml) also mounts `/data` and `/runtime`. Its default port mapping publishes on all host interfaces. For a loopback-only run in PowerShell, set `$env:FAKE_HDD_PUBLISHED_PORT = "127.0.0.1:8080"` before `docker compose up --build`. In a POSIX shell use `FAKE_HDD_PUBLISHED_PORT=127.0.0.1:8080 docker compose up --build`. Compose fixes the desktop and case profiles. Its default sidecar is outside both mounts, so use the named-volume example for persistent simulation state. Stop Compose with `docker compose down`.

For live audio, native execution is simplest. Container audio needs an existing reachable PulseAudio or compatible PipeWire endpoint, `PULSE_SERVER` and `FAKE_HDD_AUDIO=live`. A headless WAV works without that bridge.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `uv` cannot find the project | Change to the folder containing `pyproject.toml`. On Windows, `.\scripts\bootstrap.ps1 -PythonOnly` can rebuild the local environment. |
| Port unavailable | Stop other instances. Try `--port 8090` and update every URL and mount command. |
| First upload takes several seconds | Wait for spin-up or restart with `--ready`. Test with curl first to separate simulator delays from client behavior. |
| `405` on `MKCOL` | The collection may already exist. Try a new directory name. |
| No audio | Check `uv run clatterdrive doctor` with the server stopped. Run `uv run python -m sounddevice` for available device indices. Use `--audio-device 3` only if 3 is your output, or try WAV capture. |
| Clicks or gaps during continuous playback | Compare an offline render and [check callback health](realtime-audio.md). |
| State, geometry or profile mismatch | Restore the matching settings and sidecar. For another experiment, use a new backing folder and separate state path. |
| Files appear with no activity | Check that the upload went through WebDAV. A cache hit may also skip mechanical work. |

[Configuration](configuration.md) · [More experiments](experiments.md) · [Back to the project](../README.md)
