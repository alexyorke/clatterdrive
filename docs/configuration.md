[Documentation](README.md) / Configuration

# Configure a drive

Start with `uv run clatterdrive profiles`. Choose the mechanics with a drive preset and the way vibration reaches you with an acoustic preset. The filesystem setting changes the simulated pattern of directory, journal and data requests. It never reformats the host disk.

```sh
uv run clatterdrive doctor --backing-dir .runtime/archive --drive-profile archive_5900_internal --acoustic-profile drive_on_desk
uv run clatterdrive serve --host 127.0.0.1 --backing-dir .runtime/archive --drive-profile archive_5900_internal --acoustic-profile drive_on_desk
```

## Commands

| Command after `uv run clatterdrive` | Purpose |
| --- | --- |
| `profiles` | List supported drives, mounts, filesystems and frontends. Add `--json` for the catalog. |
| `doctor` | Check port availability, backing directory, audio and resolved configuration. Add the same options you plan to use with `serve`. `--json` includes individual checks and warnings. |
| `serve` | Start WebDAV. `--json-status` adds a machine-readable startup line. It can arrive before the simulated disk is up to speed. |
| `serve --help` | Print the flags supported by this checkout. |

With no subcommand, `uv run clatterdrive` starts the server. `uv run python -m clatterdrive` calls the same entry point. Run from the repository root when following the examples.

## Drive presets

| `--drive-profile` | RPM | Default mount | Try it for |
| --- | ---: | --- | --- |
| `desktop_7200_internal` | 7,200 | `mounted_in_case` | Baseline desktop workload |
| `archive_5900_internal` | 5,900 | `mounted_in_case` | A slower spindle |
| `enterprise_7200_bare` | 7,200 | `bare_drive_lab` | Busy queues and a more exposed drive |
| `wd_ultrastar_hc550` | 7,200 | `bare_drive_lab` | A large change in level between idle and seeking |
| `seagate_ironwolf_pro_16tb` | 7,200 | `mounted_in_case` | A NAS drive with a smaller change in level |
| `external_usb_enclosure` | 5,400 | `external_enclosure` | Bridge overhead and a damped shell |

A model name describes mechanical assumptions. The virtual volume size is set separately. Drive Lab and `tools.firmware_benchmark` use `bare_drive_lab` for every drive to keep the mount constant.

## Mounts and filesystems

| `--acoustic-profile` | What changes |
| --- | --- |
| `bare_drive_lab` | Exposed drive on soft spacers |
| `mounted_in_case` | Vibration coupled through a PC chassis |
| `drive_on_desk` | Additional response from a desk surface |
| `external_enclosure` | Extra damping from a consumer enclosure |

| `--filesystem-profile` | Simulated layout |
| --- | --- |
| `generic_journaled` | General journal and directory costs |
| `ntfs_like` | Denser metadata and larger directory records |
| `ext4_like` | Larger journal and compact directory entries |
| `apfs_like` | More copy-on-write metadata activity |

To change capacity or filesystem, choose **a new backing folder**. Loading an existing map with incompatible geometry or a different layout fails validation. The default state file for `.runtime/demo` is `.runtime/demo.clatterdrive-state.json`. Keep custom state paths outside the served tree.

## Flags and environment

Explicit flag values override the corresponding environment defaults. The switch flags turn their feature on or off in one direction. For example, `--ready` disables a cold start. Remove a previously exported variable to return to the default. Paths are relative to the server’s working directory unless absolute.

| Flag | Environment variable | Default or effect |
| --- | --- | --- |
| `--host` | `FAKE_HDD_HOST` | `127.0.0.1`. Keep anonymous WebDAV local. |
| `--port` | `FAKE_HDD_PORT` | `8080` |
| `--backing-dir` | `FAKE_HDD_BACKING_DIR` | `backing_storage`. Created if missing. |
| `--capacity-gb` | `FAKE_HDD_CAPACITY_GB` | `10`. Greater than 0 and at most 256. The simulator uses binary GiB internally. |
| `--state-path` | `FAKE_HDD_STATE_PATH` | JSON file beside the backing directory |
| `--filesystem-profile` | `FAKE_HDD_FILESYSTEM_PROFILE` | `generic_journaled` |
| `--drive-profile` | `FAKE_HDD_DRIVE_PROFILE` | `desktop_7200_internal` |
| `--acoustic-profile` | `FAKE_HDD_ACOUSTIC_PROFILE` | Drive’s default mount |
| `--audio` | `FAKE_HDD_AUDIO` | `live` or `off`. Recording works with either setting. |
| `--audio-device` | `FAKE_HDD_AUDIO_DEVICE` | PortAudio default output. Accepts an index or device name. |
| `--audio-tee-path` | `FAKE_HDD_AUDIO_TEE_PATH` | Optional WAV output. A new run replaces the file. |
| `--event-trace-path` | `FAKE_HDD_EVENT_TRACE_PATH` | Optional JSON export on shutdown |
| `--trace-events` | `FAKE_HDD_TRACE_EVENTS` | `off`. Print compact event lines to standard error when enabled. |
| `--ready` | `FAKE_HDD_COLD_START` | Cold start defaults to `on`. The flag sets it to `off`. |
| `--sync-power-on` | `FAKE_HDD_ASYNC_POWER_ON` | Background power-on defaults to `on`. The flag sets it to `off`. |

Use `on` or `off` for boolean variables. Audio uses `live` or `off`. For a device list, run `uv run python -m sounddevice`.

[Configuration source](../clatterdrive/config.py) · [Profile definitions](../clatterdrive/profiles.py) · [Mount a volume](usage.md#mount-the-drive)
