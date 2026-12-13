[Documentation](README.md) / Experiments

# Experiments you can repeat

For the first two experiments, use the browser or open `docs/index.html` locally. For the rest, [set up the repository](usage.md#start-from-source) first. Each command writes its outputs in the current directory unless you give it another path. Use new filenames to keep earlier runs.

## Follow one seek

1. Open [Drive Lab](https://alexyorke.github.io/clatterdrive/audio/lab/). Play the Ultrastar and listen through the transition at 2 seconds.
2. Choose **Inspect first seek**. The top chart shows arm position over the full clip. The lower chart magnifies the 100 ms around the cursor. Use **+1 ms** to follow the current as it reverses to brake the arm.
3. Switch to IronWolf. Both clips start from the outer edge, with the same first target block. Compare the servo times. Select **Long read** and watch how the surface changes even while the arm stays near the edge.

A seek positions the head. A rotational wait gives the target sector time to arrive. Only then does the transfer begin. A complete revolution takes `60,000 / RPM` milliseconds.

## Build a click loop

Open the [seek synth](https://alexyorke.github.io/clatterdrive/mh-thrash-lab.html). It uses a separate browser model for exploring the sound of the actuator. It runs without a server or audio input.

- Start with **Sparse**, press play and raise **Dense Gap**. That sets the interval inside a burst. **Mid Gap** and **Reset Gap** separate bursts.
- Choose **Hollow**. Under **Low frequencies**, shorten **Body 1 T60** from 90 ms to 20 ms. The note should die out sooner. T60 describes the time it takes the amplitude to fall by 60 dB.
- Turn off **Auto-render** to adjust several controls together. Choose **Render loop**, then save the WAV and JSON. The settings describe this browser synth. The Python server uses [different profiles](configuration.md#drive-presets).

The generator repeats the same random sequence so you can hear the effect of a change. It scales the loop for playback. Use this experiment for rhythm and timbre comparisons.

## Compare two drives

The benchmark requires no WebDAV mount. Both runs use seed 719, the bare mount, four seconds of random reads and a sequential 192 MiB read.

```sh
uv run python -m tools.firmware_benchmark --profile wd_ultrastar_hc550 --seed 719 --wav wd.wav --trace wd.json
uv run python -m tools.firmware_benchmark --profile seagate_ironwolf_pro_16tb --seed 719 --wav sg.wav --trace sg.json
```

| Readout | Ultrastar | IronWolf | Meaning |
| --- | ---: | ---: | --- |
| `seek_minus_idle_db_a` | 15.85 | 4.03 | A-weighted increase within each render, in dB |
| `stream_MB_s` | 237.97 | 261.64 | Simulated sequential rate in decimal MB/s |
| `revolution_ms` | 8.33 | 8.33 | One turn at 7,200 RPM |

These are example results for the simulator. The models have different dwell times between requests. A seed repeats the address sequence, while the number of completed requests can differ. Each WAV uses its own gain. Comparing peaks across WAVs won’t tell you which drive would be loudest in a room.

For a second run change just `--seed` to `113`. To compare spindle speeds, try `archive_5900_internal` or `external_usb_enclosure`. The [command builder](https://alexyorke.github.io/clatterdrive/start.html) generates filenames that include the seed.

## Make a shareable Drive Lab

Change the seed to generate a different sequence of seeks. This command renders both drives and replays each event trace through the diagnostic renderer. It checks the result against the WAV before packaging the arm and coil signals.

```sh
uv run python -m tools.generate_drive_lab --seed 42
```

Open `.runtime/drive-lab/index.html` in a browser. You can share just that HTML file. It contains the player, both WAVs, the two event downloads and the graphs. Links to the rest of the site go online. The individual WAV and JSON files also remain next to the page. To preserve a run, choose a fresh folder with `--output-dir .runtime/another-lab`. Use seed 719 to reproduce the published comparison.

## Read a trace

Open the [Ultrastar trace](audio/lab/Ultrastar-events.json) or use the following short script in the directory containing `wd.json`. Save it as `inspect_drive.py` and run `uv run python inspect_drive.py`.

```python
import json
from pathlib import Path

trace = json.loads(Path("wd.json").read_text(encoding="utf-8"))
print("Dropped events", trace["dropped_events"])
event = next(e for e in trace["events"] if e["media_lba"] is not None)
print("First block", event["media_lba"])
print("Servo time in ms", event["transfer_delay_ms"] - event["rotation_ms"])
print("First byte in seconds", event["emitted_at"] + event["transfer_delay_ms"] / 1000)
```

Expect block `37097082`, about 9.96 ms of positioning and the first transfer around 2.015 s. A single command can cross tracks and produce several events. `emitted_at` already includes each pass’s offset. Avoid adding `command_offset_ms` a second time.

The live server’s recorder keeps up to 20,000 events and drops older ones when full. Check `dropped_events` before interpreting a trace. Live timestamps use the runtime clock. Subtract the first event time for a relative timeline. The benchmark uses a clock starting at zero.

## Compare file workloads

Open [Workloads](https://alexyorke.github.io/clatterdrive/audio/workloads/). The four examples use the default desktop drive in a PC case. The published small-file run generated 155 events, including 141 metadata or journal events. The single 4 MiB write generated eight, including four metadata events. Event counts can vary with writeback batching.

```sh
uv run python -m tools.capture_workload_audio --output-dir .runtime/my-clips
```

Open `.runtime/my-clips/index.html`. Each recording comes with an event list and a metrics file. The renderer spaces host commands apart for listening. Use the firmware benchmark for simulated transfer rates.

To design a workload, edit one function in [capture_workload_audio.py](../tools/capture_workload_audio.py). For example, change `range(96)` in `_small_file_metadata_storm` to `range(192)`. Run the command again with `--output-dir .runtime/twice-as-many` and compare the metadata counts. Use a dedicated scratch directory for `--runtime-dir` because the generator recreates its scenario subfolders.

## Change only the mount

[Record a WebDAV session](usage.md#record-a-session) with `--acoustic-profile mounted_in_case`. Repeat the same uploads on a fresh volume with `--acoustic-profile drive_on_desk`. Use separate recording and trace names. Listen for a change in the body of the click while checking that the event lists describe comparable work. Client caches and live scheduling make this comparison less controlled than an offline render.

[Physics and source measurements](firmware.md) · [Playback performance](realtime-audio.md) · [Developer guide](development.md)
