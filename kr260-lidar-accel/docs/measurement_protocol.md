# Measurement protocol (bench/)

Every latency or power number in a report must come from a run recorded by `bench/recorder.py`.
The harness is stdlib-only Python, so it runs unchanged on the KR260 (Ubuntu 22.04, python3).

## What one run produces

`results/runs/<run_id>/`

| File | Content |
|---|---|
| `manifest.yaml` | Byte copy of `manifest/run_manifest.yaml` at run time (sha256 also in the results row) |
| `env.json` | hostname, uname, python, device-tree model, CPU governor/freq, third_party commits, argv |
| `latency.csv` | One row per frame (`e2e`) and per stage: monotonic start/end ns, duration µs, warmup flag |
| `power.csv` | Raw power samples (monotonic ns, watts) for the whole run, idle phase included |
| `summary.json` | Stats per stage and end-to-end, power/energy, boundaries copied from the manifest |

The run also appends one row to `results/results.csv`. The columns are fixed (`RESULT_COLUMNS`), and
appending to a file with a different header is refused.

## Definitions

- **Frame**: one `with rec.frame()` block, from point cloud available to output available, at the
  boundary named in `measurement_protocol.latency_boundary`.
- **Warmup frames** are recorded in `latency.csv` but excluded from all statistics.
- **Latency stats**: mean, sample std, min, max, p50/p90/p99 (linear interpolation, as numpy).
  FPS = batch / mean end-to-end latency. This is a sequential pipeline, not overlapped throughput.
- **Power**: background thread, default 50 Hz, on the same monotonic clock as the latency timer.
  - `idle_w`: mean over an idle capture (`idle_s`) taken before warmup.
  - `active_w`: mean over the measured window (first measured frame start → last measured frame end).
- **Energy per frame**: the trapezoidal integral of power over the measured window, divided by the
  number of measured frames. **Dynamic energy per frame** subtracts `idle_w × window`.
- **Power source** is stored in every row: `hwmon:<name>` (on-board rail monitor), `cmd:<shell>` or
  `file:<path>` (external meter bridge), or `none`. An on-SOM rail sensor does not measure the 12 V
  barrel jack, so which boundary was used must be named in `measurement_protocol.power_boundary`.
  On the board, `python3 -m bench.power` lists the available sensors.

## Official vs. exploratory runs

`--official` runs refuse to start until the manifest's board fields (OS image, kernel, firmware,
overlay, DPU arch.json, DPU fingerprint, VART/XIR version, power mode) and the measurement_protocol
fields (warmup/measured frames, latency/power boundary) are filled. They must also use exactly the
manifest's warmup/measured counts and batch size. Every other run is recorded with `official = 0`,
and reports must not mix the two.

## Commands

```bash
make -C hls lib                                   # CPU build of the raster kernel
python3 -m bench.power                            # list power sensors (hwmon)
python3 -m bench.bench_raster_cpu --model interfuser --pipeline upstream_numpy --points 30000
python3 -m bench.bench_raster_cpu --model interfuser --pipeline c_kernel --points 30000 \
    --power hwmon:<name> --idle-s 5
python3 -m bench.results_table --model interfuser
```

`--points` stays a placeholder until the real CARLA LiDAR points per tick are confirmed (open item
for Disha). It is written into each run's notes.

## Adding a new pipeline

Wrap each stage you want timed in `rec.stage("<name>")`, and keep stage names stable across
backends (`raster`, `to_float`, `dpu_lidar`, `cpu_se_gate`, `host_transformer`, ...). This keeps the
`stage_p50_ms` column comparable between CPU, HLS and DPU runs.
