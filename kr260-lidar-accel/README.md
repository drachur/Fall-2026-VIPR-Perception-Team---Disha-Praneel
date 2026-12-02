# KR260 reusable LiDAR accelerator (Praneel)

| Path | What |
|---|---|
| `docs/adapter_contract.md` | The model-adaptation contract, both models side by side, known deviations, open items |
| `configs/adapters/*.yaml` | One adapter config per model (TransFuser 2022, InterFuser) |
| `golden/bev_raster.py` | Config-driven golden rasterizer: `reference` (numpy semantics) and `hw_fp32` (what HLS implements) |
| `tests/` | Bit-exactness tests against verbatim upstream preprocessing |
| `docs/support_matrix.md` | Stage → DPU / HLS / host plan and verification status |
| `manifest/run_manifest.yaml` | Shared versioned manifest (board, toolchain, commits, data, protocol) |
| `board/` | Read-only board inventory script and a serial-console command runner |
| `third_party/` | Pinned upstream clones (read-only reference) |
| `bench/` | Measurement harness: latency/power recorder, results table, CPU raster baseline (`docs/measurement_protocol.md`) |
| `tools/dump_reference.py` | Float reference tensors from the upstream models (`reference/`) |
| `tools/quantize_compile.py` | PTQ + DPU compile of the LiDAR subgraphs (`build/vai/`, `reports/compile/summary.md`) |
| `host/` | Host glue library (DPU int8 boundary, BEV LUT, fusion glue, InterFuser token mean) |

```bash
python3 -m pytest -q -p no:warnings tests
python3 board/serial_exec.py --script board/collect_board_info.sh > board/info.txt
```

## Status (2026-11-06)
- Golden rasterizer bit-exact with both upstream preprocessors (49 tests); HLS kernel C-sim byte-exact (16/16 cases on day 1; 36/36 with the int8 mode, also with FMA).
- DPU inspection done on generic K26 target: InterFuser LiDAR branch = 1 DPU subgraph; TransFuser has 21 SE sigmoids on CPU (see docs/support_matrix.md).
- Day 2: measurement harness, float reference dumper, quantize+compile dry run (InterFuser = 1 DPU subgraph;
  TransFuser grouped convs ≈ 4× DPU workload), host glue matched to upstream torch; raster kernel can write the DPU's int8 NHWC input
  directly (config v2, csim 36/36). 111 tests.
- Board (2026-11-06): SSH up; InterFuser LiDAR branch on the DPU bit-exact, 11.5 ms/frame end to end;
  TransFuser LiDAR branch bit-exact, 69.2 ms/frame (host optimization, C++ runner, grouped-conv split).
  Perception frames on the board: InterFuser 65.9 ms, TransFuser 150.7 ms (camera + LiDAR CNNs bit-exact on the DPU).
  Transformers on the A53 (fp32): InterFuser 0.95 s, TransFuser ~5 s per frame. See reports/board/system_latency_2026-11-12.md. See reports/board/.
- Next steps: board inventory → reproduce an official K26 DPU example → rerun inspector with the board's
  `arch.json` → Vitis HLS synth/cosim (`hls/run_hls.tcl`) → float reference tensors once weights arrive.

```bash
make -C hls csim                     # HLS kernel C simulation vs upstream outputs
./tools/run_inspector.sh             # Vitis AI 3.5 inspector (add --se-variant pool)
make -C hls lib && make -C host lib  # CPU builds used by bench/ and tests
tools/vai.sh if python tools/quantize_compile.py --model interfuser   # see HANDOFF.txt for the rest
```
