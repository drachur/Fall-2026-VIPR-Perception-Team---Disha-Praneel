# BEV raster kernel in Vitis HLS 2022.1 (2026-11-20)

Tool: Vitis HLS 2022.1 (/tools/Xilinx/Vitis_HLS/2022.1), part xck26-sfvc784-2LV-c, 300 MHz target
(3.333 ns), flow_target vitis. 2022.1 matches AMD's KR260 DPU reference flow. Project: build/hls_2022.1/
(run_all.tcl = csim + csynth + cosim + export; run_cosim.tcl = the same without csim). Logs: hls_run*.log.gz (run 1: depth too small; run 2: testbench segfault; hls_run.log.gz: final).

## Results
| Step | Result |
|---|---|
| C simulation (Vitis HLS compiler) | 52/52 cases byte-exact vs upstream (both models, u8 and int8 fp 4-7) |
| Synthesis timing | estimated 3.239 ns, Fmax ~309 MHz (HLS estimate; Vivado place-and-route not run) |
| Resources | 68 BRAM18 (23 %), 30 DSP (2 %), 10.6 k FF (4 %), 15.7 k LUT (13 %), 0 URAM |
| RTL co-simulation (xsim, Verilog) | PASS, 4/4 dense cases byte-exact (69,600 points each: TransFuser u8 and int8 fp 6, InterFuser u8 and int8 fp 5) |
| Export | bev_raster_prj/sol_k26/impl/export.xo, sha256 9035a143731211ada031a95dd017c95ac9caea5bee463b4db94b8001ac95da19 |

## Loop pipelining
| Loop | Purpose | Achieved II | Cycles |
|---|---|---|---|
| header (line 51) | 26 config words | 1 | 29 |
| edges (line 80) | x/y bin edges | 2 (two reads per iteration on gmem1) | 588 |
| clear (line 90) | 2 x 65,536 histogram cells | 1 | 65,538 |
| accumulate (line 101) | one point per iteration | **3, not 1** | ~3 x n_points |
| write out (line 129) | H x W x C output bytes | 1 | H*W*C (+79) |

The accumulate loop reads x, y and z of each point as three separate 32-bit reads on the one gmem0
port, so the bus allows only one point every 3 cycles. The histogram read-modify-write forwarding is
not the limit. Fix (not done; it changes the kernel interface and the host glue): a 128-bit point port
(one xyzi point per beat; both models use stride 4), or a burst-read stage that widens into a stream.

## Kernel time per frame at 300 MHz (69,600 points, the dense test size)

MEASURED in co-simulation: 1,014,181 cycles (TransFuser, 3.38 ms) to 1,107,813 cycles (InterFuser,
3.69 ms). That is NOT faster than the same C code on the A53 (3.0 ms). The schedule estimate below
assumed one bus beat per access; the AXI traffic is the real limit (in the co-simulation AXI memory
model; real DDR latency on the KR260 may differ, so confirm on hardware):
- output writes do not burst ("missed bursts" in the synthesis log): from the TransFuser/InterFuser
  difference (+93.6 k cycles for +19.4 k output bytes) each output byte costs ~4.8 cycles;
- point reads burst only 3 words per point, not across points: ~4.6 cycles per point remain.
So the read-modify-write pipeline is correct but starved by the bus. Needed before the PL kernel pays
off: burst the output (assemble rows locally, write 64- or 128-bit beats) and widen the point reads.

Schedule-only estimate (one beat per access), the target after those fixes:
- TransFuser (2 x 256 x 256): 65.5 k clear + 208.8 k accumulate + 131.1 k write = ~405 k cycles = ~1.35 ms
- InterFuser (3 x 224 x 224): 65.5 k + 208.8 k + 150.5 k = ~425 k cycles = ~1.42 ms
- With the accumulate loop at II = 1: ~0.89 / ~0.95 ms.
For comparison, the same C code on the A53 takes 3.0 ms (InterFuser end-to-end run, 2026-11-19).

## Fixes made to get co-simulation running (C behaviour unchanged; csim and csim-fma still 52/52)
- hls/bev_raster.cpp: m_axi depth for pts raised 160000 -> 280000. The dense cases are 69,600 points x 4
  floats = 278,400; with the old depth the co-simulation wrapper truncated the input (0/4 cases).
  The depth only sizes co-simulation buffers, not the hardware.
- hls/tb_bev_raster.cpp: buffers padded to the depth pragmas (the wrapper copies `depth` elements
  through every pointer and segfaulted on exact-size buffers). The testbench now also fails a case if
  anything is written past the output tensor.

## Not done
- Vivado place-and-route (export_design -flow impl) for real timing and resources.
- Integration with the DPU in a Vivado block design / new bitstream; host driver for the kernel.
- Burst/wide AXI accesses (the step above), then the II = 1 accumulate loop; re-run cosim for latency.
- hls/run_hls.tcl still cosims all 52 cases (slow); build/hls_2022.1/run_all.tcl uses the 4 dense cases.
