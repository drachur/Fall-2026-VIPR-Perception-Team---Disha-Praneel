# Trained InterFuser on the KR260 DPU (2026-11-19)

Weights: interfuser.pth.tar (sha256 39548dcf...; MORL mirror, epoch 34), loaded strictly into the
upstream interfuser_baseline. Built with tools/interfuser_trained_build.py; all DPU results are bit-exact
against the Vitis AI quantizer simulation. Error figures compare the int8 subgraph output (1x1 projection,
256 channels) with the FP32 model on inputs NOT used for calibration.

## Inputs, as interfuser_agent.py builds them
- LiDAR: tick() rasterizes every tick but stores the BEV only on even steps (prev_lidar), so the model sees
  one half-sweep per pair of ticks. Near-empty back-half ticks (~10 occupied cells vs ~5,000) are skipped.
- Cameras: front 224x224 (resize 341x256, center crop), left/right 128x128 (resize 195x146, center crop),
  center 128x128 (center crop of the 800x600 front image, no resize), ImageNet normalization.
- Data: Disha's recordings (TransFuser rig). LiDAR mounts are identical. Cameras are approximated from the
  960x480 / fov 120 images by a center crop 640x480 (~98 deg) resized to 800x600 (front) / 400x300 (sides).
  Calibration and evaluation for the cameras come from different runs (see below).

## Final builds (board fingerprint 0x0101000016010407)
| Subgraph | xmodel | sha256 | input fp | DPU p50 | rel L2 vs FP32 (held-out) | worst cosine |
|---|---|---|---|---|---|---|
| LiDAR (resnet18d + proj) | build/interfuser_trained/if_lidar/compiled/if_lidar.xmodel | 8c2a0e9c... | 5 | 6.8 ms | 7.6 % median, 7.9 % max | 0.997 |
| Front camera 224 (resnet50d + proj) | build/interfuser_trained_video_ft/if_rgb224/compiled/if_rgb224.xmodel | 92b49ba6... | 5 | 16.6 ms | 17.6 % median, 23.8 % p95 | 0.951 |
| Side/center camera 128 (same weights) | build/interfuser_trained_video_ft/if_rgb128/compiled/if_rgb128.xmodel | 9f4c4180... | 5 | 8.0 ms | 17.4 % median, 22.2 % p95 | 0.948 |
DPU time per frame: 6.8 + 16.6 + 3 x 8.0 = 47.4 ms (plus the raster on the A53).

## LiDAR branch, end to end on the board
board/run_dpu_interfuser.py with the trained xmodel, raw recorded XYZI in: raster kernel (C on the A53,
int8 NHWC at fix point 5) -> DPU -> host global token. 4 frames: raster int8 exact vs float2fix(upstream
BEV), DPU 0 LSB vs quantizer sim, cosine vs FP32 >= 0.9969, global token rel L2 3.6-4.5 %.
300 frames: 10.27 ms p50 (raster 3.0, DPU 6.9, token 0.25), 6.23 W active, 19.8 mJ/frame above idle.
Calibration: 20 dense ticks of the 40-tick Town05 recording; held-out: 10 dense ticks of the separate
camera capture (same spawn point, different recording). The raster kernel's C simulation now covers
fix point 5 (52/52 cases).

## Camera branch: what it took
All configs scored on the same 60 frames sampled across the board run's full-route front video
(TransFuser-diagnostic-pair-dusqg9/board/front-camera.mp4); none of them was used for calibration.
| Config | 128 (center view) median / p95 / worst cos | 224 (front) median / p95 / worst cos |
|---|---|---|
| single scene (one 1-s capture), plain calibration | 27.8 % / 34.4 % / 0.925 | 26.4 % / 41.2 % / 0.903 |
| single scene, fast finetune (AdaQuant) | 23.2 % / 26.8 % / 0.937 | 22.1 % / 28.7 % / 0.936 |
| varied scenes (reference-run video), plain | 23.1 % / 28.4 % / 0.928 | 24.1 % / 34.0 % / 0.929 |
| **varied scenes + fast finetune (final)** | **17.4 % / 22.2 % / 0.948** | **17.6 % / 23.8 % / 0.951** |
- Fast finetuning on the single scene looked like 22 -> 12 % on held-out frames of that same scene, but
  only 26 -> 22 % on route-wide frames: it overfit to the scene. Varied calibration data fixes most of that.
- Calibration for the final builds: 48 frames sampled across the reference run's video (+ the capture's
  left/right views for the 128 build); evaluation: the board run's video (a different drive).
- The 128 build's own held-out set (60 inputs incl. capture side views): 15.9 % median, 22.2 % max.
- Finetuning does not change the DPU program's speed (8.0 / 16.6 ms, bit-exact).

## Corrected InterFuser system numbers (random weights, same day)
Left/right cameras are 128x128 (earlier reports used 224). Perception frame 52.3 ms sequential / 48.6 ms
overlapped; transformer + heads 827 ms fp32 / 638 ms int8 (A53, 4 threads, 151 encoder tokens);
pipelined fully on the board 1.19 fps. See the correction box in system_latency_2026-11-12.md.

## Caveats
- Camera inputs approximate InterFuser's rig from TransFuser-rig images (crop + resize); video frames are
  MPEG-4 compressed. Real InterFuser-rig frames would make the camera numbers solid.
- Camera error is measured at the projected tokens; its effect on driving needs the closed-loop trial.
- The Vitis AI quantizer rounds its input tensor in place; saved _input vectors are on the int8 grid
  (harmless for the board checks).

Records: results/runs/20261119T175804667580Z_* (LiDAR), 20261119T184516409823Z_interfuser_dpu_frontend_cpp
(LiDAR end to end), 20261119T195435685944Z_* and 20261119T195445033964Z_* (final camera builds);
build/interfuser_trained/robustness_boardvideo.json (comparison table).
