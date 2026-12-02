| case | DPU ops | CPU ops | DPU↔CPU edges | CPU op types |
|---|---|---|---|---|
| if_lidar_branch | 54 | 2 | 1 | permute×1, mean×1 |
| tf_fusion_glue_s1 | 2 | 1 | 2 | resize×1 |
| tf_lidar_backbone_2ch | 238 | 84 | 84 | permute×21, mean×21, reshape×21, sigmoid×21 |
| tf_lidar_backbone_2ch__se_pool | 259 | 21 | 42 | sigmoid×21 |
| tf_lidar_backbone_2ch__se_pool_hsig | 280 | 0 | 0 | — |
| tf_lidar_backbone_3ch | 238 | 84 | 84 | permute×21, mean×21, reshape×21, sigmoid×21 |
| tf_stage1 | 25 | 8 | 8 | permute×2, mean×2, reshape×2, sigmoid×2 |
| tf_stage1__se_pool | 27 | 2 | 4 | sigmoid×2 |
| tf_stage1__se_pool_hsig | 29 | 0 | 0 | — |
| tf_stage2 | 56 | 20 | 20 | permute×5, mean×5, reshape×5, sigmoid×5 |
| tf_stage3 | 144 | 52 | 52 | permute×13, mean×13, reshape×13, sigmoid×13 |
| tf_stage4 | 12 | 4 | 4 | permute×1, mean×1, reshape×1, sigmoid×1 |
| tf_stage4__se_pool | 13 | 1 | 2 | sigmoid×1 |
| tf_stage4__se_pool_hsig | 14 | 0 | 0 | — |
