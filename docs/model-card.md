# FloodLens development model

Compact four-channel U-Net trained from scratch. Inputs are aligned pre-event VV/VH and post-event VV/VH patches; output is per-pixel flood probability. This model targets water inundation, not debris, casualties, structural damage, or road passability.

## Data and splits

6,000 downloaded real Kuro Siwo GRD patches, 224x224 pixels, from train shard 00000. Train: 5,296 patches across 15 event identifiers. Validation: 398 patches from event 497 and 306 from event 518. Official test data has not been used. Event identifiers separate these development splits; cross-shard grouping, regional generalization, and independent Himalayan validation remain outstanding.

Land and permanent water are negative targets; label 2 is flood. MLU metadata nodata (3), invalid-mask pixels, and nonfinite radar pixels are excluded. Source SHA-256 is saved in the cache and new checkpoint. No imagery or labels are fabricated.

## Experiments

| Method | Validation IoU | F1 | Event 497 IoU | Event 518 IoU |
|---|---:|---:|---:|---:|
| Training-calibrated VH heuristic | 65.6% | 79.2% | 68.9% | 54.5% |
| Raw-normalized U-Net, one epoch | 67.0% | 80.2% | 71.1% | 55.6% |
| dB U-Net, best checkpoint (epoch 4 of 5) | 70.1% | 82.4% | 75.9% | 55.0% |

The improved model uses fixed clipping [-35,5] dB, scaling to [0,1], event-balanced random sampling with replacement, and shared rotations/flips. AdamW learning rate 0.0003, batch size 8, seed 42. Checkpoint selection minimizes validation loss. Validation threshold is fixed at 0.5. Epoch 5 decreased IoU to 65.4%; the retained epoch 4 checkpoint is `runs/db-balanced-01/best.pt`.

The aggregate improvement comes from event 497. Event 518 is slightly worse than the first model; do not claim uniform improvement. Training preprocessing, sampling, augmentation, and duration changed together, so effects are not isolated. Repeated validation-guided development means these are development scores, not unbiased final test results.

## Known limitations and next steps

Verify alignment/orbit and radiometric consistency for any newly acquired raw imagery. Compare per-event error patterns, investigate false positives on event 518, and test on a reserved geographically distinct evaluation set. Mountain layover/shadows are not explicitly masked. Fixed clipping may suppress extreme radar values. The training shard is not a complete benchmark. No uncertainty calibration or operational safety validation has been performed.

## Attribution

Bountos et al. (2024), Kuro Siwo, NeurIPS 37, 38105–38121. Dataset: https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset (CC BY 4.0 per dataset card). Preprocessing source: https://github.com/Orion-AI-Lab/KuroSiwo/blob/main/configs/grd_preprocessing.xml . Contains modified Copernicus Sentinel observations; use actual acquisition-year attribution when publishing outputs. The cache and model weights are not committed to Git.
