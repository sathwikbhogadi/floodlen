# FloodLens

Flood mapping from real Sentinel radar observations, with infrastructure exposure and road-access analysis planned next.

![FloodLens prediction for the Nepal case study, with predicted flood patches in orange and excluded areas in gray](docs/nepal-flood-preview.png)

*Nepal case study from Sentinel-1 scenes acquired August 24 and September 5, 2026. Orange shows areas classified as flooded in the preview, blue shows the model probability scale, and gray shows areas excluded from the preview. The full-resolution prediction covers 1.43 km² at a threshold of 0.50. Independent optical validation is pending. [Case-study details](docs/case-study.md).*

## Current status

The research pipeline uses 6,000 audited Kuro Siwo patches, event-disjoint development splits, and a compact U-Net. It includes prediction exports, review galleries, per-event evaluation, a radar baseline, and a local experiment dashboard. The Nepal case study ran end to end and produced georeferenced flood GeoTIFFs from the processed SNAP pair. Raw Sentinel processing for arbitrary areas and dates, independent test evaluation, and infrastructure analysis remain open.

## Setup (PowerShell, Python 3.11+)

From the project directory, the automated setup installs pinned PyTorch 2.9.1 CUDA 12.6 from the official wheel index, installs project dependencies, verifies CUDA, and runs checks:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -ListData
```

This applies execution policy only to that PowerShell process. It does not alter system settings. Downloads require internet access and PyTorch needs several GB of disk space. The optional `-ListData` prints available official shard filenames without downloading imagery. Environment diagnostics are also available with `python scripts/doctor.py`.

Manual setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[download,dev]"
```

Install a CUDA-enabled PyTorch build using the command appropriate for your system from https://pytorch.org/get-started/locally/ . Then verify `python -c "import torch; print(torch.cuda.is_available())"`. The starting configuration targets an RTX 4050 with 6 GB VRAM; reduce batch size if necessary.

## Acquire and inspect real data

```powershell
python scripts/download_data.py --list
python scripts/download_data.py --file train_GRD/ACTUAL_SHARD_NAME.tar
python -m floodlens.audit data/kuro/train_GRD/ACTUAL_SHARD_NAME.tar --output data/audit.json
```

Replace `ACTUAL_SHARD_NAME.tar` with a returned filename. The downloader never downloads the entire dataset implicitly. Inspect `metadata_examples` to identify the actual event field; its name is deliberately not guessed. Re-run the audit with `--event-field FIELD_NAME` to enumerate events. Verify acquisition metadata and radiometric units before training. Bands are read as distributed; normalization is learned only from valid training pixels, with no unverified linear-to-dB conversion.

## Event manifest and training

Create `data/manifest.json`, a JSON list with `archive`, `event`, and `split` fields for each audited archive/event pair. Paths are relative to the manifest. Mixed-event shards can appear in multiple rows: the reader filters records by their metadata event identifier and scans each shard once per split. Assign different verified events to `train`, `val`, and `test`. Do not use the official test events for training or validation. Keep Himalayan evaluation events separate from development.

```powershell
python -m floodlens.train data/manifest.json --event-field FIELD_NAME --epochs 20 --batch-size 4
python -m pytest -q
```

The initial local manifest uses downloaded training-shard events 497 and 518 for validation (704 patches), with the remaining 15 events for training (5,296 patches). This is a development split of one shard, not the full published benchmark or a Himalayan generalization result. Metadata field `actid` identifies these events. Complete event grouping and regional holdouts must be revisited as more shards and event metadata are acquired.

For a short GPU integration check, add `--smoke --epochs 1 --output runs/smoke-NEW`. This uses only 32 training patches for normalization and four batches per split. Its metrics are diagnostic only, not model quality evidence. Never reuse smoke normalization or checkpoints as the final model.

Input order: pre-event VV, pre-event VH, post-event VV, post-event VH. Labels: 0 land, 1 permanent water, 2 flood. Only label 2 is a positive flood target. Invalid pixels and nonfinite radar values are excluded from loss and metrics. The second pre-event image and DEM are not used in this first model. Validation uses a fixed 0.5 threshold; undefined ratios are reported as null. Test records are excluded from training and model selection.

The downloaded v2 archive also contains label 3, declared as nodata by the MLU label-product metadata. These pixels are excluded even when the separate validity mask equals 1. Unknown labels without a matching metadata nodata declaration still cause an error.

Outputs in `runs/unet`: normalization and run configuration, per-epoch metrics, and best validation-loss checkpoint. Use a fresh output directory for each experiment. Training streams archives in order; shuffled sampling and augmentation are future improvements. All patches in a batch must have matching spatial dimensions.

## Inspect real held-out predictions

After a full training run produces `best.pt`:

```powershell
.\.venv\Scripts\python.exe -m floodlens.predict runs/baseline-01/best.pt data/manifest.json --split val --limit 8 --output runs/predictions-01
```

The exporter writes compressed NumPy arrays with the four radar channels, predicted probabilities, predicted flood, true flood, and valid-pixel mask. Invalid probabilities are NaN. `index.json` records event identifiers and patch-level confusion counts. It rejects smoke checkpoints and training-event overlap. These are patch-local arrays, not georeferenced maps; the first eight patches are a diagnostic subset, not the full validation result or independent test evaluation.

Render the real arrays into a self-contained local HTML gallery and PNG contact sheet:

```powershell
python -m floodlens.review runs/predictions-01
```

Open `runs/predictions-01/review.html` in a browser. Review observations are recorded in `docs/first-review.md`.

## Per-event evaluation

```powershell
python -m floodlens.evaluate runs/baseline-01/best.pt data/manifest.json --output runs/evaluation-01.json
```

This scans the full selected validation split and reports confusion counts, IoU, precision, recall, and F1 for each event and in aggregate. It also reports mean event IoU, giving each event equal weight. A fixed untuned radar heuristic predicts flood where both VV and VH drop by more than half their training-channel standard deviations. This comparison is intentionally simple; it is not a calibrated radar detector, and beating it does not establish superiority over published methods. Baseline and U-Net use the same valid pixels. Training-event overlap is rejected.

## Re-score saved predictions without PyTorch

Prediction exports keep the per-pixel probabilities, so a finished export can be re-scored at any threshold with no checkpoint, model or GPU:

```powershell
python -m floodlens.rescore runs/predictions-01 --threshold 0.5 --sweep 0.3 0.4 0.5 0.6 0.7 --output runs/rescore-01.json
```

It recomputes confusion counts plus per-event and aggregate IoU, precision, recall and F1 from the saved arrays, reporting undefined ratios as null. `--sweep` shows how sensitive a score is to the threshold without retraining. An export made with `--limit` is a diagnostic subset, not a full-split or independent-test result, and the report records that. `index_check` compares the recomputed counts with the exporter's own counts, which agree only when scoring at the export threshold. Exports without probability arrays are rejected with guidance to re-export.

## Data and attribution

- Official dataset and field specification: https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset
- Upstream code and preprocessing: https://github.com/Orion-AI-Lab/KuroSiwo
- Bountos et al. (2024), *Kuro Siwo: 33 billion m² under the water. A global multi-temporal satellite dataset for rapid flood mapping*, NeurIPS 37, 38105–38121. Dataset card declares CC BY 4.0; upstream code licensing is separate. Preserve source attribution when redistributing derived data.
- Sentinel-derived outputs must credit Copernicus with the actual acquisition years. Future OSM outputs must credit OpenStreetMap contributors and respect ODbL. Add the prescribed WorldDEM attribution when DEM data is used.

Official damage maps are evaluation references only. Pre-event OSM snapshots must precede the selected event. Event details and the proposed reference activation still need independent verification.

## Faster training and local dashboard

The upstream preprocessing graph explicitly sets `outputImageScaleInDb=false` and outputs sigma bands: https://github.com/Orion-AI-Lab/KuroSiwo/blob/main/configs/grd_preprocessing.xml . The second experiment converts linear values with `10*log10`, clips to fixed [-35, 5] dB, and scales to [0, 1]. These bounds are engineering choices. The real dataset cache retains validity masks and source archive SHA-256. It consumes about 5.4 GB in addition to the downloaded archive.

```powershell
python -m floodlens.cache data/audit.json
python -m floodlens.baseline data/manifest.json
python -m floodlens.train_cached data/manifest.json --epochs 5 --batch-size 8
python -m floodlens.dashboard
```

Open http://127.0.0.1:8080 . The dashboard reads real saved metrics and refreshes every 10 seconds. The cached trainer uses random event-balanced sampling with replacement and aligned rotations/flips. Its checkpoint includes the preprocessing mode, and prediction code applies that same mode. All selected patches still come from real downloaded observations. Compare experiments cautiously: preprocessing, sampling, augmentation, and epoch count change together, so this is not an isolated ablation study.

The calibrated baseline searches 20 VH darkness/change threshold combinations on 128 seeded training patches only. It reaches 65.6% aggregate validation IoU. The first U-Net reaches 67.0%. Both are development results from the same single training shard, not independent-test claims.

## Case-study data discovery

The official EU page confirms the 26 August 2026 Nepal event and references EMSR927: https://eu-space.europa.eu/components/earth-observation-copernicus/image-of-the-day/copernicus-emergency-management-service-maps-flood-damages-northern-nepal . Reference maps remain evaluation-only.

```powershell
.\.venv\Scripts\python.exe -m floodlens.discover --bbox 85.05 27.8 85.5 28.35 --date 2026-08-26
```

This queries the official public CDSE STAC catalogue for a preliminary corridor bounding box and +/-24-day window. The extent must be reviewed before final case-study selection. It saves actual product metadata and groups candidates by platform, orbit, direction, instrument mode, and polarizations where available. Missing orbit metadata is flagged rather than guessed. No raw imagery is downloaded. Common spatial coverage and geometry still need verification before selecting image pairs. API documentation: https://documentation.dataspace.copernicus.eu/APIs/STAC.html .

Rank actual 12-day same-track candidates and download the selected products with local account prompts:

```powershell
python -m floodlens.plan_pair data/case-study/sentinel-catalog.json
python -m floodlens.download_pair data/case-study/pair-plan.json
```

The current candidate pair is 24 August / 5 September 2026, descending orbit 19. Processing details and case-study results: [case study](docs/case-study.md). Download requires a free Copernicus Data Space account. Do not send credentials in chat. 

Both products have since been processed with ESA SNAP (Microwave Toolbox): `before-sigma0.dim` and `after-sigma0.dim` in `data/case-study/processed` hold terrain-corrected sigma0 on one shared 4510x6158 grid at 10 m in EPSG:32645, plus elevation, local incidence angle and layover/shadow bands. The sigma0 bands are big-endian float32, as their ENVI headers declare.

Run tiled inference over that pair. It applies the checkpoint's recorded preprocessing, uses 224 px tiles with 50% overlap, and excludes non-finite or non-positive sigma0 and any layover/shadow pixel from either date:

```powershell
python -m floodlens.case_study --dry-run
python -m floodlens.case_study
```

The completed GPU run wrote `flood-probability.tif` (NaN where excluded), `flood-mask.tif` (255 where excluded), a PNG preview, and a JSON provenance report to `runs/case-study-01`. At threshold 0.50, the model marked 14,272 pixels (1.4272 km²) as flooded. An independent calculation verified that SNAP applied the embedded calibration tables correctly within a sample window. Independent flood-map validation is pending. The dry run checks inputs, grid, masks, and the tile plan.

## Research limitations

This is a research prototype. Flood segmentation does not establish debris extent, structural damage, fatalities, or road passability. Mountain radar shadows, layover, acquisition geometry, and label uncertainty need explicit evaluation. Satellite revisit times prevent minute-scale early warning. No synthetic imagery or fabricated results are included.
