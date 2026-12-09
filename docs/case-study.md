# Real Nepal case-study acquisition

Catalog query returned 16 actual Sentinel-1D IW GRD COG products intersecting preliminary bbox [85.05, 27.8, 85.5, 28.35], within 24 days either side of 26 August 2026. Saved at `data/case-study/sentinel-catalog.json` (local, excluded from Git).

## Selected candidate pair

- Before: `S1D_IW_GRDH_1SDV_20260824T001844_20260824T001909_004260_007D5D_45FC_COG`
- After: `S1D_IW_GRDH_1SDV_20260905T001844_20260905T001909_004435_00837B_60FD_COG`
- Same Sentinel-1D platform, relative orbit 19, descending, IW, VV/VH.
- Acquisition separation approximately 12 days. Post-event image is 10 days after the event, so it may miss transient inundation and reflects later conditions.
- Common coverage includes all points in a 21x21 bbox sample grid. This is not an exact intersection or a raster-validity check.
- Combined catalog ZIP size: 2,522,526,946 bytes (about 2.52 GB).

Earlier post-event orbit-85 imagery exists, but the sampled common coverage is lower for this bounding box. Candidate ranking and complete original product metadata are saved in `data/case-study/pair-plan.json`.

## Download

Register or use an existing free Copernicus Data Space account: https://dataspace.copernicus.eu/ . Run locally:

```powershell
.\.venv\Scripts\python.exe -m floodlens.download_pair data/case-study/pair-plan.json
```

Add `--two-factor` if your account uses a one-time authentication code. Email/password are prompted in your terminal; password is hidden. Never put passwords or access tokens in chat, source code, or Git. Credentials and bearer tokens remain in process memory. Downloads use official product URLs, retain partial files for resume, verify expected byte size/ZIP format, and record a local SHA-256 for provenance. The local SHA-256 is not a comparison against an independently supplied reference SHA-256.

Authentication documentation: https://documentation.dataspace.copernicus.eu/APIs/Token.html . Product access: https://documentation.dataspace.copernicus.eu/APIs/OData.html .

## Processing gate

COG measurement metadata identifies uint16 raw amplitude, with no projected CRS. COG packaging does not make these calibrated or terrain-corrected inputs. They must not be passed directly to the trained model. Use current ESA SNAP with Microwave Toolbox and Sentinel-1D/COG reader support; GPT was not on the checked executable path during setup, but the graphs below were subsequently executed and their outputs are now in `data/case-study/processed`.

Required stages: reader compatibility verification, orbit correction, appropriate noise handling, radiometric calibration to linear sigma0, speckle handling consistent with training, terrain correction using Copernicus DEM, common spatial grid/alignment checks, and valid/shadow/layover treatment. The original training graph uses SRTM; the case-study pipeline must instead use the allowed Copernicus DEM and document that domain difference. Exact source metadata and processed raster geometry must be inspected before any damage or area numbers are generated.

## Prepared processing graphs

`python -m floodlens.prepare_snap` inspects the actual product annotations and generates before/after SNAP XML graphs. Both downloaded products report thermal noise correction not yet performed. Graphs request precise orbit correction (fail if unavailable), thermal/border noise removal, linear sigma0 calibration, Lee Sigma filtering, Copernicus 30m DEM terrain correction to a shared 10m UTM 45N grid, incidence/layover-shadow/DEM outputs, and final area cropping. Graph generation and SNAP execution both completed for this pair. The DIMAP outputs report `PRODUCT_TYPE` "Derived from (GRD)" and a complete byte-for-byte raster size, so they were not truncated.

Install the Windows 64-bit Sentinel Toolboxes package from https://step.esa.int/main/download/snap-download/ and include Microwave Toolbox. Then run, adjusting the executable path if installed elsewhere:

```powershell
.\.venv\Scripts\python.exe -m floodlens.prepare_snap --run --gpt "C:\Program Files\snap\bin\gpt.exe"
```

SNAP may download precise orbit files and DEM tiles. Processing is CPU/RAM intensive and separate from GPU model training. Processing the full source scenes before final cropping preserves context but increases runtime. After successful execution, inspect DIMAP bands, CRS, pixel alignment, nodata, and terrain-quality masks before tiled inference.

## Processed products

- `before-sigma0.dim`, `after-sigma0.dim`: 4510x6158 pixels, 10 m, EPSG:32645, shared upper-left pixel corner (307890, 3137530), with `Sigma0_VV`, `Sigma0_VH`, `elevation`, `localIncidenceAngle` and `layoverShadowMask` bands.
- Sigma0 is stored big-endian float32 (ENVI `byte order = 1`). Spot checks on the first rows give VV medians near 0.14 and VH medians near 0.02-0.03, which are plausible linear sigma0 values; interpreting the bytes as little-endian yields nonsense, so the declared order matters.
- SNAP emitted `The calibration LUT for this product could be incorrect and therefore the calibration result may not be reliable` for both COG products. The source manifests identify Sentinel-1 IPF 004.03 and COGifier 001.00; plausible sample magnitudes alone do not establish correct calibration. Treat the backscatter and downstream flood prediction as provisional until the COG LUT handling is checked against the corresponding native SAFE product or an independent calibration reference.
- The layover/shadow mask uses 1 for layover, 2 for shadow and 3 for both. These pixels are excluded rather than interpreted.
- Lee Sigma filtering and Copernicus DEM terrain correction are part of this graph, so this grid does not reproduce the Kuro Siwo training preprocessing (SRTM, upstream graph) exactly.

## Inference

```powershell
python -m floodlens.case_study --dry-run
python -m floodlens.case_study
```

`floodlens.case_study` opens the four sigma0 bands, verifies they share one grid, applies the checkpoint's recorded preprocessing and channel order (pre VV, pre VH, post VV, post VH), tiles 224 px windows with 50% overlap blended by raised-cosine weights, and writes `flood-probability.tif`, `flood-mask.tif` (255 = excluded), a PNG preview and `case-study-report.json` to `runs/case-study-01`. No reference geometry is read.

Both the dry run and end-to-end model run completed. The GPU run processed 2,160 tiles and wrote `flood-probability.tif`, `flood-mask.tif`, `flood-probability.png` and `case-study-report.json` under `runs/case-study-01`. At the checkpoint threshold of 0.5, 14,272 pixels were marked flooded, corresponding to 1.4272 km² at 10 m resolution. This is a provisional, unvalidated model prediction: SNAP warned that the calibration LUT on these COG products may be incorrect, and no reference flood map was compared, so no accuracy metric is available. The model's source domain and the Copernicus DEM/Lee Sigma processing differences remain limitations, and the post-event acquisition is 10 days after the selected event.

Reference activation EMSR927 is evaluation-only. No reference damage geometry is used for acquisition selection or inference.
