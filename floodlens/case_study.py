"""Tiled flood inference on SNAP-processed Sentinel-1 case-study products.

Reads the terrain-corrected sigma0 ENVI bands written by floodlens.prepare_snap,
applies the preprocessing stored in the checkpoint, runs the U-Net over
overlapping tiles, and writes georeferenced GeoTIFF outputs. No reference flood
map is available here, so no accuracy metric is computed.
"""
import argparse
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .preprocess import transform

TILE = 224
DTYPES = {1: 'u1', 2: 'i2', 3: 'i4', 4: 'f4', 5: 'f8', 12: 'u2'}
CHANNELS = ('pre VV', 'pre VH', 'post VV', 'post VH')
EPSG = 32645


@dataclass
class EnviBand:
    data: np.ndarray
    samples: int
    lines: int
    x_ul: float
    y_ul: float
    pixel_x: float
    pixel_y: float
    coordinate_system: str

    @property
    def shape(self):
        return self.lines, self.samples


def _header_fields(path):
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    if not lines or lines[0].strip().upper() != 'ENVI':
        raise ValueError(f'{path.name} is not an ENVI header')
    fields = {}
    for line in lines[1:]:
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        value = value.strip()
        if value.startswith('{') and value.endswith('}'):
            value = value[1:-1]
        fields[key.strip().lower()] = value.strip()
    return fields


def read_envi(path):
    """Open one SNAP/ENVI band as a memory map with its UTM georeferencing."""
    path = Path(path)
    header = path if path.suffix.lower() == '.hdr' else path.with_suffix('.hdr')
    image = header.with_suffix('.img')
    fields = _header_fields(header)
    if not image.is_file():
        raise FileNotFoundError(image)
    for name in ('samples', 'lines', 'data type'):
        if name not in fields:
            raise ValueError(f'{header.name} is missing "{name}"')
    samples, lines = int(fields['samples']), int(fields['lines'])
    if samples < 1 or lines < 1:
        raise ValueError(f'{header.name} has an empty raster')
    if int(fields.get('bands', '1')) != 1:
        raise ValueError(f'{header.name}: only single-band rasters are supported')
    if fields.get('interleave', 'bsq').lower() != 'bsq':
        raise ValueError(f'{header.name}: only BSQ interleave is supported')
    code = int(fields['data type'])
    if code not in DTYPES:
        raise ValueError(f'{header.name}: unsupported ENVI data type {code}')
    order = int(fields.get('byte order', '0'))
    if order not in (0, 1):
        raise ValueError(f'{header.name}: unexpected byte order {order}')
    # ENVI byte order 0 is little-endian, 1 is big-endian. SNAP writes 1.
    dtype = np.dtype(('<' if order == 0 else '>') + DTYPES[code])
    expected = samples * lines * dtype.itemsize
    actual = image.stat().st_size
    if actual != expected:
        raise ValueError(f'{image.name}: expected {expected} bytes for {samples}x{lines}, found {actual}')
    values = [part.strip() for part in fields.get('map info', '').split(',')]
    if len(values) < 8 or values[0].upper() != 'UTM':
        raise ValueError(f'{header.name}: a UTM "map info" entry is required')
    ref_x, ref_y, easting, northing, pixel_x, pixel_y = (float(v) for v in values[1:7])
    if pixel_x <= 0 or pixel_y <= 0:
        raise ValueError(f'{header.name}: pixel spacing must be positive')
    # The ENVI reference pixel is 1-based and marks a pixel centre.
    x_ul = easting - (ref_x - 0.5) * pixel_x
    y_ul = northing + (ref_y - 0.5) * pixel_y
    return EnviBand(np.memmap(image, dtype=dtype, mode='r', shape=(lines, samples)),
                    samples, lines, x_ul, y_ul, pixel_x, pixel_y,
                    fields.get('coordinate system string', ''))


def check_grid(before, after, tolerance=1e-6):
    """Reject bands that do not share one raster grid."""
    for name in ('samples', 'lines', 'pixel_x', 'pixel_y'):
        if getattr(before, name) != getattr(after, name):
            raise ValueError(f'Bands disagree on {name}: {getattr(before, name)} vs {getattr(after, name)}')
    for name, label in (('x_ul', 'upper-left easting'), ('y_ul', 'upper-left northing')):
        if abs(getattr(before, name) - getattr(after, name)) > tolerance:
            raise ValueError(f'Bands disagree on {label}: {getattr(before, name)} vs {getattr(after, name)}')


def tile_positions(size, tile=TILE, stride=TILE // 2):
    if tile < 1 or stride < 1:
        raise ValueError('Tile size and stride must be positive')
    if stride > tile:
        raise ValueError('Stride must not exceed the tile size, which would leave gaps')
    if size <= tile:
        return [0]
    last = size - tile
    positions = list(range(0, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


def blend_window(tile=TILE):
    """Separable raised-cosine weights; strictly positive, so every pixel is covered."""
    one_dimensional = np.hanning(tile + 2)[1:-1].astype(np.float32)
    return np.outer(one_dimensional, one_dimensional)


def prepare_tile(channels, ys, xs, mode, mean, std):
    """Apply checkpoint preprocessing to one tile, in training channel order."""
    tile = np.empty((len(channels), TILE, TILE), dtype=np.float32)
    for index, channel in enumerate(channels):
        values = transform(np.asarray(channel[ys:ys + TILE, xs:xs + TILE], dtype=np.float32), mode)
        tile[index] = (values - mean[index]) / std[index]
    return tile


def valid_pixels(channels, masks=()):
    """Usable pixels need finite positive sigma0 in both dates and no layover/shadow."""
    valid = np.ones(channels[0].shape, dtype=bool)
    for channel in channels:
        values = np.asarray(channel)
        valid &= np.isfinite(values) & (values > 0)
    for mask in masks:
        valid &= np.asarray(mask) == 0
    return valid


def write_geotiff(path, array, x_ul, y_ul, pixel_x, pixel_y, epsg=EPSG):
    """Write a single-band little-endian GeoTIFF with minimal projected geokeys."""
    array = np.ascontiguousarray(array)
    if array.ndim != 2:
        raise ValueError('GeoTIFF writer expects a 2D array')
    if array.dtype == np.float32:
        bits, sample_format, payload = 32, 3, array.astype('<f4', copy=False).tobytes()
    elif array.dtype == np.uint8:
        bits, sample_format, payload = 8, 1, array.tobytes()
    else:
        raise ValueError(f'Unsupported GeoTIFF dtype {array.dtype}')
    if len(payload) >= 2 ** 32:
        raise ValueError('Raster is too large for a single-strip TIFF')
    height, width = array.shape
    pixel_scale = struct.pack('<3d', pixel_x, pixel_y, 0.0)
    tiepoint = struct.pack('<6d', 0.0, 0.0, 0.0, x_ul, y_ul, 0.0)
    geokeys = (struct.pack('<4H', 1, 1, 0, 3)
               + struct.pack('<HHHH', 1024, 0, 1, 1)      # projected coordinate system
               + struct.pack('<HHHH', 1025, 0, 1, 1)      # PixelIsArea
               + struct.pack('<HHHH', 3072, 0, 1, epsg))  # projected CRS code
    # Tags must be written in ascending order; offsets are resolved below.
    layout = [
        (256, 4, 1, struct.pack('<I', width)),
        (257, 4, 1, struct.pack('<I', height)),
        (258, 3, 1, struct.pack('<H', bits)),
        (259, 3, 1, struct.pack('<H', 1)),               # uncompressed
        (262, 3, 1, struct.pack('<H', 1)),               # BlackIsZero
        (273, 4, 1, None),                               # strip offset, filled in
        (277, 3, 1, struct.pack('<H', 1)),
        (278, 4, 1, struct.pack('<I', height)),
        (279, 4, 1, struct.pack('<I', len(payload))),
        (339, 3, 1, struct.pack('<H', sample_format)),
        (33550, 12, 3, pixel_scale),
        (33922, 12, 6, tiepoint),
        (34735, 3, len(geokeys) // 2, geokeys),
    ]
    values_offset = 8 + 2 + 12 * len(layout) + 4
    data_offset = values_offset + sum(len(blob) + len(blob) % 2
                                      for *_, blob in layout if blob and len(blob) > 4)
    entries, values = bytearray(), bytearray()
    for tag, kind, count, blob in layout:
        if tag == 273:
            blob = struct.pack('<I', data_offset)
        if len(blob) <= 4:
            field = blob.ljust(4, b'\x00')
        else:
            field = struct.pack('<I', values_offset + len(values))
            values += blob + b'\x00' * (len(blob) % 2)
        entries += struct.pack('<HHI', tag, kind, count) + field
    out = bytearray(b'II') + struct.pack('<HI', 42, 8)
    out += struct.pack('<H', len(layout)) + entries + struct.pack('<I', 0) + values
    out += b'\x00' * (data_offset - len(out)) + payload
    Path(path).write_bytes(bytes(out))


def write_png(path, rgb):
    """Minimal dependency-free RGB PNG writer for the review preview."""
    height, width, depth = rgb.shape
    if depth != 3:
        raise ValueError('PNG writer expects an RGB array')
    raw = b''.join(b'\x00' + rgb[row].tobytes() for row in range(height))

    def chunk(tag, payload):
        return (struct.pack('>I', len(payload)) + tag + payload
                + struct.pack('>I', zlib.crc32(tag + payload) & 0xffffffff))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def preview_image(probability, flood, valid, factor):
    """Downsample to a viewable RGB image: blue ramp for water, grey where masked."""
    height, width = probability.shape
    rows, columns = height // factor * factor, width // factor * factor
    shape = (rows // factor, factor, columns // factor, factor)

    def block_mean(values):
        totals = np.where(valid[:rows, :columns], values[:rows, :columns], 0).reshape(shape)
        totals = totals.sum(axis=(1, 3), dtype=np.float64)
        covered = valid[:rows, :columns].reshape(shape).sum(axis=(1, 3))
        return np.divide(totals, covered, out=np.zeros(totals.shape), where=covered > 0)

    mean = np.clip(block_mean(probability), 0, 1)
    flooded = block_mean(flood.astype(np.float32)) >= 0.5
    covered = valid[:rows, :columns].reshape(shape).any(axis=(1, 3))
    image = np.empty(mean.shape + (3,), dtype=np.uint8)
    image[..., 0] = (30 + 40 * mean).astype(np.uint8)
    image[..., 1] = (60 + 150 * mean).astype(np.uint8)
    image[..., 2] = (110 + 145 * mean).astype(np.uint8)
    image[~covered] = (70, 70, 74)
    image[flooded] = (240, 130, 40)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/db-balanced-01/best.pt'))
    parser.add_argument('--processed', type=Path, default=Path('data/case-study/processed'))
    parser.add_argument('--downloads', type=Path, default=Path('data/case-study/raw/downloads.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/case-study-01'))
    parser.add_argument('--stride', type=int, default=TILE // 2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--mask-band', default='layoverShadowMask',
                        help='ENVI band excluded from inference on both dates; "none" disables it')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate the inputs, grid, masks and tile plan without loading PyTorch')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory')

    bands = {}
    for side in ('before', 'after'):
        for polarization in ('VV', 'VH'):
            bands[(side, polarization)] = read_envi(
                args.processed / f'{side}-sigma0.data' / f'Sigma0_{polarization}.img')
    before = bands[('before', 'VV')]
    for band in bands.values():
        check_grid(before, band)
    masks, mask_names = [], []
    if args.mask_band.lower() != 'none':
        for side in ('before', 'after'):
            band = read_envi(args.processed / f'{side}-sigma0.data' / f'{args.mask_band}.img')
            check_grid(before, band)
            masks.append(band.data)
            mask_names.append(f'{side}/{args.mask_band}')
    channels = [bands[('before', 'VV')].data, bands[('before', 'VH')].data,
                bands[('after', 'VV')].data, bands[('after', 'VH')].data]
    valid = valid_pixels(channels, masks)
    usable = int(valid.sum())
    if usable == 0:
        raise ValueError('No usable pixels remain after validity and layover/shadow masking')
    ys = tile_positions(before.lines, TILE, args.stride)
    xs = tile_positions(before.samples, TILE, args.stride)
    print(f'Grid {before.samples}x{before.lines} at {before.pixel_x:g} m, upper-left '
          f'({before.x_ul:.2f}, {before.y_ul:.2f}); {usable} usable pixels; '
          f'{len(ys)}x{len(xs)} = {len(ys) * len(xs)} tiles', flush=True)

    if args.dry_run:
        print(json.dumps({'processed': str(args.processed.resolve()),
                          'tiles': len(ys) * len(xs), 'usable_pixels': usable,
                          'masks': mask_names,
                          'masked_fraction': round(float(1 - valid.mean()), 6)}, indent=2))
        return

    import torch
    from .model import UNet

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    run = checkpoint['run']
    if run.get('smoke_only'):
        parser.error('Use a full-training checkpoint, not a smoke-check checkpoint')
    mode = run.get('transform', 'linear')
    if mode not in ('linear', 'db_clip'):
        parser.error(f'Checkpoint records unsupported preprocessing {mode!r}')
    mean = np.asarray(run['mean'], dtype=np.float32)
    std = np.asarray(run['std'], dtype=np.float32)
    threshold = float(run['threshold'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    stack = np.empty((4, before.lines, before.samples), dtype=np.float32)
    for index, channel in enumerate(channels):
        stack[index] = transform(np.asarray(channel, dtype=np.float32), mode)
        stack[index] = (stack[index] - mean[index]) / std[index]
    stack[:, ~valid] = 0

    window = blend_window(TILE)
    total = np.zeros(before.shape, dtype=np.float32)
    weight = np.zeros(before.shape, dtype=np.float32)
    coordinates = [(y, x) for y in ys for x in xs]
    with torch.inference_mode():
        for start in range(0, len(coordinates), args.batch_size):
            batch = coordinates[start:start + args.batch_size]
            tile = np.empty((len(batch), 4, TILE, TILE), dtype=np.float32)
            for index, (y, x) in enumerate(batch):
                tile[index] = stack[:, y:y + TILE, x:x + TILE]
            probabilities = model(torch.from_numpy(tile).to(device)).sigmoid().float().cpu().numpy()
            for (y, x), probability in zip(batch, probabilities):
                total[y:y + TILE, x:x + TILE] += probability * window
                weight[y:y + TILE, x:x + TILE] += window
            done = start + len(batch)
            if done % (args.batch_size * 50) < args.batch_size or done == len(coordinates):
                print(f'{done}/{len(coordinates)} tiles on {device}', flush=True)

    probability = np.full(before.shape, np.nan, dtype=np.float32)
    probability[valid] = total[valid] / weight[valid]
    flood = (probability >= threshold) & valid
    flooded = int(flood.sum())

    args.output.mkdir(parents=True, exist_ok=True)
    write_geotiff(args.output / 'flood-probability.tif', probability,
                  before.x_ul, before.y_ul, before.pixel_x, before.pixel_y)
    write_geotiff(args.output / 'flood-mask.tif', np.where(valid, flood, 255).astype(np.uint8),
                  before.x_ul, before.y_ul, before.pixel_x, before.pixel_y)
    factor = max(1, int(np.ceil(max(before.shape) / 1200)))
    write_png(args.output / 'flood-probability.png', preview_image(probability, flood, valid, factor))

    sources = json.loads(args.downloads.read_text()) if args.downloads.is_file() else []
    report = {
        'checkpoint': str(args.checkpoint.resolve()), 'epoch': checkpoint.get('epoch'),
        'transform': mode, 'threshold': threshold, 'channels': list(CHANNELS),
        'sources': sources,
        'grid': {'samples': before.samples, 'lines': before.lines, 'epsg': EPSG,
                 'pixel_x': before.pixel_x, 'pixel_y': before.pixel_y,
                 'upper_left': [before.x_ul, before.y_ul]},
        'tiles': {'size': TILE, 'stride': args.stride, 'count': len(coordinates),
                  'blending': 'separable raised-cosine weights, normalised per pixel'},
        'masks': mask_names,
        'counts': {'total_pixels': int(before.lines * before.samples), 'usable_pixels': usable,
                   'masked_pixels': int(before.lines * before.samples) - usable,
                   'flood_pixels': flooded},
        'flood_area_km2': flooded * before.pixel_x * before.pixel_y / 1e6,
        'limitations': [
            'Model trained on Kuro Siwo GRD patches; this grid uses Copernicus DEM terrain '
            'correction and Lee Sigma speckle filtering, which differ from training preprocessing.',
            'No reference flood map is available for this pair, so no accuracy metric is reported; '
            'EMSR927 remains evaluation-only and was not used.',
            'The post-event acquisition is 10 days after the 26 August 2026 event, so the map '
            'reflects later conditions and may miss transient inundation.',
            'Flood extent only: no debris, structural damage, casualties or road passability.',
        ],
    }
    (args.output / 'case-study-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Wrote flood probability, mask and preview for {flooded} flood pixels '
          f'({report["flood_area_km2"]:.1f} km2) to {args.output}', flush=True)


if __name__ == '__main__':
    main()
