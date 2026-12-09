"""Contract checks for case-study input handling; no satellite data or predictions are fabricated."""
import struct

import numpy as np
import pytest

from floodlens.case_study import (blend_window, check_grid, preview_image, read_envi,
                                  tile_positions, valid_pixels, write_geotiff, write_png)


def write_envi(directory, values, *, easting=500000.0, northing=3000000.0, byte_order=1, pixel=10.0):
    lines, samples = values.shape
    data = directory / "band.img"
    data.write_bytes(np.ascontiguousarray(values, dtype='<f4' if byte_order == 0 else '>f4').tobytes())
    (directory / "band.hdr").write_text(
        "ENVI\n"
        f"samples = {samples}\n"
        f"lines = {lines}\n"
        "bands = 1\n"
        "header offset = 0\n"
        "file type = ENVI Standard\n"
        "data type = 4\n"
        "interleave = bsq\n"
        f"byte order = {byte_order}\n"
        f"map info = {{UTM,{(samples + 1) / 2},{lines / 2},{easting},{northing},{pixel},{pixel},45,"
        "North,World Geodetic System 1984,units=Meters}\n"
        'coordinate system string = {PROJCS["WGS 84 / UTM zone 45N"]}\n',
        encoding='utf-8')
    return data


def read_tiff_tags(path):
    raw = path.read_bytes()
    assert raw[:2] == b'II'
    offset = struct.unpack('<I', raw[4:8])[0]
    count = struct.unpack('<H', raw[offset:offset + 2])[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 12: 8}
    codes = {1: 'B', 3: 'H', 4: 'I', 12: 'd'}
    tags = {}
    for index in range(count):
        entry = offset + 2 + 12 * index
        tag, kind, items = struct.unpack('<HHI', raw[entry:entry + 8])
        length = sizes[kind] * items
        if length <= 4:
            payload = raw[entry + 8:entry + 8 + length]
        else:
            pointer = struct.unpack('<I', raw[entry + 8:entry + 12])[0]
            payload = raw[pointer:pointer + length]
        tags[tag] = struct.unpack('<' + codes[kind] * items, payload)
    return tags


def test_envi_reader_honours_header_byte_order(tmp_path):
    values = np.linspace(0.005, 0.4, 48, dtype=np.float32).reshape(6, 8)
    write_envi(tmp_path, values)
    band = read_envi(tmp_path / "band.img")
    assert band.shape == (6, 8)
    np.testing.assert_allclose(np.asarray(band.data), values, rtol=1e-6)
    # Reference pixel (4.5, 3.0) marks the centre of a 10 m grid.
    assert band.x_ul == pytest.approx(500000.0 - 4 * 10.0)
    assert band.y_ul == pytest.approx(3000000.0 + 2.5 * 10.0)
    assert 'UTM zone 45N' in band.coordinate_system


def test_envi_reader_rejects_truncated_band(tmp_path):
    data = write_envi(tmp_path, np.ones((6, 8), dtype=np.float32))
    data.write_bytes(data.read_bytes()[:-8])
    with pytest.raises(ValueError, match='expected'):
        read_envi(data)


def test_bands_must_share_one_grid(tmp_path):
    values = np.ones((6, 8), dtype=np.float32)
    first = read_envi(write_envi(tmp_path, values))
    check_grid(first, first)
    other = tmp_path / 'shifted'
    other.mkdir()
    shifted = read_envi(write_envi(other, values, easting=500010.0))
    with pytest.raises(ValueError, match='upper-left easting'):
        check_grid(first, shifted)


def test_tiles_cover_every_pixel_without_gaps():
    positions = tile_positions(1000, 224, 112)
    assert positions[0] == 0 and positions[-1] == 1000 - 224
    coverage = np.zeros(1000, dtype=int)
    for start in positions:
        coverage[start:start + 224] += 1
    assert coverage.min() >= 1
    assert tile_positions(100, 224, 112) == [0]
    with pytest.raises(ValueError, match='gaps'):
        tile_positions(1000, 224, 300)


def test_blend_window_is_strictly_positive():
    window = blend_window(32)
    assert window.shape == (32, 32)
    assert window.min() > 0


def test_valid_pixels_exclude_bad_values_and_masked_terrain():
    good = np.ones((4, 4), dtype=np.float32)
    nonfinite = good.copy()
    nonfinite[0, 0] = np.nan
    negative = good.copy()
    negative[1, 1] = -0.02
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[2, 2] = 1
    valid = valid_pixels([good, nonfinite, negative, good], [mask])
    assert not valid[0, 0] and not valid[1, 1] and not valid[2, 2]
    assert int(valid.sum()) == 13


def test_geotiff_writer_records_georeferencing_and_pixels(tmp_path):
    array = np.arange(20, dtype=np.float32).reshape(5, 4)
    path = tmp_path / 'flood.tif'
    write_geotiff(path, array, 307890.0, 3137530.0, 10.0, 10.0, 32645)
    tags = read_tiff_tags(path)
    assert tags[256] == (4,) and tags[257] == (5,)
    assert tags[258] == (32,) and tags[339] == (3,)
    assert tags[33550] == (10.0, 10.0, 0.0)
    assert tags[33922][3:5] == (307890.0, 3137530.0)
    keys = tags[34735]
    assert keys[:4] == (1, 1, 0, 3)
    assert keys[12:16] == (3072, 0, 1, 32645)
    payload = path.read_bytes()[tags[273][0]:tags[273][0] + tags[279][0]]
    np.testing.assert_array_equal(np.frombuffer(payload, dtype='<f4').reshape(5, 4), array)


def test_geotiff_writer_keeps_uint8_mask_values(tmp_path):
    mask = np.array([[0, 1, 255], [1, 0, 255]], dtype=np.uint8)
    path = tmp_path / 'mask.tif'
    write_geotiff(path, mask, 0.0, 10.0, 10.0, 10.0, 32645)
    tags = read_tiff_tags(path)
    payload = path.read_bytes()[tags[273][0]:tags[273][0] + tags[279][0]]
    np.testing.assert_array_equal(np.frombuffer(payload, dtype='u1').reshape(2, 3), mask)


def test_preview_marks_excluded_blocks_and_flood(tmp_path):
    probability = np.full((8, 8), 0.2, dtype=np.float32)
    flood = np.zeros((8, 8), dtype=bool)
    flood[:4, :4] = True
    valid = np.ones((8, 8), dtype=bool)
    valid[4:, 4:] = False
    image = preview_image(probability, flood, valid, 4)
    assert image.shape == (2, 2, 3)
    assert tuple(image[0, 0]) == (240, 130, 40)
    assert tuple(image[1, 1]) == (70, 70, 74)
    path = tmp_path / 'preview.png'
    write_png(path, image)
    assert path.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
