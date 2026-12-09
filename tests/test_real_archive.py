"""Regression against downloaded real labels; skipped when data is absent."""
from pathlib import Path

import pytest

from floodlens.data import samples
from floodlens.preprocess import transform
import numpy as np


def test_real_nodata_patch_decodes():
    archive = Path(__file__).resolve().parents[1] / 'data/kuro/train_GRD/shard-00000.tar'
    if not archive.exists():
        pytest.skip('Real Kuro Siwo shard is not downloaded')
    for key, (image, target, valid, info) in samples(archive):
        if key == '000007':
            assert info['actid'] == 470
            assert valid.sum() < valid.size
            assert (image[:, ~valid] == 0).all()
            assert target.shape == valid.shape
            return
    pytest.fail('Expected real regression patch was not found')


def test_cache_matches_real_preprocessing():
    root = Path(__file__).resolve().parents[1]
    cache = root / 'data/cache-db'
    if not (cache / 'index.json').exists():
        pytest.skip('Real data cache is not prepared')
    _, (image, target, valid, _) = next(samples(root / 'data/kuro/train_GRD/shard-00000.tar'))
    expected = transform(image, 'db_clip')
    expected[:, ~valid] = 0
    cached = np.load(cache / 'images.npy', mmap_mode='r')
    np.testing.assert_array_equal(cached[0], expected)
    np.testing.assert_array_equal(np.load(cache / 'targets.npy', mmap_mode='r')[0], target)
    np.testing.assert_array_equal(np.load(cache / 'valid.npy', mmap_mode='r')[0], valid)
