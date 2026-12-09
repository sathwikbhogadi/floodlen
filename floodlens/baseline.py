"""Calibrate a VH darkness/change heuristic using training patches only."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_manifest
from .evaluate import counts, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('data/cache-db'))
    parser.add_argument('--output', type=Path, default=Path('runs/radar-baseline-02.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    rows = load_manifest(args.manifest)
    meta = json.loads((args.cache / 'index.json').read_text())
    if any(Path(r['archive']).resolve() != Path(meta['source_archive']).resolve() for r in rows):
        parser.error('Cache does not match manifest')
    images = np.load(args.cache / 'images.npy', mmap_mode='r')
    truth = np.load(args.cache / 'targets.npy', mmap_mode='r')
    valid = np.load(args.cache / 'valid.npy', mmap_mode='r')
    events = {s: {r['event'] for r in rows if r['split'] == s} for s in ['train', 'val']}
    train = [i for i, m in enumerate(meta['samples']) if m['event'] in events['train']]
    chosen = np.random.default_rng(42).choice(train, min(128, len(train)), replace=False)
    grid = [(water, drop) for water in [-24, -22, -20, -18, -16] for drop in [-6, -3, -1, 0]]
    scores = np.zeros((len(grid), 4), dtype=np.int64)
    def predict(i, water, drop):
        before = images[i, 1] * 40 - 35
        after = images[i, 3] * 40 - 35
        return (after < water) & ((after - before) < drop)
    for i in chosen:
        for j, (water, drop) in enumerate(grid):
            scores[j] += counts(predict(i, water, drop), truth[i] == 1, valid[i])
    best = max(range(len(grid)), key=lambda j: metrics(scores[j])['iou'] or 0)
    water, drop = grid[best]
    results = {}
    for event in sorted(events['val']):
        total, n = np.zeros(4, dtype=np.int64), 0
        for i, m in enumerate(meta['samples']):
            if m['event'] == event:
                total += counts(predict(i, water, drop), truth[i] == 1, valid[i]); n += 1
        results[event] = metrics(total) | {'patches': n}
    aggregate = metrics(sum((np.array([r[k] for k in ['tp', 'fp', 'fn', 'valid_pixels']]) for r in results.values()), np.zeros(4, dtype=np.int64)))
    report = {'method': 'post-event VH darkness AND negative VH change, in clipped dB',
              'water_db': water, 'drop_db': drop, 'calibration_patches': len(chosen),
              'calibration_indices': chosen.tolist(), 'seed': 42,
              'source_sha256': meta['source_sha256'], 'training_calibration': metrics(scores[best]),
              'validation_events': results, 'aggregate': aggregate,
              'limitations': 'Simple heuristic; no slope/shadow masking or permanent-water model. Thresholds fitted only on a training subset.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:report[k] for k in ['water_db','drop_db','validation_events','aggregate']}, indent=2))


if __name__ == '__main__':
    main()
