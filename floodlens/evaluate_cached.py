"""Evaluate a dB model across every held-out cached patch and rank errors."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load_manifest
from .evaluate import counts, metrics
from .model import UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('data/cache-db'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    run = ckpt['run']
    meta = json.loads((args.cache / 'index.json').read_text())
    if run.get('transform') != meta['transform'] or run.get('source_sha256') != meta['source_sha256']:
        parser.error('Checkpoint and cache provenance/preprocessing do not match')
    rows = load_manifest(args.manifest)
    events = {r['event'] for r in rows if r['split'] == 'val'}
    training = {r['event'] for r in run['manifest'] if r['split'] == 'train'}
    if not events or events & training:
        parser.error('Need validation events disjoint from training')
    x = np.load(args.cache / 'images.npy', mmap_mode='r')
    y = np.load(args.cache / 'targets.npy', mmap_mode='r')
    valid = np.load(args.cache / 'valid.npy', mmap_mode='r')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device); model.load_state_dict(ckpt['model']); model.eval()
    totals, patches = defaultdict(lambda: np.zeros(4, dtype=np.int64)), []
    with torch.inference_mode():
        for i, sample in enumerate(meta['samples']):
            if sample['event'] not in events:
                continue
            probability = model(torch.from_numpy(np.array(x[i:i+1], copy=True)).to(device)).sigmoid()[0].cpu().numpy()
            value = counts(probability >= run['threshold'], y[i] == 1, valid[i])
            totals[sample['event']] += value
            patches.append({'cache_index': i, 'key': sample['key'], 'event': sample['event'], **metrics(value)})
    result = {'checkpoint': str(args.checkpoint.resolve()), 'epoch': ckpt['epoch'],
              'source_sha256': meta['source_sha256'], 'split': 'val',
              'events': {event: metrics(value) for event, value in totals.items()},
              'aggregate': metrics(sum(totals.values(), np.zeros(4, dtype=np.int64))),
              'patches': patches,
              'note': 'Development validation only. Per-patch ranking is diagnostic, not independent test evaluation.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:result[k] for k in ['epoch','events','aggregate']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
