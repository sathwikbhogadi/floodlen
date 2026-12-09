"""Shuffled, augmented training on the real-data memory-mapped cache."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .data import load_manifest
from .model import UNet
from .train import epoch


class CachedPatches(Dataset):
    def __init__(self, root, indices, augment=False):
        self.images = np.load(root / 'images.npy', mmap_mode='r')
        self.targets = np.load(root / 'targets.npy', mmap_mode='r')
        self.valid = np.load(root / 'valid.npy', mmap_mode='r')
        self.indices, self.augment = indices, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x, y, v = self.images[i], self.targets[i], self.valid[i]
        if self.augment:
            k = random.randrange(4)
            x, y, v = np.rot90(x, k, axes=(-2, -1)), np.rot90(y, k), np.rot90(v, k)
            if random.random() < 0.5:
                x, y, v = x[..., ::-1], y[..., ::-1], v[..., ::-1]
        return (torch.from_numpy(np.array(x, copy=True)),
                torch.from_numpy(np.array(y, dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(v, copy=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('data/cache-db'))
    parser.add_argument('--output', type=Path, default=Path('runs/db-balanced-01'))
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('Epochs and batch size must be positive')
    if args.output.exists():
        parser.error('Use a new output directory')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    rows = load_manifest(args.manifest)
    meta = json.loads((args.cache / 'index.json').read_text())
    if any(Path(r['archive']).resolve() != Path(meta['source_archive']).resolve() for r in rows):
        parser.error('Manifest references archives outside this cache')
    splits = {split: {r['event'] for r in rows if r['split'] == split} for split in ['train', 'val']}
    indices = {split: [i for i, m in enumerate(meta['samples']) if m['event'] in events]
               for split, events in splits.items()}
    if not all(indices.values()):
        parser.error('Need usable train and validation cache records')
    for split, events in splits.items():
        if {meta['samples'][i]['event'] for i in indices[split]} != events:
            parser.error('Manifest events missing from cache')
    counts = {event: sum(meta['samples'][i]['event'] == event for i in indices['train']) for event in splits['train']}
    # Each event has equal expected sampling mass, avoiding the largest event dominating.
    weights = [1 / counts[meta['samples'][i]['event']] for i in indices['train']]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    train = DataLoader(CachedPatches(args.cache, indices['train'], True), batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val = DataLoader(CachedPatches(args.cache, indices['val']), batch_size=args.batch_size, num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    args.output.mkdir(parents=True)
    run = {'seed': 42, 'device': str(device), 'transform': 'db_clip', 'mean': [0]*4, 'std': [1]*4,
           'manifest': rows, 'event_field': 'actid', 'threshold': 0.5, 'smoke_only': False,
           'source_sha256': meta['source_sha256'], 'epochs': args.epochs, 'batch_size': args.batch_size,
           'sampling': 'event-balanced with replacement', 'augmentation': 'shared rotations and horizontal flips'}
    (args.output / 'run.json').write_text(json.dumps(run, indent=2))
    best = float('inf')
    for i in range(args.epochs):
        print(f'Epoch {i+1}/{args.epochs}', flush=True)
        result = {'epoch': i+1, 'train': epoch(model, train, device, optimizer), 'val': epoch(model, val, device)}
        with (args.output / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)
        if result['val']['loss'] < best:
            best = result['val']['loss']
            torch.save({'model': model.state_dict(), 'run': run, 'epoch': i+1}, args.output / 'best.pt')
    print('Training complete', flush=True)


if __name__ == '__main__':
    main()
