"""Export predictions for real held-out patches using saved normalization."""
import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .data import load_manifest, selected_samples
from .model import UNet
from .preprocess import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--event', help='Restrict export to one held-out event identifier')
    parser.add_argument('--output', type=Path, default=Path('runs/predictions'))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('Limit must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    run = checkpoint['run']
    if run.get('smoke_only'):
        parser.error('Use a full-training checkpoint, not a smoke-check checkpoint')
    rows = [row for row in load_manifest(args.manifest) if row['split'] == args.split]
    if args.event:
        rows = [row for row in rows if row['event'] == args.event]
    if not rows:
        parser.error('Requested split has no records')
    trained_events = {r['event'] for r in run['manifest'] if r['split'] == 'train'}
    if any(r['event'] in trained_events for r in rows):
        parser.error('Prediction events overlap training events')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    mean = np.asarray(run['mean'], dtype=np.float32)[:, None, None]
    std = np.asarray(run['std'], dtype=np.float32)[:, None, None]
    args.output.mkdir(parents=True, exist_ok=True)
    index = []
    with torch.inference_mode():
        for number, (key, (image, target, valid, info)) in enumerate(islice(selected_samples(rows, run['event_field']), args.limit)):
            normalized = (transform(image, run.get('transform', 'linear')) - mean) / std
            normalized[:, ~valid] = 0
            probability = model(torch.from_numpy(normalized[None]).to(device)).sigmoid()[0].cpu().numpy()
            probability[~valid] = np.nan
            predicted = (probability >= run['threshold']) & valid
            truth = (target == 1) & valid
            tp, fp, fn = int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())
            filename = f'patch-{number:04d}.npz'
            np.savez_compressed(args.output / filename, radar=image, flood_probability=probability,
                                predicted_flood=predicted, true_flood=target, valid=valid)
            index.append({'sample_key': key, 'event': str(info[run['event_field']]),
                          'file': filename, 'tp': tp, 'fp': fp, 'fn': fn,
                          'iou': tp / (tp + fp + fn) if tp + fp + fn else None})
    if not index:
        raise ValueError('No real patches found')
    report = {'checkpoint': str(args.checkpoint.resolve()), 'epoch': checkpoint['epoch'],
              'split': args.split, 'partial_export': True, 'limit': args.limit,
              'note': 'First selected patches only; not full-split evaluation. Arrays are patch-local, not georeferenced map exports.',
              'patches': index}
    (args.output / 'index.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Exported {len(index)} real held-out patch predictions to {args.output}')


if __name__ == '__main__':
    main()
