"""Full held-out evaluation by event, alongside a fixed radar heuristic."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load_manifest, selected_samples
from .model import UNet
from .preprocess import transform


def counts(prediction, truth, valid):
    return np.array([np.count_nonzero(prediction & truth & valid),
                     np.count_nonzero(prediction & ~truth & valid),
                     np.count_nonzero(~prediction & truth & valid),
                     np.count_nonzero(valid)], dtype=np.int64)


def metrics(values):
    tp, fp, fn, valid = map(int, values)
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, valid_pixels=valid,
                iou=ratio(tp, tp + fp + fn), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new report path')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    run = checkpoint['run']
    if run.get('smoke_only'):
        parser.error('Smoke checkpoints cannot be evaluated as full models')
    rows = [r for r in load_manifest(args.manifest) if r['split'] == args.split]
    training = {r['event'] for r in run['manifest'] if r['split'] == 'train'}
    if not rows or any(r['event'] in training for r in rows):
        parser.error('Need held-out events with no training overlap')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    mean = np.asarray(run['mean'], dtype=np.float32)[:, None, None]
    std = np.asarray(run['std'], dtype=np.float32)[:, None, None]
    totals = defaultdict(lambda: {'unet': np.zeros(4, dtype=np.int64),
                                 'radar_drop': np.zeros(4, dtype=np.int64), 'patches': 0})
    with torch.inference_mode():
        for index, (_, (image, target, valid, info)) in enumerate(selected_samples(rows, run['event_field'])):
            if index % 100 == 0:
                print(f'Evaluating held-out patch {index}', flush=True)
            event = str(info[run['event_field']])
            x = (transform(image, run.get('transform', 'linear')) - mean) / std
            x[:, ~valid] = 0
            probability = model(torch.from_numpy(x[None]).to(device)).sigmoid()[0].cpu().numpy()
            prediction = probability >= run['threshold']
            # A deliberately simple fixed comparison on distributed radar values.
            # No labels or validation tuning enter this rule; not a calibrated
            # or terrain-corrected operational flood detector.
            baseline = ((image[2] - image[0]) / std[0] < -0.5) & ((image[3] - image[1]) / std[1] < -0.5)
            truth = target == 1
            totals[event]['unet'] += counts(prediction, truth, valid)
            totals[event]['radar_drop'] += counts(baseline, truth, valid)
            totals[event]['patches'] += 1
    if not totals:
        raise ValueError('No evaluation patches')
    events = {event: {name: metrics(data[name]) for name in ['unet', 'radar_drop']} |
                     {'patches': data['patches']} for event, data in totals.items()}
    aggregate = {name: metrics(sum((d[name] for d in totals.values()), np.zeros(4, dtype=np.int64)))
                 for name in ['unet', 'radar_drop']}
    macro = {}
    for name in ['unet', 'radar_drop']:
        values = [event[name]['iou'] for event in events.values() if event[name]['iou'] is not None]
        macro[name] = float(np.mean(values)) if values else None
    result = {'checkpoint': str(args.checkpoint.resolve()), 'split': args.split,
              'baseline': 'Both pre-to-post band drops exceed 0.5 training standard deviations; fixed untuned heuristic on distributed values.',
              'note': 'Development validation; not independent test or Himalayan generalization evidence.',
              'events': events, 'aggregate': aggregate, 'macro_event_iou': macro}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
