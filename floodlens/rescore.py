"""Re-score saved prediction exports without PyTorch.

Reads the probability arrays written by floodlens.predict, so saved exports can
be re-scored at any threshold with no checkpoint, no model and no GPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def metrics(tp, fp, fn):
    union = tp + fp + fn
    return {'tp': tp, 'fp': fp, 'fn': fn,
            'iou': None if union == 0 else tp / union,
            'precision': None if tp + fp == 0 else tp / (tp + fp),
            'recall': None if tp + fn == 0 else tp / (tp + fn),
            'f1': None if union == 0 else 2 * tp / (2 * tp + fp + fn)}


def confusion(probability, truth, valid, threshold):
    predicted = (probability >= threshold) & valid
    truth = truth & valid
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted & ~truth))
    fn = int(np.count_nonzero(~predicted & truth))
    return tp, fp, fn, int(np.count_nonzero(valid))


def load_patch(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        missing = {'flood_probability', 'true_flood', 'valid'} - set(data.files)
        if missing:
            raise ValueError(f'{path.name} lacks {sorted(missing)}; re-export it with floodlens.predict')
        probability = np.asarray(data['flood_probability'], dtype=np.float64)
        truth = np.asarray(data['true_flood']) > 0.5
        valid = np.asarray(data['valid']).astype(bool)
    if not probability.shape == truth.shape == valid.shape:
        raise ValueError(f'{path.name}: probability, truth and valid masks disagree in shape')
    if not valid.any():
        raise ValueError(f'{path.name}: no valid pixels to score')
    if np.isnan(probability[valid]).any():
        raise ValueError(f'{path.name}: probability is NaN on valid pixels')
    if (probability[valid] < 0).any() or (probability[valid] > 1).any():
        raise ValueError(f'{path.name}: probability falls outside [0, 1] on valid pixels')
    return probability, truth, valid


def score_directory(directory, threshold=0.5, sweep=()):
    directory = Path(directory)
    index_path = directory / 'index.json'
    if not index_path.is_file():
        raise FileNotFoundError(f'{index_path}: prediction exports need an index.json')
    index = json.loads(index_path.read_text(encoding='utf-8'))
    entries = index.get('patches') or []
    if not entries:
        raise ValueError(f'{index_path}: no exported patches to score')
    if not 0 < threshold <= 1:
        raise ValueError('Threshold must be in (0, 1]')
    for value in sweep:
        if not 0 < value <= 1:
            raise ValueError('Sweep thresholds must be in (0, 1]')

    rows, totals, per_event = [], [0, 0, 0, 0], {}
    sweep_totals = {float(value): [0, 0, 0] for value in sweep}
    compared = mismatched = 0
    for entry in entries:
        probability, truth, valid = load_patch(directory / entry['file'])
        tp, fp, fn, valid_pixels = confusion(probability, truth, valid, threshold)
        event = str(entry.get('event', 'unknown'))
        totals = [a + b for a, b in zip(totals, (tp, fp, fn, valid_pixels))]
        event_totals = per_event.setdefault(event, [0, 0, 0, 0])
        per_event[event] = [a + b for a, b in zip(event_totals, (tp, fp, fn, valid_pixels))]
        for value, counters in sweep_totals.items():
            counts = confusion(probability, truth, valid, value)[:3]
            counters[:] = [a + b for a, b in zip(counters, counts)]
        row = {'sample_key': entry.get('sample_key'), 'event': event,
               'file': entry['file'], 'valid_pixels': valid_pixels, **metrics(tp, fp, fn)}
        declared = (entry.get('tp'), entry.get('fp'), entry.get('fn'))
        if all(value is not None for value in declared):
            compared += 1
            mismatched += int(tuple(declared) != (tp, fp, fn))
            row['index_iou'] = entry.get('iou')
        rows.append(row)

    report = {
        'predictions': str(directory.resolve()),
        'checkpoint': index.get('checkpoint'),
        'epoch': index.get('epoch'),
        'split': index.get('split'),
        'partial_export': bool(index.get('partial_export')),
        'limit': index.get('limit'),
        'threshold': threshold,
        'patches': rows,
        'events': {event: {'valid_pixels': counts[3], **metrics(*counts[:3])}
                   for event, counts in per_event.items()},
        'aggregate': {'valid_pixels': totals[3], **metrics(*totals[:3])},
        'sweep': [{'threshold': value, 'valid_pixels': totals[3], **metrics(*counts)}
                  for value, counts in sweep_totals.items()],
        'index_check': {'compared': compared, 'mismatched': mismatched},
        'note': ('Recomputed from saved probability arrays without PyTorch. '
                 'An export with --limit is a diagnostic subset, not a full-split or '
                 'independent-test result. index_check compares counts with the exporter '
                 'at the export threshold, so compare at that threshold only.'),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Prediction export directory containing index.json')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--sweep', type=float, nargs='+', default=None,
                        help='Additional thresholds to score, without re-running the model')
    parser.add_argument('--output', type=Path, help='Write the JSON report here instead of only printing a summary')
    args = parser.parse_args()
    report = score_directory(args.directory, args.threshold, args.sweep or [])
    scope = 'diagnostic subset' if report['partial_export'] else 'full export'
    print(f'Scored {len(report["patches"])} patches from {args.directory} at threshold '
          f'{args.threshold} ({scope}), no PyTorch involved.')
    for event, scores in report['events'].items():
        shown = 'undefined' if scores['iou'] is None else f'{scores["iou"]:.4f}'
        print(f'  event {event}: IoU {shown}')
    aggregate = report['aggregate']
    shown = 'undefined' if aggregate['iou'] is None else f'{aggregate["iou"]:.4f}'
    print(f'  aggregate: IoU {shown}')
    for row in report['sweep']:
        shown = 'undefined' if row['iou'] is None else f'{row["iou"]:.4f}'
        print(f'  threshold {row["threshold"]:.2f}: IoU {shown}')
    if report['index_check']['mismatched']:
        print(f'  warning: {report["index_check"]["mismatched"]} of '
              f'{report["index_check"]["compared"]} patches disagree with the exporter counts; '
              'this is expected when scoring at a threshold other than the export threshold.')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
