"""Rank actual same-track GRD pairs and retain complete product metadata."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np


def inside_ring(x, y, ring):
    inside = False
    for a, b in zip(ring, ring[1:] + ring[:1]):
        if (a[1] > y) != (b[1] > y):
            if x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
                inside = not inside
    return inside


def inside(x, y, geometry):
    polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
    if geometry['type'] not in {'Polygon', 'MultiPolygon'}:
        raise ValueError('Need polygon footprints')
    return any(inside_ring(x, y, p[0]) and not any(inside_ring(x, y, h) for h in p[1:]) for p in polygons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/case-study/pair-plan.json'))
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    by_id = {f['id']: f for f in catalog['features']}
    bbox = list(map(float, catalog['query']['bbox'].split(',')))
    event = datetime.fromisoformat(catalog['flood_date'])
    candidates = []
    for group, members in catalog['orbit_groups'].items():
        for before in members['before']:
            for after in members['after']:
                a, b = by_id[before], by_id[after]
                da = datetime.fromisoformat(a['properties']['datetime'].replace('Z', '+00:00')).replace(tzinfo=None)
                db = datetime.fromisoformat(b['properties']['datetime'].replace('Z', '+00:00')).replace(tzinfo=None)
                # Match the requested 12-day repeat, allowing acquisition timing drift.
                if abs((db-da).total_seconds() - 12*86400) > 120:
                    continue
                coverage = np.mean([inside(x,y,a['geometry']) and inside(x,y,b['geometry'])
                                    for x in np.linspace(bbox[0],bbox[2],21)
                                    for y in np.linspace(bbox[1],bbox[3],21)])
                candidates.append({'before': before, 'after': after, 'group': json.loads(group),
                                   'sampled_common_coverage': float(coverage),
                                   'post_event_days': (db-event).total_seconds()/86400,
                                   'estimated_download_bytes': a['assets']['Product'].get('file:size',0)+b['assets']['Product'].get('file:size',0)})
    if not candidates:
        raise ValueError('No 12-day same-metadata-group candidates')
    candidates.sort(key=lambda c: (-c['sampled_common_coverage'], c['post_event_days']))
    best = candidates[0]
    plan = {'bbox': bbox, 'flood_date': catalog['flood_date'], 'candidates': candidates,
            'selected': {'before': by_id[best['before']], 'after': by_id[best['after']]},
            'selection': best,
            'verification_pending': ['Exact footprint intersection and raster validity', 'Calibration, noise correction and terrain correction', 'Co-registration and common output grid'],
            'note': 'Coverage is sampled on a 21x21 geographic grid, not exact polygon coverage. This plan is not a flood result. COG measurement assets are uncalibrated amplitude; do not feed directly into the trained model.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps({'selected': best, 'candidate_count': len(candidates)}, indent=2))


if __name__ == '__main__':
    main()
