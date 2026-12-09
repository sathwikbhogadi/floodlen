"""Discover real Sentinel-1 GRD observations via the official CDSE STAC API."""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

ENDPOINT = 'https://stac.dataspace.copernicus.eu/v1/search'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bbox', type=float, nargs=4, required=True, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    parser.add_argument('--date', required=True, help='Flood date YYYY-MM-DD; event day excluded from before/after classification')
    parser.add_argument('--days', type=int, default=24)
    parser.add_argument('--output', type=Path, default=Path('data/case-study/sentinel-catalog.json'))
    args = parser.parse_args()
    west, south, east, north = args.bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90) or not 1 <= args.days <= 90:
        parser.error('Need ordered WGS84 bbox and days in 1..90')
    event = datetime.strptime(args.date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    if args.output.exists():
        parser.error('Output exists; choose a new path')
    iso = lambda date: date.isoformat().replace('+00:00', 'Z')
    params = {'collections': 'sentinel-1-grd', 'bbox': ','.join(map(str, args.bbox)),
              'datetime': f'{iso(event-timedelta(days=args.days))}/{iso(event+timedelta(days=args.days))}', 'limit': 100}
    url, body, method = ENDPOINT + '?' + urlencode(params), None, 'GET'
    features, seen_urls = [], set()
    for page in range(20):
        identity = (url, json.dumps(body, sort_keys=True))
        if identity in seen_urls:
            raise ValueError('Repeated STAC pagination link')
        seen_urls.add(identity)
        if urlparse(url).netloc != 'stac.dataspace.copernicus.eu':
            raise ValueError('Unexpected pagination host')
        request = Request(url, data=json.dumps(body).encode() if body else None, method=method,
                          headers={'Accept': 'application/geo+json', 'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
        except OSError as exc:
            raise SystemExit(f'Catalog request failed: {exc}. Run this command in your network-enabled PowerShell.') from exc
        features.extend(result.get('features', []))
        print(f'Catalog page {page+1}: {len(features)} products', flush=True)
        next_link = next((link for link in result.get('links', []) if link.get('rel') == 'next'), None)
        if not next_link:
            break
        url, body, method = next_link['href'], next_link.get('body'), next_link.get('method', 'GET')
    else:
        raise ValueError('Pagination limit reached; reduce the area/window')
    groups = {}
    unknown = []
    for feature in features:
        prop = feature.get('properties', {})
        orbit, direction = prop.get('sat:relative_orbit'), prop.get('sat:orbit_state')
        timestamp = prop.get('datetime') or prop.get('start_datetime')
        if orbit is None or direction is None or not timestamp:
            unknown.append(feature['id']); continue
        acquired = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        side = 'before' if acquired < event else 'after' if acquired >= event+timedelta(days=1) else 'event_day'
        polarizations = prop.get('sar:polarizations', [])
        key = json.dumps([prop.get('platform'), orbit, direction, prop.get('sar:instrument_mode'), sorted(polarizations)])
        groups.setdefault(key, {'before': [], 'after': [], 'event_day': []})[side].append(feature['id'])
    report = {'type': 'FeatureCollection', 'features': features, 'query': params, 'flood_date': args.date,
              'orbit_groups': groups, 'missing_orbit_metadata': unknown,
              'note': 'Discovery only. Same metadata group is necessary but not sufficient: verify common spatial coverage, acquisition geometry, polarization, and preprocessing before pixel comparison.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved {len(features)} actual catalog records: {args.output}', flush=True)


if __name__ == '__main__':
    main()
