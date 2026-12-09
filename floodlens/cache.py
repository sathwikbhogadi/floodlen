"""Cache only downloaded real patches, with source and event provenance."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import samples
from .preprocess import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/cache-db'))
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if args.output.exists():
        parser.error('Cache destination already exists; use a new path')
    shapes = list(audit['shapes'])
    if shapes != ['(224, 224)']:
        parser.error('This cache supports the audited 224x224 patches only')
    args.output.mkdir(parents=True)
    n = audit['samples']
    image = np.lib.format.open_memmap(args.output / 'images.npy', mode='w+', dtype='float32', shape=(n, 4, 224, 224))
    targets = np.lib.format.open_memmap(args.output / 'targets.npy', mode='w+', dtype='uint8', shape=(n, 224, 224))
    validity = np.lib.format.open_memmap(args.output / 'valid.npy', mode='w+', dtype='bool', shape=(n, 224, 224))
    metadata = []
    for i, (key, (radar, target, valid, info)) in enumerate(samples(audit['archive'])):
        if i >= n:
            raise ValueError('Archive contains more samples than audit')
        image[i] = transform(radar, 'db_clip')
        image[i, :, ~valid] = 0
        targets[i], validity[i] = target, valid
        metadata.append({'key': key, 'event': str(info['actid']), 'grid_id': info.get('grid_id'),
                         'sources': info.get('sources'), 'geometry': info.get('geom')})
        if i % 500 == 0:
            print(f'Cached {i}/{n} real patches', flush=True)
    if len(metadata) != n:
        raise ValueError('Sample count differs from audit')
    image.flush(); targets.flush(); validity.flush()
    index = {'transform': 'db_clip', 'source_archive': audit['archive'], 'source_sha256': audit['sha256'],
             'samples': metadata, 'note': 'Patch geometry retained as source metadata; CRS not inferred for map export.'}
    (args.output / 'index.json').write_text(json.dumps(index), encoding='utf-8')
    print(f'Cache complete: {n} real patches', flush=True)


if __name__ == '__main__':
    main()
