"""Compare co-registered SNAP sigma0 rasters from native SAFE and COG."""
import argparse
import json
from pathlib import Path

import numpy as np

from .case_study import check_grid, read_envi, valid_pixels


def compare(cog_dir, native_dir):
    names = ('Sigma0_VV', 'Sigma0_VH', 'layoverShadowMask')
    bands = [read_envi(folder / f'{name}.hdr')
             for folder in (cog_dir, native_dir) for name in names]
    for band in bands[1:]:
        check_grid(bands[0], band)
        if not bands[0].coordinate_system or band.coordinate_system != bands[0].coordinate_system:
            raise ValueError('Calibration comparison requires identical, declared coordinate systems')

    cog_vv, cog_vh, cog_mask, native_vv, native_vh, native_mask = (band.data for band in bands)
    valid = valid_pixels((cog_vv, cog_vh, native_vv, native_vh), (cog_mask, native_mask))
    if not valid.any():
        raise ValueError('No common valid pixels for calibration comparison')
    result = {'common_valid_pixels': int(valid.sum()), 'excluded_pixels': int(valid.size - valid.sum()),
              'difference_direction': 'COG minus native SAFE'}
    for pol, cog, native in (('VV', cog_vv, native_vv), ('VH', cog_vh, native_vh)):
        differences = 10 * (np.log10(cog[valid].astype(np.float64))
                            - np.log10(native[valid].astype(np.float64)))
        result[pol] = {'median_delta_db': float(np.median(differences)),
                       'p95_absolute_delta_db': float(np.percentile(np.abs(differences), 95)),
                       'fraction_over_1_db': float(np.mean(np.abs(differences) > 1))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cog', type=Path, help='SNAP .data directory from the COG scene')
    parser.add_argument('native', type=Path, help='SNAP .data directory from the same native SAFE scene')
    args = parser.parse_args()
    print(json.dumps(compare(args.cog, args.native), indent=2))


if __name__ == '__main__':
    main()
