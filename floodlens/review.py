"""Render a local review gallery from real prediction exports."""
import argparse
import base64
import html
import json
import struct
import zlib
from pathlib import Path

import numpy as np


def png(rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)
    height, width, _ = rgb.shape
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
    raw = b''.join(b'\0' + row.tobytes() for row in rgb)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')


def radar_view(band, valid, low, high):
    gray = (np.clip((band - low) / max(high - low, 1e-8), 0, 1) * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[~valid] = (50, 50, 60)
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'index.json').read_text())
    rows, panels = [], []
    for item in report['patches']:
        with np.load(args.directory / item['file'], allow_pickle=False) as data:
            radar, valid = data['radar'], data['valid']
            truth, pred = (data['true_flood'] == 1) & valid, data['predicted_flood'] & valid
            # Shared linear percentile display scale for before/after VV.
            values = np.concatenate((radar[0][valid], radar[2][valid]))
            low, high = np.percentile(values, [2, 98]) if values.size else (0, 1)
            before = radar_view(radar[0], valid, low, high)
            after = radar_view(radar[2], valid, low, high)
            reference = np.full((*valid.shape, 3), (17, 24, 39), dtype=np.uint8)
            reference[truth] = (45, 170, 255)
            reference[~valid] = (90, 90, 100)
            prediction = np.full_like(reference, (17, 24, 39))
            prediction[pred] = (45, 170, 255)
            prediction[~valid] = (90, 90, 100)
            error = np.full_like(reference, (17, 24, 39))
            error[pred & truth] = (40, 200, 140)
            error[pred & ~truth] = (255, 155, 45)
            error[~pred & truth] = (235, 65, 110)
            error[~valid] = (90, 90, 100)
            images = [before, after, reference, prediction, error]
            panels.append(np.concatenate(images, axis=1))
            figures = []
            for title, rgb in zip(['Before VV', 'After VV', 'Reference flood', 'Predicted flood', 'Errors'], images):
                encoded = base64.b64encode(png(rgb)).decode('ascii')
                figures.append(f'<figure><img alt="{title}" src="data:image/png;base64,{encoded}"><figcaption>{title}</figcaption></figure>')
            score = 'undefined (no flood union)' if item['iou'] is None else f"{item['iou']:.1%}"
            rows.append(f'<section><h2>Event {html.escape(item["event"])} · patch {html.escape(item["sample_key"])} · IoU {score}</h2><div class="row">{"".join(figures)}</div></section>')
    page = '''<!doctype html><meta charset="utf-8"><title>FloodLens prediction review</title>
<style>body{background:#0b1120;color:#e5e7eb;font:16px system-ui;margin:32px}h1{color:#77d7ff}h2{font-size:18px}.row{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0}img{width:224px;height:224px}figcaption{padding:8px 0;color:#aab9cc}section{margin:32px 0}</style>
<h1>FloodLens · Real validation predictions</h1>
<p>Diagnostic subset: first exported patches, not representative sampling or independent test evaluation.</p>
<p>Errors: green = correctly detected flood; orange = false alarm; pink = missed flood; gray = invalid.</p>
<p>Before/after VV share a per-patch 2nd–98th percentile linear display scale. These are radar intensities, not natural-color photographs.</p>'''
    (args.directory / 'review.html').write_text(page + ''.join(rows), encoding='utf-8')
    (args.directory / 'contact-sheet.png').write_bytes(png(np.concatenate(panels, axis=0)))
    print(args.directory / 'review.html')


if __name__ == '__main__':
    main()
