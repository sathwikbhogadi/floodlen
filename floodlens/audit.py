"""Inspect real archives before assigning event splits or normalization."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import CHANNELS, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--event-field", help="Top-level info.json field identifying the flood event")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count, valid_pixels, flood_pixels = 0, 0, 0
    events, shapes, metadata = Counter(), Counter(), []
    minimum, maximum = [float("inf")] * 4, [float("-inf")] * 4
    for key, (image, target, valid, info) in samples(args.archive):
        count += 1
        valid_pixels += int(valid.sum())
        flood_pixels += int(target[valid].sum())
        shapes[str(target.shape)] += 1
        if len(metadata) < 3:
            metadata.append({"key": key, "info": info})
        if args.event_field:
            if args.event_field not in info:
                raise ValueError(f"Missing metadata event field: {args.event_field}")
            events[str(info[args.event_field])] += 1
        if valid.any():
            for c in range(4):
                minimum[c] = min(minimum[c], float(image[c][valid].min()))
                maximum[c] = max(maximum[c], float(image[c][valid].max()))
    if not count or not valid_pixels:
        raise ValueError("Archive contains no usable labelled samples")
    digest = hashlib.sha256()
    with args.archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    result = {"archive": str(args.archive.resolve()), "sha256": digest.hexdigest(),
              "samples": count, "valid_pixels": valid_pixels, "flood_pixels": flood_pixels,
              "channels": CHANNELS, "minimum": minimum, "maximum": maximum,
              "shapes": shapes, "events": events, "metadata_examples": metadata}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Audited {count} real samples; report: {args.output}")


if __name__ == "__main__":
    main()
