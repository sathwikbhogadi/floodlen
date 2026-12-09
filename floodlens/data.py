"""Read official Kuro Siwo GRD WebDataset archives without extracting them."""
import io
import json
import tarfile
from pathlib import Path

import numpy as np

CHANNELS = ("sec1_vv.npy", "sec1_vh.npy", "flood_vv.npy", "flood_vh.npy")
REQUIRED = (*CHANNELS, "mask.npy", "valid_mask.npy", "info.json")


def samples(archive):
    """Stream contiguous WebDataset records. Never execute pickled arrays."""
    current, fields = None, {}
    seen = set()
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if "." not in name:
                continue
            key, field = name.split(".", 1)
            if field not in REQUIRED:
                continue
            if current is not None and key != current:
                yield current, decode(fields)
                seen.add(current)
                fields = {}
            if key in seen:
                raise ValueError(f"Non-contiguous sample: {key}")
            current = key
            if field in fields:
                raise ValueError(f"Duplicate field: {key}.{field}")
            if member.size > 32 * 1024 * 1024:
                raise ValueError(f"Oversized field: {name}")
            fields[field] = tar.extractfile(member).read()
    if current is not None:
        yield current, decode(fields)


def decode(fields):
    missing = set(REQUIRED) - fields.keys()
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    info = json.loads(fields["info.json"])
    if not isinstance(info, dict):
        raise ValueError("info.json must be an object")
    arrays = {k: np.load(io.BytesIO(v), allow_pickle=False)
              for k, v in fields.items() if k.endswith(".npy")}
    arrays = {k: np.squeeze(v) for k, v in arrays.items()}
    shape = arrays["mask.npy"].shape
    if len(shape) != 2 or any(v.shape != shape for v in arrays.values()):
        raise ValueError("All bands and masks must have the same 2D shape")
    labels, validity = arrays["mask.npy"], arrays["valid_mask.npy"]
    if not np.isin(validity, [0, 1]).all():
        raise ValueError("Validity mask must contain only 0 and 1")
    valid = validity == 1
    # The distributed v2 archive includes label 3 as MLU nodata, even
    # where valid_mask is 1. Honor the label product's own metadata.
    products = info.get("datasets", {})
    for product in products.values():
        if product.get("pname") == "MLU" and "nodata" in product:
            nodata = product["nodata"]
            if nodata in (0, 1, 2):
                raise ValueError("Label nodata conflicts with a supervised class")
            valid &= labels != nodata
    if not np.isin(labels[valid], [0, 1, 2]).all():
        raise ValueError("Valid labels must be 0 (land), 1 (permanent water), 2 (flood)")
    image = np.stack([arrays[k] for k in CHANNELS]).astype(np.float32)
    valid &= np.isfinite(image).all(axis=0)
    image[:, ~valid] = 0
    return image, (labels == 2).astype(np.float32), valid, info


def load_manifest(path):
    path = Path(path).resolve()
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must be a nonempty list")
    events, archives = {}, set()
    for row in records:
        if row.get("split") not in {"train", "val", "test"}:
            raise ValueError("Each record needs split=train, val, or test")
        if not isinstance(row.get("event"), str) or not row["event"].strip():
            raise ValueError("Each archive needs a verified event identifier")
        event, split = row["event"], row["split"]
        if event in events and events[event] != split:
            raise ValueError(f"Event leakage across splits: {event}")
        events[event] = split
        archive = (path.parent / row["archive"]).resolve()
        identity = (archive, event)
        if identity in archives:
            raise ValueError(f"Duplicate archive/event: {archive}, {event}")
        archives.add(identity)
        if not archive.is_file():
            raise FileNotFoundError(archive)
        row["archive"] = str(archive)
    return records


def selected_samples(rows, field):
    """Scan mixed-event shards once and yield only assigned events."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row['archive'], set()).add(row['event'])
    for archive, allowed in grouped.items():
        found = set()
        for key, sample in samples(archive):
            info = sample[3]
            if field not in info:
                raise ValueError(f'Missing event metadata field: {field}')
            event = str(info[field])
            if event in allowed:
                found.add(event)
                yield key, sample
        if found != allowed:
            raise ValueError(f'Events missing from archive: {sorted(allowed - found)}')


def check_event(info, field, expected):
    """Require the metadata field selected after inspecting real records."""
    actual = info.get(field)
    if actual is None or str(actual) != expected:
        raise ValueError(f"Event mismatch: metadata {field}={actual!r}, expected {expected!r}")
