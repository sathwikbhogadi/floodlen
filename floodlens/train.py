"""Train with verified event splits and training-only normalization."""
import argparse
import json
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset

from .data import CHANNELS, load_manifest, selected_samples
from .model import UNet


class Patches(IterableDataset):
    def __init__(self, rows, field, mean, std):
        self.rows, self.field = rows, field
        self.mean = np.asarray(mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None, None]

    def __iter__(self):
        for _, (image, target, valid, info) in selected_samples(self.rows, self.field):
                if not valid.any():
                    continue
                image = (image - self.mean) / self.std
                image[:, ~valid] = 0
                yield torch.from_numpy(image), torch.from_numpy(target), torch.from_numpy(valid)


def statistics(rows, field, limit=None):
    # Merge per-patch moments, avoiding cancellation from sum-of-squares.
    count, mean, m2 = 0, np.zeros(4), np.zeros(4)
    for index, (_, (image, _, valid, info)) in enumerate(islice(selected_samples(rows, field), limit)):
            if index and index % 500 == 0:
                print(f'Normalization: {index} training patches processed', flush=True)
            values = image[:, valid].astype(np.float64)
            n = values.shape[1]
            if not n:
                continue
            local = values.mean(axis=1)
            delta = local - mean
            total = count + n
            m2 += ((values - local[:, None]) ** 2).sum(axis=1) + delta ** 2 * count * n / total
            mean += delta * n / total
            count = total
    if count < 2:
        raise ValueError("Not enough valid training pixels")
    std = np.sqrt(m2 / count)
    if (std < 1e-8).any():
        raise ValueError("A training channel has zero variance")
    return mean.tolist(), std.tolist()


def epoch(model, loader, device, optimizer=None, limit=None):
    model.train(optimizer is not None)
    tp = fp = fn = pixels = 0
    weighted_loss = 0.0
    for batch_index, (image, target, valid) in enumerate(islice(loader, limit)):
        if batch_index and batch_index % 100 == 0:
            print(f'{"Train" if optimizer is not None else "Validation"}: {batch_index} batches processed', flush=True)
        image, target, valid = image.to(device), target.to(device), valid.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(image)
            bce = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
            probability = logits.sigmoid()[valid]
            truth = target[valid]
            dice = 1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1)
            loss = bce + dice
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        prediction = probability.detach() >= 0.5
        actual = truth.bool()
        tp += int((prediction & actual).sum())
        fp += int((prediction & ~actual).sum())
        fn += int((~prediction & actual).sum())
        n = int(valid.sum())
        pixels += n
        weighted_loss += loss.item() * n
    if not pixels:
        raise ValueError("Split has no usable pixels")
    def ratio(a, b):
        return a / b if b else None
    return {"loss": weighted_loss / pixels, "iou": ratio(tp, tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "tp": tp, "fp": fp, "fn": fn, "valid_pixels": pixels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--event-field", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Only 32 normalization patches and 4 batches per split; not an accuracy evaluation")
    parser.add_argument("--output", type=Path, default=Path("runs/unet"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty; use a new directory for each run")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_manifest(args.manifest)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("Separate train and val events are required")
    print('Computing training-only normalization...', flush=True)
    mean, std = statistics(train, args.event_field, 32 if args.smoke else None)
    loaders = [DataLoader(Patches(r, args.event_field, mean, std),
                          batch_size=args.batch_size, num_workers=0) for r in (train, val)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    args.output.mkdir(parents=True, exist_ok=True)
    run = {"seed": args.seed, "device": str(device), "channels": CHANNELS,
           "mean": mean, "std": std, "manifest": rows, "event_field": args.event_field,
           "epochs": args.epochs, "batch_size": args.batch_size, "threshold": 0.5,
           "torch_version": str(torch.__version__), "smoke_only": args.smoke}
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    best = float("inf")
    for index in range(args.epochs):
        training = epoch(model, loaders[0], device, optimizer, 4 if args.smoke else None)
        validation = epoch(model, loaders[1], device, limit=4 if args.smoke else None)
        result = {"epoch": index + 1, "train": training, "val": validation}
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        if validation["loss"] < best:
            best = validation["loss"]
            torch.save({"model": model.state_dict(), "run": run, "epoch": index + 1},
                       args.output / "best.pt")


if __name__ == "__main__":
    main()
