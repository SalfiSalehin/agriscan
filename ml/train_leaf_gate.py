"""Train the leaf gate: is this a photo of a plant leaf at all?

The disease model must pick one of its classes for any image, so it cannot say "this is not a
leaf". The gate answers that one question before the disease answer is accepted.

    python -m ml.train_leaf_gate
    python -m ml.train_leaf_gate --max-lab 3000 --max-negatives 2500 --recall-target 0.98

Leaf photos (label 1, any plant):
    data/splits/{train,val,test}.csv    your crop photos, with the split they already have
    data/field/**                       real-world photos of the crops (rice, eggplant ...)
    data/nonleaf/other_crop/**          leaves of other plants
Not a leaf (label 0):
    data/notleaf_general/**             COCO photos and your own screenshots, selfies, rooms ...

A frozen ImageNet MobileNetV3-Small turns each photo into 576 numbers; a logistic regression on
top says leaf or not. Backbone and regression are exported as ONE onnx file that takes the same
preprocessed input as the disease model. The test split is never used to choose anything.
"""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = 224
SPLITS = ("train", "val", "test")


def bucket_split(key: str) -> str:
    """A fixed 70/15/15 split from the file's own name, so it never changes between runs."""
    value = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if value < 70 else "val" if value < 85 else "test"


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


# ------------------------------------------------------------------------------ collecting
def collect_leaves(max_lab: int, rng: random.Random) -> list[dict]:
    items: dict[str, dict] = {}
    roots = [DATA / "raw" / "plantvillage", DATA / "field"]
    lab, unresolved = [], 0
    for split in SPLITS:
        csv_path = DATA / "splits" / f"{split}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"missing {csv_path}")
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                found = next((r / row["path"] for r in roots if (r / row["path"]).is_file()), None)
                if found is None:
                    unresolved += 1
                    continue
                source = "plantvillage" if DATA / "raw" in found.parents else "field"
                lab.append({"path": found, "label": 1, "split": split, "source": source})
    print(f"split lists: {len(lab)} photos found, {unresolved} not found on disk")
    plantvillage = [x for x in lab if x["source"] == "plantvillage"]
    others = [x for x in lab if x["source"] != "plantvillage"]
    if len(plantvillage) > max_lab:
        plantvillage = rng.sample(plantvillage, max_lab)
    for item in plantvillage + others:
        items[str(item["path"].resolve())] = item
    for path in list_images(DATA / "field"):
        key = str(path.resolve())
        if key not in items:
            items[key] = {
                "path": path,
                "label": 1,
                "split": bucket_split(path.name),
                "source": "field",
            }
    for path in list_images(DATA / "nonleaf" / "other_crop"):
        key = str(path.resolve())
        if key not in items:
            items[key] = {
                "path": path,
                "label": 1,
                "split": bucket_split(path.name),
                "source": "other_leaf",
            }
    return list(items.values())


def collect_negatives(max_negatives: int, rng: random.Random) -> list[dict]:
    folder = DATA / "notleaf_general"
    found = []
    for path in list_images(folder):
        rel = path.relative_to(folder)
        source = rel.parts[0] if len(rel.parts) > 1 else "root"
        found.append(
            {"path": path, "label": 0, "split": bucket_split(rel.as_posix()), "source": source}
        )
    mine = [x for x in found if x["source"] == "mine"]
    rest = [x for x in found if x["source"] != "mine"]
    if len(rest) > max_negatives:
        rest = rng.sample(rest, max_negatives)
    return rest + mine


# ------------------------------------------------------------------------------ features
class ImageFolderList(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
        self.transform = transforms.Compose(
            [
                transforms.Resize(round(SIZE * 256 / 224)),
                transforms.CenterCrop(SIZE),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        try:
            with Image.open(self.items[index]["path"]) as image:
                return self.transform(image.convert("RGB")), True
        except Exception:  # a damaged file: dropped later
            return torch.zeros(3, SIZE, SIZE), False


def build_backbone():
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    network = models.mobilenet_v3_small(weights=weights)
    return network.features.eval(), nn.AdaptiveAvgPool2d(1)


@torch.no_grad()
def extract(items, features, pool, device, workers: int, batch: int = 64):
    loader = torch.utils.data.DataLoader(
        ImageFolderList(items), batch_size=batch, num_workers=workers, shuffle=False
    )
    vectors, ok = [], []
    for images, valid in loader:
        out = pool(features(images.to(device))).flatten(1)
        vectors.append(out.cpu())
        ok.extend(valid.tolist())
    return torch.cat(vectors).numpy().astype(np.float32), np.asarray(ok, dtype=bool)


# ------------------------------------------------------------------------------ the classifier
def fit_logistic(x, y, weights, steps: int = 500, l2: float = 1e-3):
    """Weighted logistic regression on standardised features; returns weights in raw space."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(y.astype(np.float32))
    wt = torch.from_numpy(weights.astype(np.float32))
    linear = nn.Linear(x.shape[1], 1)
    optimiser = torch.optim.Adam(linear.parameters(), lr=0.02)
    for _ in range(steps):
        optimiser.zero_grad()
        logits = linear(xt).squeeze(1)
        loss = (
            nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none") * wt
        ).mean()
        loss = loss + l2 * (linear.weight**2).sum()
        loss.backward()
        optimiser.step()
    w = linear.weight.detach().numpy()[0] / std
    b = float(linear.bias.item() - (w * mean).sum())
    return w.astype(np.float32), np.float32(b)


def probabilities(x, w, b):
    return 1.0 / (1.0 + np.exp(-(x @ w + b)))


def choose_threshold(p_val, y_val, recall_target: float):
    """Highest threshold that still keeps `recall_target` of the validation leaves."""
    best, table = 0.05, []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        recall = float((p_val[y_val == 1] >= t).mean())
        reject = float((p_val[y_val == 0] < t).mean())
        table.append((float(t), recall, reject))
        if recall >= recall_target:
            best = float(t)
    return best, table


class Gate(nn.Module):
    def __init__(self, features, pool, w, b):
        super().__init__()
        self.features, self.pool = features, pool
        self.linear = nn.Linear(w.shape[0], 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(w)[None])
            self.linear.bias.fill_(float(b))

    def forward(self, x):
        z = self.pool(self.features(x)).flatten(1)
        return torch.sigmoid(self.linear(z)).squeeze(1)


def export_onnx(gate, path: Path, sample):
    gate = gate.eval().cpu()
    kwargs = {
        "input_names": ["input"],
        "output_names": ["leaf_probability"],
        "dynamic_axes": {"input": {0: "batch"}, "leaf_probability": {0: "batch"}},
        "opset_version": 17,
    }
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    try:
        torch.onnx.export(gate, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:  # an older torch without the dynamo switch
        torch.onnx.export(gate, dummy, str(path), **kwargs)
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = gate(sample).numpy()
    got = session.run(None, {"input": sample.numpy()})[0]
    return float(np.abs(expected - got).max())


# ------------------------------------------------------------------------------ main
def rates(p, items, threshold):
    """Per source: share of leaves accepted, or of non-leaf photos rejected."""
    table = defaultdict(list)
    for prob, item in zip(p, items, strict=True):
        accepted = prob >= threshold
        table[(item["label"], item["source"])].append(accepted if item["label"] else not accepted)
    return {
        f"{'leaf' if k[0] else 'not_leaf'}:{k[1]}": (float(np.mean(v)), len(v))
        for k, v in table.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--max-lab", type=int, default=3000, help="cap on PlantVillage photos")
    parser.add_argument("--max-negatives", type=int, default=2500, help="cap on COCO-like photos")
    parser.add_argument("--recall-target", type=float, default=0.98)
    parser.add_argument("--mine-weight", type=float, default=3.0)
    parser.add_argument(
        "--workers", type=int, default=2, help="use 0 if Windows error 1455 appears"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = collect_leaves(args.max_lab, rng) + collect_negatives(args.max_negatives, rng)
    counts = defaultdict(int)
    for item in items:
        counts[(item["label"], item["source"], item["split"])] += 1
    print("photos by (leaf?, source, split):")
    for key in sorted(counts):
        print("  ", key, counts[key])
    if not any(i["label"] == 0 for i in items) or not any(i["label"] == 1 for i in items):
        raise SystemExit("need both leaf and not-leaf photos")

    features, pool = build_backbone()
    features = features.to(device)
    began = time.time()
    x, ok = extract(items, features, pool.to(device), device, args.workers)
    print(
        f"features for {len(items)} photos in {time.time() - began:.0f}s; "
        f"{int((~ok).sum())} unreadable dropped"
    )
    items = [i for i, good in zip(items, ok, strict=True) if good]
    x = x[ok]
    y = np.array([i["label"] for i in items])
    split = np.array([i["split"] for i in items])
    source = np.array([i["source"] for i in items])
    for name in SPLITS:
        if not ((split == name) & (y == 0)).any() or not ((split == name) & (y == 1)).any():
            raise SystemExit(f"the {name} split lacks leaf or non-leaf photos")

    train = split == "train"
    weights = np.ones(len(items), dtype=np.float32)
    weights[(y == 1) & train] = 0.5 / max(1, ((y == 1) & train).sum()) * train.sum()
    weights[(y == 0) & train] = 0.5 / max(1, ((y == 0) & train).sum()) * train.sum()
    weights[source == "mine"] *= args.mine_weight
    w, b = fit_logistic(x[train], y[train], weights[train])

    p = probabilities(x, w, b)
    val = split == "val"
    threshold, table = choose_threshold(p[val], y[val], args.recall_target)
    print("\nvalidation: threshold, leaves kept, non-leaf photos rejected")
    for t, recall, reject in table:
        mark = "  <- chosen" if t == threshold else ""
        print(f"  {t:.2f}  {recall:6.1%}  {reject:6.1%}{mark}")

    test = split == "test"
    test_items = [i for i, flag in zip(items, test, strict=True) if flag]
    result = rates(p[test], test_items, threshold)
    print(f"\nTEST (never used to choose anything), threshold {threshold:.2f}:")
    for name in sorted(result):
        share, n = result[name]
        what = "accepted" if name.startswith("leaf") else "rejected"
        print(f"  {name:28s} {share:6.1%} {what}   ({n} photos)")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "agriscan_leafgate.onnx"
    sample_items = [i for i in items if i["split"] == "val"][:16]
    sample = next(iter(torch.utils.data.DataLoader(ImageFolderList(sample_items), batch_size=16)))[
        0
    ]
    gate = Gate(features.cpu(), pool.cpu(), w, b)
    difference = export_onnx(gate, onnx_path, sample)
    print(
        f"\nonnx written: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB), "
        f"largest difference to PyTorch {difference:.2e}"
    )
    if difference > 1e-3:
        raise SystemExit("onnx output differs from PyTorch: not writing the metadata")
    meta = {
        "format_version": 1,
        "model_file": onnx_path.name,
        "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "input": {"name": "input", "size": SIZE, "mean": MEAN, "std": STD},
        "output": {"name": "leaf_probability"},
        "threshold": threshold,
        "threshold_rule": (
            f"highest threshold keeping {args.recall_target:.0%} of validation leaves"
        ),
        "backbone": "MobileNetV3-Small, ImageNet weights, frozen, plus a logistic regression",
        "seed": args.seed,
        "test_results": {k: {"share": v[0], "photos": v[1]} for k, v in result.items()},
    }
    (out_dir / "agriscan_leafgate.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("metadata written. Copy both files next to the disease model's files.")


if __name__ == "__main__":
    main()
