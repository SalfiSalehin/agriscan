"""Serve the exported ONNX model: preprocessing, calibration, crop choice, the "not sure" rule.

No torch and no web framework in here, so it is easy to test. The preprocessing reproduces
ml.transforms.build_eval_transform exactly (resize the shorter side to 256 with PIL bilinear,
centre-crop 224, scale to 0-1, ImageNet mean/std).

The "not sure" rule. The threshold in the model's meta file was chosen on images the model should
not recognise, using the probability over ALL classes. So the confidence here is always the
probability among all classes of the answer given, also when the user picked the crop first:
- picked crop: the answer is the best class of that crop. Its all-class probability can only be
  lower than or equal to the overall top probability, so wrong answers on unfamiliar images are
  not more likely than without the pick, and a wrong crop pick ends up as "unsure".
- no crop given: the answer is the overall top class.

The leaf gate. If agriscan_leafgate.onnx/.json sit next to the disease model, a small second model
(`LeafGate`) says how likely the photo is a plant leaf at all; below its threshold the answer
becomes "unsure" and the result is flagged `not_leaf`. It reads the same preprocessed image.
Without those files nothing is rejected, unless colour_checks=True asks for the simple colour
checks below as a stand-in.

The colour checks. The model must pick one of its classes for any image, and it can be very sure
about a picture that is not a leaf at all (a document, a face, a screenshot). So before an
answer is accepted, `plant_fraction` measures how much of the centre crop is clearly green
(yellow-green to green). Below MIN_PLANT_FRACTION the answer becomes
"unsure" and the result is flagged `not_leaf`. This is a coarse colour test, not a leaf detector:
it rejects documents, faces, screens and plain objects, but not a green object that is not a leaf.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_META_FORMAT = 1
EVAL_RESIZE_RATIO = 256 / 224
MIN_PLANT_FRACTION = 0.08  # share of the centre crop that must be clearly green
MIN_DETAIL = 8.0  # smallest spread of brightness (0-255) in the centre crop: a flat picture has ~0


# ------------------------------------------------------------------------------ preprocessing
def resize_shorter_side(image: Image.Image, target: int) -> Image.Image:
    """torchvision.transforms.Resize(target) for a PIL image."""
    width, height = image.size
    short, long = (width, height) if width <= height else (height, width)
    if short == target:
        return image
    new_short, new_long = target, int(target * long / short)
    new_size = (new_short, new_long) if width <= height else (new_long, new_short)
    return image.resize(new_size, Image.Resampling.BILINEAR)


def center_crop(image: Image.Image, size: int) -> Image.Image:
    """torchvision.transforms.CenterCrop(size) for a PIL image at least `size` wide and tall."""
    width, height = image.size
    left = int(round((width - size) / 2.0))
    top = int(round((height - size) / 2.0))
    return image.crop((left, top, left + size, top + size))


def preprocess(image: Image.Image, size: int, mean, std) -> np.ndarray:
    """RGB PIL image -> float32 array of shape (1, 3, size, size) for the model."""
    resized = resize_shorter_side(image.convert("RGB"), round(size * EVAL_RESIZE_RATIO))
    pixels = np.asarray(center_crop(resized, size), dtype=np.uint8).astype(np.float32)
    pixels = pixels / np.float32(255.0)
    pixels = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)


def detail(image: Image.Image, size: int = 224) -> float:
    """Spread (standard deviation) of brightness in the model's centre crop.

    A plain colour fill, a gradient or a blank wall has almost none; a leaf photo always has
    some (veins, edges, spots, the leaf against its background).
    """
    resized = resize_shorter_side(image.convert("RGB"), round(size * EVAL_RESIZE_RATIO))
    grey = np.asarray(center_crop(resized, size).convert("L"), dtype=np.float32)
    return float(grey.std())


def plant_fraction(image: Image.Image, size: int = 224) -> float:
    """Share (0-1) of the model's centre crop that is clearly green.

    Uses PIL's HSV (all channels 0-255): hue 28-100 is about 40-140 degrees (yellow-green to
    green), saturation at least 50 and value at least 40. Skin, wood, sepia, red, grey, black and
    white are left out, so they do not count as leaf. A healthy or spotted leaf almost always
    has a green part; a leaf that is entirely brown would not pass.
    """
    resized = resize_shorter_side(image.convert("RGB"), round(size * EVAL_RESIZE_RATIO))
    hsv = np.asarray(center_crop(resized, size).convert("HSV"))
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((hue >= 28) & (hue <= 100) & (sat >= 50) & (val >= 40)).mean())


# ------------------------------------------------------------------------------ decision rule
def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def crop_of(class_id: str) -> str:
    return class_id.split("_")[0]


def crop_table(class_ids) -> dict[str, list[int]]:
    """crop id -> indices of its classes, e.g. 'tomato' -> [12, 13, ...]."""
    table: dict[str, list[int]] = {}
    for i, class_id in enumerate(class_ids):
        table.setdefault(crop_of(class_id), []).append(i)
    return table


def decide(logits, class_ids, temperature, threshold, crop=None, top_k: int = 3) -> dict:
    """Turn one image's logits into the answer. Raises ValueError for an unknown crop."""
    probs = softmax(logits, temperature)
    crops = crop_table(class_ids)
    if crop is None:
        candidates = np.arange(len(class_ids))
    elif crop in crops:
        candidates = np.asarray(crops[crop])
    else:
        raise ValueError(f"unknown crop {crop!r}")
    order = candidates[np.argsort(-probs[candidates], kind="stable")][:top_k]
    confidence = float(probs[order[0]])
    status = "ok" if confidence >= threshold else "unsure"
    overall = int(np.argmax(probs))
    suggested = None
    if crop is not None and crop_of(class_ids[overall]) != crop and probs[overall] >= threshold:
        suggested = crop_of(class_ids[overall])  # the photo looks like another crop
    return {
        "status": status,
        "diagnosis": class_ids[order[0]] if status == "ok" else None,
        "confidence": round(confidence, 4),
        "threshold": float(threshold),
        "predictions": [
            {
                "class_id": class_ids[i],
                "crop": crop_of(class_ids[i]),
                "probability": round(float(probs[i]), 4),
            }
            for i in order
        ],
        "suggested_crop": suggested,
    }


# ------------------------------------------------------------------------------ the leaf gate
class LeafGate:
    """A second ONNX model: probability (0-1) that the photo is a leaf of any plant."""

    def __init__(self, session, meta: dict):
        self.session = session
        self.meta = meta
        self.threshold = float(meta["threshold"])
        self.input_name = meta["input"]["name"]
        self.mean, self.std = meta["input"]["mean"], meta["input"]["std"]
        self.size = int(meta["input"]["size"])

    @classmethod
    def from_files(cls, meta_path, threads: int = 1, verify_hash: bool = True) -> "LeafGate":
        meta_path = Path(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != SUPPORTED_META_FORMAT:
            raise ValueError(
                f"unsupported leaf gate metadata format: {meta.get('format_version')!r}"
            )
        model_path = meta_path.parent / meta["model_file"]
        if not model_path.is_file():
            raise FileNotFoundError(f"Leaf gate model not found next to its metadata: {model_path}")
        if verify_hash:
            actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual != meta["sha256"]:
                raise ValueError(f"{model_path.name} does not match the hash in {meta_path.name}.")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        return cls(session, meta)

    def probability(self, batch: np.ndarray) -> float:
        return float(np.asarray(self.session.run(None, {self.input_name: batch})[0]).reshape(-1)[0])


# ------------------------------------------------------------------------------ the classifier
class Classifier:
    """An ONNX Runtime session plus the metadata that says how to use it."""

    def __init__(
        self, session, meta: dict, gate: "LeafGate | None" = None, colour_checks: bool = False
    ):
        self.session = session
        self.meta = meta
        self.gate = gate
        self.colour_checks = colour_checks
        if gate is not None and (
            list(gate.mean) != list(meta["input"]["mean"])
            or list(gate.std) != list(meta["input"]["std"])
            or gate.size != int(meta["input"]["size"])
        ):
            raise ValueError("the leaf gate expects a different input than the disease model")
        self.class_ids = list(meta["output"]["class_ids"])
        self.size = int(meta["input"]["size"])
        self.mean, self.std = meta["input"]["mean"], meta["input"]["std"]
        self.input_name = meta["input"]["name"]
        calibration = meta["calibration"]
        self.temperature = float(calibration["temperature"])
        self.threshold = float(calibration["confidence_threshold"])
        self.calibrated = "not calibrated" not in str(calibration.get("threshold_source", ""))
        self.crops = sorted(crop_table(self.class_ids))
        self.run_name = meta.get("source_run", "unknown")
        self.sha256 = meta.get("sha256", "")

    @classmethod
    def from_files(
        cls, meta_path, threads: int = 2, verify_hash: bool = True, colour_checks: bool = False
    ) -> "Classifier":
        meta_path = Path(meta_path)
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Model metadata not found: {meta_path}. Run `python -m ml.export_onnx --run ...`."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != SUPPORTED_META_FORMAT:
            raise ValueError(f"unsupported model metadata format: {meta.get('format_version')!r}")
        model_path = meta_path.parent / meta["model_file"]
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found next to its metadata: {model_path}")
        if verify_hash:
            actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual != meta["sha256"]:
                raise ValueError(
                    f"{model_path.name} does not match the hash in {meta_path.name}. "
                    "Re-run the export so both files come from the same run."
                )
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        gate_meta = meta_path.parent / "agriscan_leafgate.json"
        gate = (
            LeafGate.from_files(gate_meta, verify_hash=verify_hash) if gate_meta.is_file() else None
        )
        if session.get_inputs()[0].name != meta["input"]["name"]:
            raise ValueError("the model's input name differs from its metadata")
        if session.get_outputs()[0].shape[-1] != len(meta["output"]["class_ids"]):
            raise ValueError("the model's output size differs from the class list in its metadata")
        return cls(session, meta, gate, colour_checks)

    def predict(self, image: Image.Image, crop: str | None = None, top_k: int = 3) -> dict:
        began = time.perf_counter()
        batch = preprocess(image, self.size, self.mean, self.std)
        prepared = time.perf_counter()
        logits = self.session.run(None, {self.input_name: batch})[0][0]
        finished = time.perf_counter()
        result = decide(logits, self.class_ids, self.temperature, self.threshold, crop, top_k)
        if self.gate is not None:
            leaf_probability = self.gate.probability(batch)
            result["leaf_probability"] = round(leaf_probability, 3)
            result["not_leaf"] = leaf_probability < self.gate.threshold
        elif self.colour_checks:  # no gate: the simple colour checks, only when asked for
            fraction = plant_fraction(image, self.size)
            spread = detail(image, self.size)
            result["plant_fraction"] = round(fraction, 3)
            result["detail"] = round(spread, 1)
            result["not_leaf"] = fraction < MIN_PLANT_FRACTION or spread < MIN_DETAIL
        else:
            result["not_leaf"] = False
        if result["not_leaf"]:
            result["status"] = "unsure"
            result["diagnosis"] = None
        result["timing_ms"] = {
            "preprocess": round((prepared - began) * 1000, 1),
            "inference": round((finished - prepared) * 1000, 1),
        }
        return result

    def info(self) -> dict:
        return {
            "run": self.run_name,
            "arch": self.meta.get("arch"),
            "sha256": self.sha256[:12],
            "classes": self.class_ids,
            "crops": self.crops,
            "image_size": self.size,
            "temperature": self.temperature,
            "threshold": self.threshold,
            "calibrated": self.calibrated,
            "leaf_gate": self.gate is not None,
        }
