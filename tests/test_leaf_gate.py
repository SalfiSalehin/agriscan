"""The colour check that stops non-leaf pictures from getting a disease name."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.inference import (
    MIN_DETAIL,
    MIN_PLANT_FRACTION,
    Classifier,
    LeafGate,
    detail,
    plant_fraction,
)


def _document() -> Image.Image:
    image = Image.new("RGB", (600, 420), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle([150, 100, 450, 125], fill=(40, 120, 80))
    for y in range(150, 320, 14):
        draw.line([120, y, 480, y], fill=(30, 30, 30), width=2)
    return image


def _face_like() -> Image.Image:
    image = Image.new("RGB", (400, 300), (120, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse([100, 40, 300, 280], fill=(170, 150, 130))
    draw.rectangle([0, 0, 100, 300], fill=(10, 10, 10))
    return image


def _leaf(colour, spots=False) -> Image.Image:
    image = Image.new("RGB", (256, 256), (140, 140, 140))
    draw = ImageDraw.Draw(image)
    draw.ellipse([30, 30, 226, 226], fill=colour)
    if spots:
        for i in range(5):
            x, y = 60 + i * 30, 100 + (i % 2) * 40
            draw.ellipse([x, y, x + 25, y + 25], fill=(100, 60, 20))
    return image


def test_document_and_face_like_images_are_not_a_leaf():
    assert plant_fraction(_document()) < MIN_PLANT_FRACTION
    assert plant_fraction(_face_like()) < MIN_PLANT_FRACTION


def test_plain_colours_are_not_a_leaf():
    for colour in [(250, 250, 250), (15, 15, 15), (60, 100, 200), (224, 172, 150), (150, 100, 50)]:
        assert plant_fraction(Image.new("RGB", (300, 300), colour)) < MIN_PLANT_FRACTION


def test_green_and_spotted_leaves_pass():
    for image in [_leaf((60, 130, 50)), _leaf((170, 190, 60)), _leaf((60, 130, 50), spots=True)]:
        assert plant_fraction(image) >= MIN_PLANT_FRACTION


def test_flat_green_picture_has_no_detail_but_leaves_do():
    flat = Image.new("RGB", (300, 300), (60, 130, 50))
    assert plant_fraction(flat) >= MIN_PLANT_FRACTION  # green enough on colour alone
    assert detail(flat) < MIN_DETAIL  # but nothing to see: not a leaf photo
    for image in [_leaf((60, 130, 50)), _leaf((170, 190, 60)), _leaf((60, 130, 50), spots=True)]:
        assert detail(image) >= MIN_DETAIL


# ------------------------------------------------------------------ the trained leaf gate
IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


class FakeSession:
    """Answers like an onnx session: always the same output."""

    def __init__(self, output):
        self.output = np.asarray(output, dtype=np.float32)

    def run(self, names, feed):
        return [self.output]


def _meta():
    return {
        "input": {"name": "input", "size": 224, **IMAGENET},
        "output": {"class_ids": ["tomato_a", "tomato_b"]},
        "calibration": {"temperature": 1.0, "confidence_threshold": 0.5},
    }


def _gate(threshold=0.5, probability=0.9, **override):
    meta = {"threshold": threshold, "input": {"name": "input", "size": 224, **IMAGENET}}
    meta["input"].update(override)
    return LeafGate(FakeSession([probability]), meta)


def _classifier(gate, colour_checks=False):
    # one confident answer: logits strongly favour class 0
    return Classifier(FakeSession([[10.0, 0.0]]), _meta(), gate, colour_checks)


def test_gate_says_not_a_leaf_even_for_a_confident_disease_answer():
    result = _classifier(_gate(probability=0.1)).predict(_leaf((60, 130, 50)))
    assert result["not_leaf"] is True
    assert result["status"] == "unsure" and result["diagnosis"] is None
    assert result["leaf_probability"] == 0.1


def test_gate_lets_a_leaf_through():
    result = _classifier(_gate(probability=0.9)).predict(_leaf((60, 130, 50)))
    assert result["not_leaf"] is False
    assert result["status"] == "ok" and result["diagnosis"] == "tomato_a"


def test_gate_replaces_the_colour_checks():
    # a flat white picture fails the colour checks, but the gate has the last word when present
    white = Image.new("RGB", (300, 300), (250, 250, 250))
    assert _classifier(_gate(probability=0.9)).predict(white)["not_leaf"] is False
    assert _classifier(None, colour_checks=True).predict(white)["not_leaf"] is True


def test_gate_with_a_different_input_is_refused():
    with pytest.raises(ValueError):
        _classifier(_gate(size=256))
    with pytest.raises(ValueError):
        _classifier(_gate(mean=[0.5, 0.5, 0.5]))


def test_without_a_gate_nothing_is_rejected_unless_colour_checks_are_asked_for():
    flat = Image.new("RGB", (320, 240), (10, 120, 30))  # flat picture, like many test images
    result = _classifier(None).predict(flat)
    assert result["not_leaf"] is False and result["status"] == "ok"
    assert _classifier(None, colour_checks=True).predict(flat)["not_leaf"] is True
