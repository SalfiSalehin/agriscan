"""The colour check that stops non-leaf pictures from getting a disease name."""

from PIL import Image, ImageDraw

from app.inference import MIN_PLANT_FRACTION, plant_fraction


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
