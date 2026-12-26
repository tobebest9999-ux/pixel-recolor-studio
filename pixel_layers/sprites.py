import random

import numpy as np
from PIL import Image, ImageDraw

SIZE = 64


def compose(parts):
    pixels = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    labels = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for category, layer in parts:
        alpha = layer[:, :, 3]
        if np.any((alpha != 0) & (alpha != 255)):
            raise ValueError("Training layers must have binary alpha.")
        painted = alpha == 255
        pixels[painted] = layer[painted]
        labels[painted] = category
    return pixels, labels


def translate(array, dx, dy):
    """Translate without wrapping pixels around the canvas."""
    shifted = np.zeros_like(array)
    height, width = array.shape[:2]
    x1, y1 = max(0, dx), max(0, dy)
    x2, y2 = min(width, width + dx), min(height, height + dy)
    shifted[y1:y2, x1:x2] = array[y1 - dy:y2 - dy, x1 - dx:x2 - dx]
    return shifted


def drawing(paint):
    canvas = Image.new("RGBA", (SIZE, SIZE))
    paint(ImageDraw.Draw(canvas))
    return np.array(canvas)


def original_sprite(index):
    """Original front-facing characters for a separate evaluation set."""
    rng = random.Random(1903 + index)
    shadow = (48, 36, 45)
    skin, skin_shade = rng.choice([
        ((230, 173, 135), (171, 105, 88)),
        ((166, 105, 75), (114, 63, 59)),
        ((247, 203, 171), (197, 138, 114)),
        ((204, 143, 101), (146, 90, 75)),
    ])
    hair_color, hair_glint = rng.choice([
        ((94, 56, 31), (151, 99, 63)),
        ((55, 53, 75), (106, 97, 132)),
        ((176, 121, 55), (230, 177, 94)),
        ((116, 55, 48), (173, 90, 76)),
    ])
    cloth, cloth_light = rng.choice([
        ((50, 101, 118), (89, 156, 152)),
        ((107, 75, 123), (154, 112, 158)),
        ((148, 66, 64), (206, 107, 89)),
        ((64, 103, 78), (111, 157, 109)),
        ((166, 126, 53), (215, 162, 87)),
    ])
    pants = rng.choice([(61, 59, 79), (88, 79, 72), (73, 69, 91)])
    boot = rng.choice([(88, 57, 45), (64, 62, 68), (84, 69, 109)])
    cut, coat, sole = index % 4, (index // 4) % 3, (index // 3) % 2

    def body(draw):
        draw.polygon([(26,24),(26,18),(29,15),(35,15),(38,18),(38,24),
                      (36,29),(34,30),(34,34),(43,35),(45,44),(42,48),(40,48),
                      (38,44),(38,57),(35,60),(32,60),(31,54),(30,60),
                      (26,60),(24,58),(24,45),(21,48),(19,47),(18,43),
                      (21,35),(29,33),(29,30),(26,28)], fill=shadow)
        draw.polygon([(27,19),(29,16),(35,16),(37,20),(38,23),(37,26),(35,29),
                      (33,29),(33,33),(29,33),(30,29),(27,27)], fill=skin)
        draw.line([(29,29),(34,29),(35,28)], fill=skin_shade)
        draw.line([(21,38),(20,44),(21,46)], fill=skin, width=2)
        draw.line([(42,38),(43,44),(42,46)], fill=skin, width=2)
        draw.rectangle((25, 39, 30, 56), fill=pants)
        draw.rectangle((33, 39, 37, 56), fill=pants)
        draw.point((29, 24), fill=shadow)
        draw.point((34, 24), fill=shadow)
        draw.line((31, 26, 32, 26), fill=skin_shade)

    def jacket(draw):
        end = 40 + coat
        outline = [(28,31),(30,33),(33,33),(35,31),(41,33),(43,37),(41,40),
                   (38,39),(38,end),(25,end),(25,39),(21,40),(20,37),(23,33)]
        draw.polygon(outline, fill=cloth, outline=shadow)
        draw.line([(24,34),(27,33),(30,35),(33,35),(36,33),(40,34)], fill=cloth_light)
        if coat == 1:
            draw.line((31, 36, 31, end - 1), fill=cloth_light)
        if coat == 2:
            draw.rectangle((34, 37, 36, 38), fill=cloth_light)

    def shoes(draw):
        y = 55 - sole
        draw.polygon([(25,y),(30,y),(31,y+3),(31,60),(24,60),(23,59),(23,57),(25,57)],
                     fill=boot, outline=shadow)
        draw.polygon([(33,y),(38,y),(38,57),(40,57),(40,59),(38,60),(32,60),(32,58)],
                     fill=boot, outline=shadow)
        draw.line((24, 58, 28, 58), fill=(143, 112, 94))
        draw.line((35, 58, 39, 58), fill=(143, 112, 94))

    def hair(draw):
        top = 13 - (cut in (1, 3))
        outline = [(25,18),(26,15),(29,top),(35,top),(38,15),(39,19),
                   (39,25+cut),(37,24+cut),(36,21),(34,20),(33,18),(31,21),
                   (29,21),(27,23),(26,25+cut),(24,24+cut),(24,19)]
        draw.polygon(outline, fill=hair_color, outline=shadow)
        draw.line([(26,17),(29,15),(34,top+1),(36,top+2)], fill=hair_glint)
        if cut == 1:
            draw.line([(34,13),(36,11),(39,11),(41,14),(41,20)], fill=shadow, width=2)
        if cut == 2:
            draw.line([(25,21),(24,27),(22,31)], fill=hair_color, width=2)
        if cut == 3:
            draw.line([(38,18),(40,24),(40,30),(42,33)], fill=hair_color, width=2)

    pixels, labels = compose([
        (1, drawing(body)), (4, drawing(shoes)), (3, drawing(jacket)), (2, drawing(hair)),
    ])
    dx = rng.randint(-2, 2)
    dy = rng.randint(-2, 2)
    return translate(pixels, dx, dy), translate(labels, dx, dy)
