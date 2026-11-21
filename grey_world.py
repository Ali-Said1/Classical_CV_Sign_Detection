import cv2
import numpy as np

# ---- settings (change them here) ----
# fraction of the colour cast that is removed (0 = off, 1 = full grey-world)
GREY_WORLD_STRENGTH = 0.5
# width of the border strip (fraction of the image side) used to measure the cast
GREY_WORLD_BORDER = 1 / 6


def grey_world(img):
    """Partial grey-world colour correction in Lab.

    The colour cast is estimated on a border strip (mostly background, the sign sits in the middle) as the
    mean offset of the a/b channels from neutral, and GREY_WORLD_STRENGTH of it is removed. A full
    grey-world (strength 1) would bleach the red and blue of the signs, so only part of the cast is removed.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(int(h * GREY_WORLD_BORDER + 1e-9), 1)
    border = np.ones((h, w), bool)
    border[b:h - b, b:w - b] = False
    for ch in (1, 2):
        lab[..., ch] -= GREY_WORLD_STRENGTH * \
            (lab[..., ch][border].mean() - 128.0)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
