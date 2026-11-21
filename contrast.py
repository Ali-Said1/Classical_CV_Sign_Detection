import cv2
import numpy as np


def clahe_l(img):
    """Contrast-limited adaptive histogram equalisation of the lightness channel only."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def gamma(img):
    """Automatic gamma so that the mean brightness moves towards mid-grey."""
    mean = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255.0
    if mean < 1e-6:
        return img
    g = float(np.clip(np.log(0.5) / np.log(mean + 1e-6), 0.7, 1.4))
    table = np.array([np.clip(((i / 255.0) ** g) * 255.0, 0, 255)
                     for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)
