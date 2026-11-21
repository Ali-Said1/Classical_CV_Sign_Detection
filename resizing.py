import cv2
import numpy as np

IMAGE_SIZE = 64  # output is IMAGE_SIZE x IMAGE_SIZE


def resize(img):
    """Resize to IMAGE_SIZE x IMAGE_SIZE: area averaging when shrinking, cubic when enlarging."""
    s = IMAGE_SIZE
    interp = cv2.INTER_AREA if max(img.shape[:2]) > s else cv2.INTER_CUBIC
    return np.clip(cv2.resize(img, (s, s), interpolation=interp), 0, 255).astype(np.uint8)
