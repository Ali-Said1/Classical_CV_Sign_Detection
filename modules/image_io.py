import cv2
import numpy as np


def read_image(path):
    """Read an image as 3-channel BGR uint8; None if the file cannot be decoded."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
    return img if img is not None and img.size else None
