
import numpy as np

from diagnosis import DEFECTS, diagnose


def defect_error_table(images, wrong):
    """
    Calculate error rates for images with/without each diagnosed defect.

    Args:
        images: Iterable of images (NumPy arrays).
        wrong: Boolean array indicating whether each prediction is wrong.
    """
    images = list(images)
    wrong = np.asarray(wrong, dtype=bool)

    if len(images) != len(wrong):
        raise ValueError("images and wrong must have the same length")

    diag = [diagnose(img) for img in images]

    rows = []

    for d in DEFECTS:
        flag = np.array([x[f"is_{d}"] for x in diag])

        rows.append({
            "defect": d,
            "share_of_images": float(flag.mean()),
            "error_if_flagged": float(wrong[flag].mean())
            if flag.any() else float("nan"),
            "error_if_not": float(wrong[~flag].mean())
            if (~flag).any() else float("nan"),
        })

    anyd = np.array([
        any(x[f"is_{d}"] for d in DEFECTS)
        for x in diag
    ])

    rows.append({
        "defect": "any defect",
        "share_of_images": float(anyd.mean()),
        "error_if_flagged": float(wrong[anyd].mean())
        if anyd.any() else float("nan"),
        "error_if_not": float(wrong[~anyd].mean())
        if (~anyd).any() else float("nan"),
    })

    return rows
