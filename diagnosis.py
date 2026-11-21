import cv2
import numpy as np

# ---- thresholds (change them here) ----
DIAGNOSIS_GRID = 48
DARK_MEDIAN_L = 50.0
LOW_CONTRAST_RANGE = 100.0
GLARE_SCORE = 0.4428
NOISY_FRACTION = 0.12
STREAK_KERNEL = 7
STREAK_THRESHOLD = 60
BLUR_SCORE = 15.0
CONTRAST_FLOOR = 20.0

DEFECTS = ("dark", "glare", "low_contrast", "noisy", "blurry")


def diagnose(img):
    """Scores and boolean flags (is_<defect>) for one BGR image."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab_l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    p2, p98 = np.percentile(gray, [2, 98])
    contrast = float(p98 - p2)
    # blur on a fixed grid, divided by contrast^2 so that dim images are not called blurry just for being dim
    s = DIAGNOSIS_GRID
    interp = cv2.INTER_AREA if max(h, w) > s else cv2.INTER_CUBIC
    lap_var = float(cv2.Laplacian(cv2.resize(
        gray, (s, s), interpolation=interp), cv2.CV_64F).var())
    blur = 1000.0 * lap_var / max(contrast, CONTRAST_FLOOR) ** 2
    # glare: low-saturation share of the image x (1 - contrast)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    glare = float((sat < 40).mean() * (1 - contrast / 255.0))
    # noisy: share of pixels that differ strongly from their k x k median (thin streaks, speckle)
    diff = np.abs(img.astype(np.int16) - cv2.medianBlur(img,
                  STREAK_KERNEL).astype(np.int16)).max(axis=2)
    noisy = float((diff > STREAK_THRESHOLD).mean())
    d = dict(median_l=float(np.median(lab_l)), contrast=contrast,
             blur_score=blur, glare_score=glare, noisy_fraction=noisy)
    d["is_dark"] = d["median_l"] < DARK_MEDIAN_L
    d["is_glare"] = glare > GLARE_SCORE
    d["is_low_contrast"] = contrast < LOW_CONTRAST_RANGE
    d["is_noisy"] = noisy > NOISY_FRACTION
    d["is_blurry"] = blur < BLUR_SCORE
    return d
