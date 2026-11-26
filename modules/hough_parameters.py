import sys
import glob
import os
import json
import cv2 as cv
import numpy as np

# Decision: crop class 0 and 1 if the first model predicts either of them, so we crop circles with the Hough circle transform.

# Paths are built from the repository root so it works from any working directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'Training Set')

# Tunable parameters (tune these by analysing the two image sets)
SIZE = 128                          # fixed size every image is letterboxed to before Hough
BLUR_CANDIDATES = [3, 5, 7, 9]      # odd median-blur sizes tried on every image (the best one is kept per image)
DP = 1.5                            # accumulator resolution ratio (recommended >= 1.5 for HOUGH_GRADIENT_ALT)
MIN_DIST_RATIO = 3                  # minDist = rows / MIN_DIST_RATIO - the minimum distance between detected circle centers
HOUGH_PARAM1 = 200                  # Canny high threshold for HOUGH_GRADIENT_ALT
HOUGH_PARAM2 = 0.75                 # normalized circularity threshold in (0, 1] for HOUGH_GRADIENT_ALT
MIN_RADIUS = 15                     # Smallest allowed circle radius in pixels
MAX_RADIUS = 45                     # Largest allowed circle radius in pixels
PAD = 5                             # extra pixels around each crop
RADIUS_MARGIN_MIN = 0.03            # subtracted from the lower bound
RADIUS_MARGIN_MAX = 0.02            # added to the upper bound 

FAILED_FILE = os.path.join(BASE_DIR, 'failed_images.txt')                       # images where Hough found no circle
PARAMS_FILE = os.path.join(BASE_DIR, 'hough_params.json')                       # calibrated values saved by --calibrate, loaded by the pipeline

CALIB_FOLDERS = [os.path.join(DATA_DIR, '0'), os.path.join(DATA_DIR, '1')]      # or one class at a time


# ===================== circle work =====================

class CircleDetector:
    '''per-image preprocessing and circle detection, cropping and display'''

    def __init__(self, min_radius=MIN_RADIUS, max_radius=MAX_RADIUS):
        self.min_radius = min_radius
        self.max_radius = max_radius

    # ===================== public =====================

    @classmethod
    def from_params(cls, params):
        '''builds a detector from a calibration params dict (the one returned by Calibrator.calibrate or loaded from PARAMS_FILE)'''
        return cls(min_radius=int(params['MIN_RADIUS_RATIO'] * SIZE),
                   max_radius=int(params['MAX_RADIUS_RATIO'] * SIZE))

    @staticmethod
    def _letterbox(img, size=SIZE):
        '''scales uniformly to fit inside size x size and pads borders so circles are not distorted into ellipses'''
        h, w = img.shape[:2]
        scale = size / max(h, w)
        new_w = max(int(round(w * scale)), 1)
        new_h = max(int(round(h * scale)), 1)
        resized = cv.resize(img, (new_w, new_h))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        pad_right = size - new_w - pad_x
        pad_bottom = size - new_h - pad_y
        padded = cv.copyMakeBorder(
            resized, pad_y, pad_bottom, pad_x, pad_right, cv.BORDER_REPLICATE
        )
        return padded, scale, pad_x, pad_y

    @staticmethod
    def load_gray(path):
        '''reads an image as gray, letterboxed to the fixed size (no blur, the detector chooses it per image)'''
        img = cv.imread(path, cv.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Could not read image: {path}')
        return CircleDetector._letterbox(img, SIZE)[0]

    def detect(self, raw_gray, rmin=None, rmax=None):
        '''tries every blur size with and without sharpening on this image and keeps the highest-scoring circle; returns the circle in HoughCircles format, or None'''
        rmin = self.min_radius if rmin is None else rmin
        rmax = self.max_radius if rmax is None else rmax
        best = None
        for k in BLUR_CANDIDATES:
            for sharp in (False, True):
                g = cv.medianBlur(raw_gray, k)
                if sharp:
                    g = self._sharpen(g)
                res = self._scan(g, rmin, rmax)
                if res and (best is None or res[0] > best[0]):   # strict '>' so ties keep the first option (deterministic)
                    best = res
        return None if best is None else best[1]

    @staticmethod
    def crop_circle(img, x, y, r, pad=PAD):
        '''extracts a rectangular crop around a detected circle (falls back to img if empty)'''
        h, w = img.shape[:2]
        x0, y0 = max(x - r - pad, 0), max(y - r - pad, 0)   # top-left corner
        x1, y1 = min(x + r + pad, w), min(y + r + pad, h)   # bottom-right corner
        if x1 <= x0 or y1 <= y0:
            return img
        return img[y0:y1, x0:x1]

    def process(self, source, inner_ratio=None, display=True):
        '''loads an image, detects the circle and crops it in original coordinates; falls back to [src] on miss, or None if the image can't be opened'''
        if isinstance(source, np.ndarray):
            src = source
        else:
            src = cv.imread(str(source), cv.IMREAD_COLOR)
        if src is None:
            return None

        # Letterbox to fixed square size without distorting aspect ratio
        padded, scale, pad_x, pad_y = self._letterbox(src, SIZE)

        # Gray (blur and sharpening are chosen per image inside detect)
        gray = cv.cvtColor(padded, cv.COLOR_BGR2GRAY)

        circles = self.detect(gray)

        detected = src.copy() if display else None
        crops = []

        if circles is not None:
            thickness = max(int(round(2 / scale)), 1)
            pad_orig = max(int(round(PAD / scale)), 1)
            for x, y, r in circles[0]:
                ox = int(round((float(x) - pad_x) / scale))
                oy = int(round((float(y) - pad_y) / scale))
                orad = max(int(round(float(r) / scale)), 1)
                if display:
                    cv.circle(detected, (ox, oy), 1, (255, 0, 255), thickness)       # center
                    cv.circle(detected, (ox, oy), orad, (255, 0, 255), thickness)    # outline
                if inner_ratio is None:
                    crops.append(self.crop_circle(src, ox, oy, orad, pad=pad_orig))
                else:
                    half = int(round(inner_ratio * orad))
                    h, w = src.shape[:2]
                    x0, y0 = max(ox - half, 0), max(oy - half, 0)
                    x1, y1 = min(ox + half, w), min(oy + half, h)
                    ok = (x1 - x0 >= 4) and (y1 - y0 >= 4)
                    crops.append(src[y0:y1, x0:x1] if ok else src)
        else:
            if display:
                print('No circles detected')
            crops.append(src)

        return src, detected, crops

    @staticmethod
    def show(src, detected, crops):
        '''shows original | detected circles | crops in one window'''
        # Build one combined image
        DISPLAY_HEIGHT = 400

        original_display = CircleDetector._resize_to_height(src, DISPLAY_HEIGHT)
        detected_display = CircleDetector._resize_to_height(detected, DISPLAY_HEIGHT)

        crop_displays = [CircleDetector._resize_to_height(c, DISPLAY_HEIGHT) for c in crops]

        # Combine the original, detection result and crops
        panels = [original_display, detected_display] + crop_displays
        combined = np.hstack(panels)

        cv.imshow("original | detected circles | cropped", combined)

        # Wait for a key press before closing the window
        cv.waitKey(0)
        cv.destroyAllWindows()

    # ===================== private =====================

    @staticmethod
    def _score_circle(gray, x, y, r):
        '''grayscale-only geometric score: prefers darker border ring around a brighter interior and larger valid outer circles'''
        h, w = gray.shape[:2]
        Y, X = np.ogrid[:h, :w]
        dist = np.hypot(X - x, Y - y)
        inner = dist <= 0.65 * r
        ring = (dist >= 0.85 * r) & (dist <= 1.08 * r)
        if not inner.any() or not ring.any():
            return -1e9
        contrast = float(np.median(gray[inner])) - float(np.median(gray[ring]))
        ring_weight = 1.0 if contrast > 0.0 else 0.5
        return ring_weight * (float(r) / float(SIZE)) + 0.005 * float(np.clip(contrast, -20.0, 60.0))

    def _scan(self, gray, rmin, rmax, param1=HOUGH_PARAM1, param2=HOUGH_PARAM2):
        '''single HOUGH_GRADIENT_ALT pass per preprocessed image; scores all candidates and returns (score, best circle) or None'''
        c = cv.HoughCircles(
            gray,
            cv.HOUGH_GRADIENT_ALT,
            DP,
            SIZE / MIN_DIST_RATIO,
            param1=param1,
            param2=param2,
            minRadius=rmin,
            maxRadius=rmax,
        )
        if c is None:
            return None
        best = None
        for idx in range(c.shape[1]):
            x, y, r = c[0, idx]
            sc = self._score_circle(gray, float(x), float(y), float(r))
            if best is None or sc > best[0]:
                best = (sc, c[:, idx : idx + 1])
        return best

    @staticmethod
    def _sharpen(gray):
        '''unsharp mask: original + (original - blurred)'''
        blur = cv.GaussianBlur(gray, (0, 0), 2)
        return cv.addWeighted(gray, 3.0, blur, -2.0, 0)

    @staticmethod
    def _resize_to_height(img, height):
        '''resizes an image to a specified height while preserving its aspect ratio'''
        if img is None or img.size == 0 or img.shape[0] == 0:
            return np.zeros((height, height, 3), dtype=np.uint8)
        scale = height / img.shape[0]
        return cv.resize(img, (max(int(img.shape[1] * scale), 1), height))


# ===================== calibration =====================

class Calibrator:
    '''measures the global radius range from the image folders (blur, sharpening, param1 and param2 are chosen per image by the detector)'''

    def __init__(self, folders=CALIB_FOLDERS):
        self.folders = folders
        self.paths = []
        self._wide_rmin = int(0.2 * SIZE)    # wide radius range used while measuring
        self._wide_rmax = int(0.6 * SIZE)

    # ===================== public =====================

    def calibrate(self):
        self.paths = self._find_paths()
        grays = [CircleDetector.load_gray(p) for p in self.paths]
        detector = CircleDetector()

        # radius from the strongest circle per image (wide radius range)
        rs = []
        for g in grays:
            c = detector.detect(g, self._wide_rmin, self._wide_rmax)
            if c is not None:
                rs.append(c[0][0][2] / SIZE)

        detect_rate = len(rs) / len(grays)
        print(f'detected at loosest setting: {detect_rate:.0%}')
        if not rs:
            raise RuntimeError('Hough found no circles in any image; widen the radius range.')

        params = dict(
            MIN_RADIUS_RATIO=float(np.percentile(rs, 5)) - RADIUS_MARGIN_MIN,
            MAX_RADIUS_RATIO=float(np.percentile(rs, 95)) + RADIUS_MARGIN_MAX,
        )
        print(params)

        # per-image detection report + failed-images txt
        self._report_detection(grays, params)
        return params

    @staticmethod
    def save_params(params):
        '''saves the calibrated values so the pipeline can load them without calibrating'''
        with open(PARAMS_FILE, 'w') as f:
            json.dump(params, f, indent=2)
        print(f'params saved to {PARAMS_FILE}')

    @staticmethod
    def load_params():
        '''loads the saved calibrated values, or None if --calibrate was never run'''
        if not os.path.exists(PARAMS_FILE):
            return None
        with open(PARAMS_FILE) as f:
            return json.load(f)

    # ===================== private =====================

    def _find_paths(self):
        paths = [p for f in self.folders for p in glob.glob(os.path.join(f, '*.png'))]
        if not paths:
            raise FileNotFoundError(f'No .png images found in: {self.folders}\nCurrent dir: {os.getcwd()}')
        return paths

    def _report_detection(self, grays, params):
        '''runs the per-image detector on every image, prints how many detect a circle, and rewrites the failed-images txt (class/image name)'''
        detector = CircleDetector.from_params(params)
        failed = [p for p, g in zip(self.paths, grays) if detector.detect(g) is None]
        detected = len(self.paths) - len(failed)

        with open(FAILED_FILE, 'w') as f:
            for p in failed:
                cls = os.path.basename(os.path.dirname(p))   # class number = folder name
                f.write(f'{cls}/{os.path.basename(p)}\n')

        print(f'\ndetected: {detected}/{len(self.paths)} ({detected / len(self.paths):.0%}) | '
              f'failed: {len(failed)} -> saved to {FAILED_FILE}')
        return failed


# ===================== main =====================

def main(argv):
    default_file = os.path.join(DATA_DIR, '1', '00001_00012_00003.png')

    # --calibrate : measure the radius range from the datasets and use it
    #               instead of the constants above, and save it to PARAMS_FILE
    #               (without it, the saved PARAMS_FILE values are used if they exist)
    do_calibrate = '--calibrate' in argv
    args = [a for a in argv if not a.startswith('--')]
    filename = args[0] if len(args) > 0 else default_file

    detector = CircleDetector()

    if do_calibrate:
        params = Calibrator(CALIB_FOLDERS).calibrate()
        Calibrator.save_params(params)
        detector = CircleDetector.from_params(params)
    else:
        params = Calibrator.load_params()
        if params is not None:
            detector = CircleDetector.from_params(params)

    result = detector.process(filename)

    if result is None:
        print('Error opening image!')
        print('Usage: hough_parameters.py [image_name -- default ' + default_file + '] [--calibrate]\n')
        return -1

    CircleDetector.show(*result)

    return 0


if __name__ == "__main__":
    main(sys.argv[1:])
