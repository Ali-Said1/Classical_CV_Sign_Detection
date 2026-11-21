import sys
import glob
import os
import json
import cv2 as cv
import numpy as np

# Decision: crop class 0 and 1 if the first model predicts either of them, so we crop circles with the Hough circle transform.

# Paths are built from the script's location so it works from any working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'Training Set')   # adjust '..' to wherever 'Training Set' is

# Tunable parameters (tune these by analysing the two image sets)
SIZE = 128                          # fixed size every image is resized to before Hough
BLUR_CANDIDATES = [3, 5, 7, 9]      # odd median-blur sizes tried on every image (the best one is kept per image)
DP = 1                              # Ratio between the resolution of the accumulator and the resolution of the input image - A smaller DP means a more detailed accumulator
MIN_DIST_RATIO = 3                  # minDist = rows / MIN_DIST_RATIO - the minimum distance between detected circle centers
PARAM1 = 12                         # Canny high threshold - low threshold is derived internally
PARAM2 = 35                         # accumulator threshold (lower = more circles)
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
    def load_gray(path):
        '''reads an image as gray at the fixed size (no blur, the detector chooses it per image)'''
        img = cv.imread(path, cv.IMREAD_GRAYSCALE)
        return cv.resize(img, (SIZE, SIZE))

    @staticmethod
    def otsu_param1(gray):
        t, _ = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        return t

    def detect(self, raw_gray, rmin=None, rmax=None):
        '''tries every blur size with and without sharpening on this image and keeps the strongest detection; returns the circle in HoughCircles format, or None'''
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
        '''extracts a rectangular crop around a detected circle'''
        h, w = img.shape[:2]
        x0, y0 = max(x - r - pad, 0), max(y - r - pad, 0)   # top-left corner
        x1, y1 = min(x + r + pad, w), min(y + r + pad, h)   # bottom-right corner
        return img[y0:y1, x0:x1]

    def process(self, filename):
        '''loads an image, detects the circle and crops it; returns (resized image, detection overlay, crops) or None if the image can't be opened'''
        src = cv.imread(filename, cv.IMREAD_COLOR)
        if src is None:
            return None

        # Fixed size so the radius / param2 values mean the same thing for every image
        src = cv.resize(src, (SIZE, SIZE))

        # Gray (blur and sharpening are chosen per image inside detect)
        gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

        circles = self.detect(gray)

        detected = src.copy()
        crops = []

        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            for x, y, r in circles:
                cv.circle(detected, (x, y), 1, (255, 0, 255), 3)       # center
                cv.circle(detected, (x, y), r, (255, 0, 255), 3)       # outline
                crops.append(self.crop_circle(src, x, y, r))
        else:
            print('No circles detected')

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

    def _scan(self, gray, rmin, rmax, p2_start=80, p2_min=10, step=5):
        '''per-image parameters: param1 from this image's Otsu, param2 scanned from strict to loose; returns (param2 reached, strongest circle) or None'''
        p1 = int(self.otsu_param1(gray))
        for p2 in range(p2_start, p2_min - 1, -step):
            c = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, DP, SIZE / MIN_DIST_RATIO,
                                param1=p1, param2=p2, minRadius=rmin, maxRadius=rmax)
            if c is not None:
                return p2, c[:, :1]          # keep only the strongest circle
        return None

    @staticmethod
    def _sharpen(gray):
        '''unsharp mask: original + (original - blurred)'''
        blur = cv.GaussianBlur(gray, (0, 0), 2)
        return cv.addWeighted(gray, 3.0, blur, -2.0, 0)

    @staticmethod
    def _resize_to_height(img, height):
        '''resizes an image to a specified height while preserving its aspect ratio'''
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
