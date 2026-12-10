"""
pipeline.py
===========
Master Classical CV traffic-sign restoration pipeline orchestrating all eight
detection and treatment modules in their physically and empirically optimal order:

  1. IterativeGammaGlareRemover  : localized specular glare / whiteout removal
  2. LogPoissonOcclusionRemover  : sharp dark polygon & soft shadow removal
  3. DirectionalRainRemover      : directional bright rain streak unblending
                                   (cross-checked on raw input when occlusion ran)
  4. WhiteBalancer               : bounded multiplicative RGB color-cast removal
  5. LuminanceGammaCorrector     : gentle LAB-L* analytical underexposure lift
  6. ContrastEnhancer            : LAB-L* Capped Global CLHE dynamic range expansion
  7. AdaptiveUnsharpEnhancer     : gated edge-thresholded LAB-L* sharpening
  8. LetterboxResizer            : aspect-ratio-preserving replicate-border letterbox
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


def _import_pyplot():
    """Import matplotlib lazily with Agg backend in headless/batch modes."""
    import matplotlib

    if (
        "--save" in sys.argv
        or "--save-grid" in sys.argv
        or "--eval" in sys.argv
        or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
    ):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


REPO_ROOT = Path(__file__).resolve().parent.parent

from .contrast import ContrastEnhancer, LuminanceGammaCorrector
from .glare_remover import IterativeGammaGlareRemover
from .grey_world import WhiteBalancer
from .occlusion_remover import LogPoissonOcclusionRemover
from .rain_remover import DirectionalRainRemover
from .hough_parameters import Calibrator, CircleDetector
from .reporting import (
    CLASS_LABELS,
    format_confusion_matrix,
    save_confusion_matrix_png,
    tee_stdout_to_file,
)
from .resizing import LetterboxResizer
from .sharpen import AdaptiveUnsharpEnhancer


from features.hog import HOGExtractor
from features.hog_center import HOGCenterExtractor
from features.hsv import HSVExtractor
from features.sift import SIFTExtractor
from features.advanced_sift import AdvancedSIFTExtractor
from features.surf import SURFExtractor
from features.rift import RIFTExtractor
from features.digit01 import Digit01Extractor
from features.color_spatial import ColorSpatialExtractor
from features.center_robust import CenterRobustExtractor
from features.rootsift import RootSIFTExtractor
from features.digit01_w2 import Digit01Wave2Extractor
from models.svm import SVMClassifier
from models.hgb import HGBClassifier
from models.rf import RFClassifier
from models.two_stage import TwoStageClassifier
from models.ensemble import DEFAULT_ENSEMBLE_FEATURES, EnsembleHelperClassifier

FEATURES = {
    "hog": HOGExtractor,
    "hog_center": HOGCenterExtractor,
    "hsv": HSVExtractor,
    "sift": SIFTExtractor,
    "adv_sift": AdvancedSIFTExtractor,
    "surf": SURFExtractor,
    "rift": RIFTExtractor,
    "digit01": Digit01Extractor,
    "color_spatial": ColorSpatialExtractor,
    "center_robust": CenterRobustExtractor,
    "rootsift128": RootSIFTExtractor,
    "digit01_w2": Digit01Wave2Extractor,
}
MODELS = {
    "svm": SVMClassifier,
    "hgb": HGBClassifier,
    "rf": RFClassifier,
    "ensemble": EnsembleHelperClassifier,
}

SHOWCASE_SAMPLES: Tuple[Tuple[str, Path], ...] = (
    ("Glare (Class 1)", REPO_ROOT / "Training Set/1/00001_00004_00018.png"),
    ("Dark Occlusion (Class 0)", REPO_ROOT / "Training Set/0/00000_00000_00024.png"),
    ("Soft Shadow (Class 2)", REPO_ROOT / "Training Set/2/00010_00000_00025.png"),
    ("Rain Streaks (Class 1)", REPO_ROOT / "Training Set/1/00001_00002_00000.png"),
    ("Rain Streaks (Class 2)", REPO_ROOT / "Training Set/2/00010_00005_00005.png"),
    ("Dark Underexposed (Class 3)", REPO_ROOT / "Training Set/3/00011_00001_00002.png"),
    ("Clean Control (Class 4)", REPO_ROOT / "Training Set/4/00035_00001_00010.png"),
)

STAGE_NAMES: Tuple[str, ...] = (
    "glare",
    "occlusion",
    "rain",
    "white_balance",
    "gamma",
    "contrast",
    "sharpen",
    "resize",
)

STAGE_KEYS: Tuple[str, ...] = (
    "0_Raw",
    "1_+Glare",
    "2_+Occlusion",
    "3_+Rain",
    "4_+WhiteBalance",
    "5_+Gamma",
    "6_+Contrast",
    "7_+Sharpen",
    "8_+Letterbox",
)


class SignCleaningPipeline:
    """
    Unified 8-stage gated Classical CV detection and treatment pipeline.

    Every stage runs its own detector before conditionally executing its
    restoration step, preserving clean regions and maintaining pickle safety.
    """

    def __init__(
        self,
        target_size: int = 64,
        enable_glare: bool = True,
        enable_occlusion: bool = True,
        enable_rain: bool = True,
        enable_white_balance: bool = True,
        enable_gamma: bool = True,
        enable_contrast: bool = True,
        enable_sharpen: bool = True,
        enable_resize: bool = True,
    ) -> None:
        self.target_size = int(target_size)
        self.enable_glare = bool(enable_glare)
        self.enable_occlusion = bool(enable_occlusion)
        self.enable_rain = bool(enable_rain)
        self.enable_white_balance = bool(enable_white_balance)
        self.enable_gamma = bool(enable_gamma)
        self.enable_contrast = bool(enable_contrast)
        self.enable_sharpen = bool(enable_sharpen)
        self.enable_resize = bool(enable_resize)

        self.glare_remover = IterativeGammaGlareRemover()
        self.occlusion_remover = LogPoissonOcclusionRemover()
        self.rain_remover = DirectionalRainRemover()
        self.white_balancer = WhiteBalancer()
        self.gamma_corrector = LuminanceGammaCorrector()
        self.contrast_enhancer = ContrastEnhancer()
        self.sharpener = AdaptiveUnsharpEnhancer()
        self.resizer = LetterboxResizer(target_size=self.target_size)

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}."
            )

    def detect_all(self, bgr: np.ndarray) -> Dict[str, Tuple[bool, Dict[str, Any]]]:
        """Run every module's detector independently on `bgr` and return diagnostics."""
        self._validate_bgr(bgr)
        return {
            "glare": self.glare_remover.detect_glare(bgr),
            "occlusion": self.occlusion_remover.detect_occlusion(bgr),
            "rain": self.rain_remover.detect_rain(bgr),
            "white_balance": self.white_balancer.detect(bgr),
            "gamma": self.gamma_corrector.detect(bgr),
            "contrast": self.contrast_enhancer.detect(bgr),
            "sharpen": self.sharpener.detect(bgr),
            "resize": self.resizer.detect(bgr),
        }

    def treat(
        self,
        bgr: np.ndarray,
        return_trace: bool = False,
        return_stages: bool = False,
        skip_resize: bool = False,
    ) -> Union[
        np.ndarray,
        Tuple[np.ndarray, Dict[str, Dict[str, Any]]],
        Tuple[np.ndarray, List[np.ndarray], List[str], Dict[str, Dict[str, Any]]],
    ]:
        """
        Execute all enabled detection + treatment stages sequentially in logical order.

        Returns `final_bgr` by default, `(final_bgr, trace)` if `return_trace=True`,
        or `(final_bgr, stages_rgb, titles, trace)` if `return_stages=True`.
        """
        self._validate_bgr(bgr)
        cur = bgr.copy()
        trace: Dict[str, Dict[str, Any]] = {}
        stages: Optional[List[np.ndarray]] = (
            [cv2.cvtColor(cur, cv2.COLOR_BGR2RGB)] if return_stages else None
        )
        titles: Optional[List[str]] = ["0. Original"] if return_stages else None

        def _record_disabled(name: str, label: str) -> None:
            trace[name] = {
                "enabled": False,
                "triggered": False,
                "info": {},
                "elapsed_ms": 0.0,
            }
            if stages is not None and titles is not None:
                stages.append(cv2.cvtColor(cur, cv2.COLOR_BGR2RGB))
                titles.append(f"{label} (OFF)")

        def _record_done(
            name: str, label: str, triggered: bool, info: Dict[str, Any], dt_ms: float
        ) -> None:
            trace[name] = {
                "enabled": True,
                "triggered": bool(triggered),
                "info": info,
                "elapsed_ms": float(dt_ms),
            }
            if stages is not None and titles is not None:
                stages.append(cv2.cvtColor(cur, cv2.COLOR_BGR2RGB))
                titles.append(f"{label} ({'ON' if triggered else 'skip'})")

        # 1. Glare
        glare_triggered = False
        if not self.enable_glare:
            _record_disabled("glare", "1. Glare")
        else:
            t0 = time.perf_counter()
            trig, info = self.glare_remover.detect_glare(cur)
            glare_triggered = bool(trig)
            if trig:
                cur = self.glare_remover.remove_glare(
                    cur, check_first=True, detection_info=info
                )
            _record_done(
                "glare", "1. Glare", trig, info, (time.perf_counter() - t0) * 1000.0
            )

        # 2. Occlusion & Soft Shadow (raw-gated when glare triggered to block peeling-seam false triggers)
        occ_triggered = False
        if not self.enable_occlusion:
            _record_disabled("occlusion", "2. Occlusion")
        else:
            t0 = time.perf_counter()
            trig, info = self.occlusion_remover.detect_occlusion(cur)
            if trig and glare_triggered:
                raw_has_occ, _ = self.occlusion_remover.detect_occlusion(bgr)
                if not raw_has_occ:
                    trig = False
                    info["cue"] = "skip_post_glare_seam"
            occ_triggered = bool(trig)
            if trig:
                cur = self.occlusion_remover.remove_occlusion(
                    cur, check_first=True, detection_info=info
                )
            _record_done(
                "occlusion",
                "2. Occlusion",
                trig,
                info,
                (time.perf_counter() - t0) * 1000.0,
            )

        # 3. Rain (cross-check against raw input when glare or occlusion ran to block seam false triggers)
        if not self.enable_rain:
            _record_disabled("rain", "3. Rain")
        else:
            t0 = time.perf_counter()
            trig, info = self.rain_remover.detect_rain(cur)
            if trig and (occ_triggered or glare_triggered):
                raw_has_rain, _ = self.rain_remover.detect_rain(bgr)
                if not raw_has_rain:
                    trig = False
                    info["cue"] = (
                        "skip_post_occ_seam" if occ_triggered else "skip_post_glare_seam"
                    )
                    info["has_rain"] = False
            if trig:
                cur = self.rain_remover.remove_rain(
                    cur, check_first=False, detection_info=info
                )
            _record_done(
                "rain", "3. Rain", trig, info, (time.perf_counter() - t0) * 1000.0
            )

        # 4-8. White Balance -> Soft Gamma -> Contrast -> Sharpen -> Letterbox Resize
        tail_steps = (
            (
                "white_balance",
                "4. WhiteBal",
                self.enable_white_balance,
                self.white_balancer.detect,
                lambda img: self.white_balancer.treat(img, check_first=False),
            ),
            (
                "gamma",
                "5. Gamma",
                self.enable_gamma,
                self.gamma_corrector.detect,
                lambda img: self.gamma_corrector.treat(img, check_first=False),
            ),
            (
                "contrast",
                "6. Contrast",
                self.enable_contrast,
                self.contrast_enhancer.detect,
                lambda img: self.contrast_enhancer.treat(img, check_first=False),
            ),
            (
                "sharpen",
                "7. Sharpen",
                self.enable_sharpen,
                self.sharpener.detect,
                lambda img: self.sharpener.treat(img, check_first=False),
            ),
            (
                "resize",
                "8. Letterbox",
                self.enable_resize and not skip_resize,
                self.resizer.detect,
                lambda img: self.resizer.treat(img, check_first=False),
            ),
        )
        for name, label, enabled, detect_fn, apply_fn in tail_steps:
            if not enabled:
                _record_disabled(name, label)
                continue
            t0 = time.perf_counter()
            trig, info = detect_fn(cur)
            if trig:
                cur = apply_fn(cur)
            _record_done(name, label, trig, info, (time.perf_counter() - t0) * 1000.0)

        if return_stages:
            return cur, stages, titles, trace
        if return_trace:
            return cur, trace
        return cur

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Callable alias for `treat(bgr)`."""
        return self.treat(bgr)



def _fixed(bgr: np.ndarray, size: int) -> np.ndarray:
    """Uniform-size copy so stages 0-7 (not letterboxed yet) can be batched."""
    if bgr.shape[:2] == (size, size):
        return bgr
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)

class SecondStageRefiner:
    """Hough-based zoom on the sign's circle for the digit-level 0-vs-1 decision."""

    TRIGGER_CLASSES = (0, 1)

    def __init__(self, pipe: SignCleaningPipeline, inner_ratio: float = 0.75) -> None:
        params = Calibrator.load_params()          # hough_params.json written by --calibrate
        self.detector = CircleDetector.from_params(params) if params else CircleDetector()
        self.pipe = pipe
        self.inner_ratio = inner_ratio

    def crop(self, cleaned_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Detect the circle on the cleaned (pre-resize) image and crop it. None if no circle."""
        result = self.detector.process(
            cleaned_bgr, inner_ratio=self.inner_ratio, display=False
        )
        if result is None:
            return None
        crop = result[2][0]
        if crop is cleaned_bgr:          # Hough miss (or empty crop): process() falls back to the source image
            return None
        out = self.pipe.resizer.treat(crop, check_first=True)
        return _fixed(out, self.pipe.target_size)


def make_crop_features(get_crop, extractors):
    """Provider for TwoStageClassifier.predict: crop features only for the rows asked for."""
    def provider(idx):
        sub, crops = [], []
        for i in idx:
            c = get_crop(int(i))
            if c is not None:
                sub.append(int(i))
                crops.append(c)
        if not sub:
            return sub, None
        return sub, np.hstack([e.transform(crops) for e in extractors])
    return provider

def _resolve_eval_features(
    model_name: str, feature_names: Optional[Tuple[str, ...]]
) -> Tuple[str, ...]:
    """Resolve and validate evaluation feature names for the selected model."""
    resolved = (
        tuple(feature_names)
        if feature_names is not None
        else (tuple(DEFAULT_ENSEMBLE_FEATURES) if model_name == "ensemble" else ("hog", "hsv"))
    )
    if model_name == "ensemble":
        missing = [f for f in DEFAULT_ENSEMBLE_FEATURES if f not in resolved]
        if missing:
            raise ValueError(
                f"Model 'ensemble' requires features {list(DEFAULT_ENSEMBLE_FEATURES)}; "
                f"missing {missing} in {list(resolved)}."
            )
    return resolved


def run_evaluation(
    root: Path,
    target_size: int = 64,
    feature_names: Optional[Tuple[str, ...]] = None,
    model_name: str = "svm",
    report_path: Optional[Path] = None,
    cm_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    helper_classes: Tuple[int, ...] = (0, 1),
) -> None:
    """
    Run `_run_evaluation_impl` while mirroring everything printed to the terminal
    into a text file named `<model>_<features>.txt` (e.g. svm_hog_hsv.txt).
    """
    feature_names = _resolve_eval_features(model_name, feature_names)
    tag = f"{model_name}_{'_'.join(feature_names)}"
    report_path = Path(report_path) if report_path else Path(f"{tag}.txt")
    cm_dir = Path(cm_dir) if cm_dir else Path(f"confusion_matrices_{tag}")

    with tee_stdout_to_file(report_path):
        _run_evaluation_impl(
            root,
            target_size,
            feature_names,
            model_name,
            cm_dir,
            cache_path=cache_path,
            helper_classes=helper_classes,
        )
    print(f"\nTerminal output saved -> {report_path}")


def _run_evaluation_impl(
    root: Path,
    target_size: int = 64,
    feature_names: Optional[Tuple[str, ...]] = None,
    model_name: str = "svm",
    cm_dir: Path = Path("confusion_matrices"),
    cache_path: Optional[Path] = None,
    helper_classes: Tuple[int, ...] = (0, 1),
) -> None:
    """
    Evaluate progressive cumulative pipeline stages across the full dataset
    using a track-split classifier (track_id % 4 == 3 test split).
    Prints scores plus a confusion matrix per stage and saves each as a PNG.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    feature_names = _resolve_eval_features(model_name, feature_names)
    _import_pyplot()
    stage_keys = list(STAGE_KEYS)
    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.is_file():
        print(f"Loading cached cleaned stage arrays -> {cache_file}")
        data = np.load(cache_file, allow_pickle=False)
        imgs = {k: list(data[f"imgs_{k}"]) for k in stage_keys}
        s2_arr = data["stage2_imgs"]
        s2_has = data["stage2_has"]
        stage2_imgs = [s2_arr[i] if bool(s2_has[i]) else None for i in range(len(s2_has))]
        y_list = data["y"].tolist()
        is_test_list = data["is_test"].tolist()
        trig_counts = {k: int(data[f"trig_{k}"]) for k in STAGE_NAMES}
        time_ms = {k: float(data[f"time_{k}"]) for k in STAGE_NAMES}
        total_s = float(data["total_s"])

        has_tr_crops = any(
            (not is_test_list[i])
            and (y_list[i] in SecondStageRefiner.TRIGGER_CLASSES)
            and (stage2_imgs[i] is not None)
            for i in range(len(y_list))
        )
        if not has_tr_crops:
            pipe = SignCleaningPipeline(target_size=target_size)
            refiner = SecondStageRefiner(pipe)
            tr_01 = [
                i for i in range(len(y_list))
                if (not is_test_list[i]) and (y_list[i] in refiner.TRIGGER_CLASSES)
            ]
            print(f"Backfilling Stage-2 training crops ({len(tr_01)} class 0/1 imgs)...")
            for i in tr_01:
                stage2_imgs[i] = refiner.crop(imgs["7_+Sharpen"][i])
            zero_crop = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            payload = dict(data)
            payload["stage2_imgs"] = np.stack(
                [c if c is not None else zero_crop for c in stage2_imgs], axis=0
            )
            payload["stage2_has"] = np.array(
                [c is not None for c in stage2_imgs], dtype=bool
            )
            np.savez(cache_file, **payload)
            print(f"Updated stage cache -> {cache_file}")
    else:
        paths = sorted(root.glob("*/*.png"))
        if not paths:
            raise FileNotFoundError(f"No dataset PNGs found under {root}")

        pipe = SignCleaningPipeline(target_size=target_size)
        refiner = SecondStageRefiner(pipe)
        stage2_imgs: List[Optional[np.ndarray]] = []

        imgs: Dict[str, List[np.ndarray]] = {k: [] for k in stage_keys}
        trig_counts: Dict[str, int] = {k: 0 for k in STAGE_NAMES}
        time_ms: Dict[str, float] = {k: 0.0 for k in STAGE_NAMES}
        y_list: List[int] = []
        is_test_list: List[bool] = []

        print(f"Evaluating {len(paths)} images from {root} (target_size={target_size})...")
        t_all = time.perf_counter()

        for idx, p in enumerate(paths):
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            cls = int(p.parent.name)
            tr_id = int(p.stem.split("_")[1])
            y_list.append(cls)
            is_test_list.append((tr_id % 4) == 3)

            cur = bgr
            imgs["0_Raw"].append(_fixed(cur, target_size))

            # 1. Glare
            t0 = time.perf_counter()
            g_trig, info = pipe.glare_remover.detect_glare(cur)
            if g_trig:
                cur = pipe.glare_remover.remove_glare(
                    cur, check_first=True, detection_info=info
                )
                trig_counts["glare"] += 1
            time_ms["glare"] += (time.perf_counter() - t0) * 1000.0
            imgs["1_+Glare"].append(_fixed(cur, target_size))

            # 2. Occlusion (raw-gated when glare triggered)
            t0 = time.perf_counter()
            occ_trig, info = pipe.occlusion_remover.detect_occlusion(cur)
            if occ_trig and g_trig:
                occ_trig = pipe.occlusion_remover.detect_occlusion(bgr)[0]
            if occ_trig:
                cur = pipe.occlusion_remover.remove_occlusion(
                    cur, check_first=True, detection_info=info
                )
                trig_counts["occlusion"] += 1
            time_ms["occlusion"] += (time.perf_counter() - t0) * 1000.0
            imgs["2_+Occlusion"].append(_fixed(cur, target_size))

            # 3. Rain (raw-gated when occlusion or glare triggered)
            t0 = time.perf_counter()
            r_trig, info = pipe.rain_remover.detect_rain(cur)
            if r_trig and (occ_trig or g_trig):
                r_trig = pipe.rain_remover.detect_rain(bgr)[0]
            if r_trig:
                cur = pipe.rain_remover.remove_rain(
                    cur, check_first=False, detection_info=info
                )
                trig_counts["rain"] += 1
            time_ms["rain"] += (time.perf_counter() - t0) * 1000.0
            imgs["3_+Rain"].append(_fixed(cur, target_size))

            # 4-7. White Balance -> Gamma -> Contrast -> Sharpen
            tail = (
                ("white_balance", "4_+WhiteBalance", pipe.white_balancer),
                ("gamma", "5_+Gamma", pipe.gamma_corrector),
                ("contrast", "6_+Contrast", pipe.contrast_enhancer),
                ("sharpen", "7_+Sharpen", pipe.sharpener),
            )
            for st_name, feat_key, mod in tail:
                t0 = time.perf_counter()
                if mod.detect(cur)[0]:
                    cur = mod.treat(cur, check_first=False)
                    trig_counts[st_name] += 1
                time_ms[st_name] += (time.perf_counter() - t0) * 1000.0
                imgs[feat_key].append(_fixed(cur, target_size))

            # second-stage crop (test split + training trigger classes for Stage-2 specialist)
            need_s2 = is_test_list[-1] or (cls in refiner.TRIGGER_CLASSES)
            stage2_imgs.append(refiner.crop(cur) if need_s2 else None)

            # 8. Letterbox Resize
            t0 = time.perf_counter()
            cur, box = pipe.resizer.treat(cur, check_first=True, return_box=True)
            if box != (0, target_size, 0, target_size):
                trig_counts["resize"] += 1
            elif bgr.shape[:2] != (target_size, target_size):
                trig_counts["resize"] += 1
            time_ms["resize"] += (time.perf_counter() - t0) * 1000.0
            imgs["8_+Letterbox"].append(_fixed(cur, target_size))

            if (idx + 1) % 2000 == 0:
                print(f"  processed {idx + 1}/{len(paths)}...", flush=True)

        total_s = time.perf_counter() - t_all
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            zero_crop = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            s2_arr = np.stack([c if c is not None else zero_crop for c in stage2_imgs], axis=0)
            s2_has = np.array([c is not None for c in stage2_imgs], dtype=bool)
            payload = {
                "stage2_imgs": s2_arr,
                "stage2_has": s2_has,
                "y": np.array(y_list, dtype=np.int32),
                "is_test": np.array(is_test_list, dtype=bool),
                "total_s": np.array(total_s, dtype=np.float64),
            }
            for k in stage_keys:
                payload[f"imgs_{k}"] = np.stack(imgs[k], axis=0)
            for k in STAGE_NAMES:
                payload[f"trig_{k}"] = np.array(trig_counts[k], dtype=np.int64)
                payload[f"time_{k}"] = np.array(time_ms[k], dtype=np.float64)
            np.savez(cache_file, **payload)
            print(f"Saved cleaned stage cache -> {cache_file}")

    n_imgs = len(y_list)
    y = np.array(y_list)
    is_test = np.array(is_test_list)
    tr, te = ~is_test, is_test
    tr_idx, te_idx = np.flatnonzero(tr), np.flatnonzero(te)

    print(
        f"\nCompleted {n_imgs} images (train={int(tr.sum())}, test={int(te.sum())}) "
        f"in {total_s:.1f}s."
    )
    print("\nPer-Stage Trigger Rates & Latency:")
    sum_ms = 0.0
    for st_name in STAGE_NAMES:
        cnt = trig_counts[st_name]
        avg_ms = time_ms[st_name] / max(n_imgs, 1)
        sum_ms += avg_ms
        print(
            f"  {st_name:14s}: triggered={cnt:4d}/{n_imgs} ({100.0 * cnt / n_imgs:5.1f}%) | "
            f"{avg_ms:6.2f} ms/img"
        )
    print(f"  {'TOTAL':14s}: {sum_ms:6.2f} ms/img")

    eval_labels = tuple(int(c) for c in np.unique(y))
    helper_note = f" helper_classes={list(helper_classes)}" if model_name == "ensemble" else ""
    print(
        f"\n{MODELS[model_name].title} on [{' + '.join(feature_names)}]{helper_note} "
        f"(track-split) Cumulative Scores:"
    )
    print(
        f"{'Stage':18s} | {'Acc':>7s} | {'wF1':>7s} | {'MacroF1':>7s} | "
        f"Per-Class F1 {list(eval_labels)}"
    )
    print("-" * 82)
    cms: Dict[str, np.ndarray] = {}
    for key in stage_keys:
        train_imgs = [imgs[key][i] for i in tr_idx]
        test_imgs = [imgs[key][i] for i in te_idx]
        # fresh extractors per stage, fitted on the train split only (matters for SIFT)
        extractors = [FEATURES[n]() for n in feature_names]
        blocks_tr = [e.fit_transform(train_imgs) for e in extractors]
        X_tr = np.hstack(blocks_tr)
        X_te = np.hstack([e.transform(test_imgs) for e in extractors])
        if model_name == "ensemble":
            view_slices: Dict[str, slice] = {}
            offset = 0
            for fn, blk in zip(feature_names, blocks_tr):
                d = int(blk.shape[1])
                view_slices[fn] = slice(offset, offset + d)
                offset += d
            clf = EnsembleHelperClassifier(
                view_slices=view_slices, helper_classes=helper_classes
            ).fit(X_tr, y[tr])
        else:
            clf = MODELS[model_name]().fit(X_tr, y[tr])
        pred = clf.predict(X_te)
        if key == stage_keys[-1]:
            final_clf, final_ext, final_pred, final_Xte = clf, extractors, pred, X_te
        acc = accuracy_score(y[te], pred)
        wf1 = f1_score(y[te], pred, average="weighted", zero_division=0)
        mf1 = f1_score(y[te], pred, average="macro", zero_division=0)
        cf1 = [
            round(float(v), 4)
            for v in f1_score(y[te], pred, labels=list(eval_labels), average=None, zero_division=0)
        ]
        print(f"{key:18s} | {acc:7.4f} | {wf1:7.4f} | {mf1:7.4f} | {cf1}")
        cms[key] = confusion_matrix(y[te], pred, labels=list(eval_labels))
        save_confusion_matrix_png(
            cms[key],
            f"{MODELS[model_name].title} [{' + '.join(feature_names)}] - {key}\n"
            f"Acc={acc:.4f}  MacroF1={mf1:.4f}",
            Path(cm_dir) / f"confusion_{key}.png",
            labels=eval_labels,
        )

    if model_name == "ensemble":
        print(
            f"\nSkipping 9_+TwoStage: 'ensemble' already includes the built-in Digit01 {list(helper_classes)} helper specialist."
        )
    else:
        # ---- second stage on top of the last stage ----
        tr_s2_idx = [
            i for i in tr_idx
            if (y[i] in SecondStageRefiner.TRIGGER_CLASSES) and (stage2_imgs[i] is not None)
        ]
        n_tr_01 = int(np.isin(y[tr], list(SecondStageRefiner.TRIGGER_CLASSES)).sum())
        crops_tr = [stage2_imgs[i] for i in tr_s2_idx]
        y_tr_s2 = np.array([y[i] for i in tr_s2_idx], dtype=y.dtype)

        if crops_tr and len(np.unique(y_tr_s2)) >= 2:
            s2_extractors = [FEATURES[n]() for n in feature_names]
            X_s2_tr = np.hstack([e.fit_transform(crops_tr) for e in s2_extractors])
            specialist = MODELS[model_name]().fit(X_s2_tr, y_tr_s2)
        else:
            s2_extractors = final_ext
            specialist = None

        crops_te = [stage2_imgs[i] for i in te_idx]
        two_stage = TwoStageClassifier(final_clf, specialist=specialist)
        pred2 = two_stage.predict(final_Xte, make_crop_features(crops_te.__getitem__, s2_extractors))
        n_trig = int(np.isin(final_pred, two_stage.trigger).sum())
        n_crop = sum(1 for p, c in zip(final_pred, crops_te) if p in two_stage.trigger and c is not None)
        key = "9_+TwoStage"
        acc = accuracy_score(y[te], pred2)
        wf1 = f1_score(y[te], pred2, average="weighted", zero_division=0)
        mf1 = f1_score(y[te], pred2, average="macro", zero_division=0)
        cf1 = [
            round(float(v), 4)
            for v in f1_score(y[te], pred2, labels=list(eval_labels), average=None, zero_division=0)
        ]
        print(f"{key:18s} | {acc:7.4f} | {wf1:7.4f} | {mf1:7.4f} | {cf1}")
        print(
            f"  second stage: train_crops={len(crops_tr)}/{n_tr_01}, triggered={n_trig}, "
            f"circle_found={n_crop}, changed={(pred2 != final_pred).sum()}"
        )
        cms[key] = confusion_matrix(y[te], pred2, labels=list(eval_labels))
        save_confusion_matrix_png(
            cms[key],
            f"{MODELS[model_name].title} [{' + '.join(feature_names)}] - {key}\n"
            f"Acc={acc:.4f}  MacroF1={mf1:.4f}",
            Path(cm_dir) / f"confusion_{key}.png",
            labels=eval_labels,
        )

    print("\nConfusion Matrices (rows = true class, cols = predicted class):")
    for key, cm in cms.items():
        print(f"\n[{key}]")
        print(format_confusion_matrix(cm, labels=eval_labels))
    print(f"\nConfusion matrix PNGs saved -> {cm_dir}/")

def save_showcase_grid(out_path: Path, target_size: int = 64) -> None:
    """Render a multi-row stage-by-stage progression grid across showcase samples."""
    pipe = SignCleaningPipeline(target_size=target_size)
    rows: List[Tuple[str, List[np.ndarray], List[str]]] = []
    for label, p in SHOWCASE_SAMPLES:
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        _, stages, titles, _ = pipe.treat(bgr, return_stages=True)
        rows.append((f"{label}\n{p.parent.name}/{p.stem[-11:]}", stages, titles))

    if not rows:
        print("No showcase images found.")
        return

    plt = _import_pyplot()
    n_cols = len(rows[0][1])
    fig, axes = plt.subplots(
        len(rows), n_cols, figsize=(2.05 * n_cols, 2.2 * len(rows))
    )
    axes = np.atleast_2d(axes)
    for r, (row_lbl, stages, titles) in enumerate(rows):
        for c, (img, ttl) in enumerate(zip(stages, titles)):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_title(row_lbl if c == 0 else ttl, fontsize=7.5)
            ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=115)
    plt.close(fig)
    print(f"Saved {len(rows)}-row pipeline grid -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run, visualize, or benchmark the full 8-stage SignCleaningPipeline."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "Training Set",
        help="Dataset root directory",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=64,
        help="LetterboxResizer square output size",
    )
    parser.add_argument(
        "--image", type=Path, default=None, help="Run pipeline on a single BGR image"
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save single-image progression PNG (requires --image)",
    )
    parser.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Save multi-row showcase progression PNG",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run full-dataset progressive benchmark",
    )
    parser.add_argument(
        "--features", nargs="+", default=None, choices=list(FEATURES),
        help=(
            "Feature extractors to concatenate for --eval "
            "(default: hog hog_center sift digit01 for ensemble, hog hsv otherwise)"
        ),
    )
    parser.add_argument(
        "--model", default="svm", choices=list(MODELS),
        help="Classifier used by --eval",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="Text file for the --eval terminal output (default: <model>_<features>.txt)",
    )
    parser.add_argument(
        "--cm-dir", type=Path, default=None,
        help="Directory for confusion matrix PNGs (default: confusion_matrices_<model>_<features>)",
    )
    parser.add_argument(
        "--cache", type=Path, default=None,
        help="Optional .npz path to cache/reuse cleaned stage images across --eval runs",
    )
    parser.add_argument(
        "--helper-classes", nargs="+", type=int, default=[0, 1],
        help="Class IDs handled by the Digit01 Stage-2 helper for --model ensemble (default: 0 1)",
    )
    args = parser.parse_args()

    if args.save_grid is not None:
        save_showcase_grid(args.save_grid, target_size=args.target_size)
        return

    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        pipe = SignCleaningPipeline(target_size=args.target_size)
        out, stages, titles, trace = pipe.treat(bgr, return_stages=True)
        print(f"Image: {args.image} ({bgr.shape} -> {out.shape})")
        total_ms = 0.0
        for name in STAGE_NAMES:
            tr_info = trace[name]
            total_ms += tr_info["elapsed_ms"]
            print(
                f"  {name:14s}: triggered={str(tr_info['triggered']):5s} | "
                f"{tr_info['elapsed_ms']:6.2f} ms | {tr_info['info']}"
            )
        print(f"  Total time    : {total_ms:.2f} ms")
        if args.save is not None:
            plt = _import_pyplot()
            fig, axes = plt.subplots(1, len(stages), figsize=(2.1 * len(stages), 2.5))
            for ax, st, ttl in zip(axes, stages, titles):
                ax.imshow(st)
                ax.set_title(ttl, fontsize=8.0)
                ax.axis("off")
            args.save.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(args.save, dpi=120)
            plt.close(fig)
            print(f"Saved progression -> {args.save}")
        return

    if args.eval:
        run_evaluation(
            args.root,
            target_size=args.target_size,
            feature_names=tuple(args.features) if args.features is not None else None,
            model_name=args.model,
            report_path=args.report,
            cm_dir=args.cm_dir,
            cache_path=args.cache,
            helper_classes=tuple(sorted({int(c) for c in args.helper_classes})),
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()