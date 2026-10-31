# feature_extractor.py
from pathlib import Path
from typing import Tuple, Dict, Any, Union, Optional, List
import numpy as np
import cv2
from skimage.feature import hog
from skimage import exposure

from glare_pipeline import GlareRemover


class HOGSIFTExtractor:
    """
    Runs GlareRemover image preprocessing followed by HOG and SIFT extraction.
    Supports both normal SIFT (keypoint detection + statistical pooling) and Dense SIFT.
    """

    def __init__(
        self,
        preprocessor: Optional[GlareRemover] = None,
        use_hog: bool = True,
        use_sift: bool = True,
        use_rootsift: bool = True,
        # SIFT mode: "normal" (detectAndCompute + pooling), "top_k", or "dense"
        sift_mode: str = "normal",
        sift_top_k: int = 16,
        sift_contrast_threshold: float = 0.02,  # lowered slightly for 64x64 images
        sift_edge_threshold: float = 10.0,
        # HOG parameters
        hog_orientations: int = 9,
        hog_pixels_per_cell: Tuple[int, int] = (8, 8),
        hog_cells_per_block: Tuple[int, int] = (2, 2),
        hog_block_norm: str = "L2-Hys",
        # Dense SIFT fallback parameters
        sift_step: int = 8,
        sift_size: int = 8,
    ):
        if not (use_hog or use_sift):
            raise ValueError("At least one of use_hog or use_sift must be True.")
        if sift_mode not in ("normal", "top_k", "dense"):
            raise ValueError("sift_mode must be 'normal', 'top_k', or 'dense'.")

        self.preprocessor = preprocessor if preprocessor is not None else GlareRemover()
        self.use_hog = use_hog
        self.use_sift = use_sift
        self.use_rootsift = use_rootsift

        self.sift_mode = sift_mode
        self.sift_top_k = sift_top_k
        self.sift_contrast_threshold = sift_contrast_threshold
        self.sift_edge_threshold = sift_edge_threshold

        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.hog_block_norm = hog_block_norm

        self.sift_step = sift_step
        self.sift_size = sift_size

        self._init_sift()

    def _init_sift(self) -> None:
        """Initializes OpenCV SIFT detector (called on init and unpickling)."""
        w, h = self.preprocessor.size
        # Lower contrastThreshold slightly so small 64x64 crops still yield rich keypoints
        self._sift = cv2.SIFT_create(
            contrastThreshold=self.sift_contrast_threshold,
            edgeThreshold=self.sift_edge_threshold,
        )
        self._sift_kps = [
            cv2.KeyPoint(float(x), float(y), float(self.sift_size), 0.0)
            for y in range(self.sift_step // 2, h, self.sift_step)
            for x in range(self.sift_step // 2, w, self.sift_step)
        ]

    def __getstate__(self) -> Dict[str, Any]:
        """Exclude non-picklable OpenCV C++ objects when saving with joblib."""
        state = self.__dict__.copy()
        state.pop("_sift", None)
        state.pop("_sift_kps", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore state and rebuild OpenCV SIFT objects when loading with joblib."""
        # Backward compatibility if loading an older model without sift_mode attributes
        self.sift_mode = state.get("sift_mode", "normal")
        self.sift_top_k = state.get("sift_top_k", 16)
        self.sift_contrast_threshold = state.get("sift_contrast_threshold", 0.02)
        self.sift_edge_threshold = state.get("sift_edge_threshold", 10.0)
        self.__dict__.update(state)
        self._init_sift()

    def _normalize_descriptors(self, des: np.ndarray) -> np.ndarray:
        if self.use_rootsift:
            des = des / (np.sum(des, axis=1, keepdims=True) + 1e-7)
            des = np.sqrt(des)
        return des.astype(np.float32)

    def _detect_normal_sift(
        self, final_img: np.ndarray
    ) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        """Runs standard SIFT keypoint detection and descriptor computation."""
        kps, des = self._sift.detectAndCompute(final_img, None)
        if des is None or len(kps) == 0:
            return [], None

        # Sort keypoints from strongest response to weakest
        order = np.argsort([kp.response for kp in kps])[::-1]
        kps_sorted = [kps[i] for i in order]
        des_sorted = self._normalize_descriptors(des[order])
        return kps_sorted, des_sorted

    def _extract_hog(self, final_img: np.ndarray, visualize: bool = False):
        return hog(
            final_img,
            orientations=self.hog_orientations,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            block_norm=self.hog_block_norm,
            visualize=visualize,
        )

    def _extract_sift(self, final_img: np.ndarray) -> np.ndarray:
        if self.sift_mode == "dense":
            kps, des = self._sift.compute(final_img, self._sift_kps)
            if des is None or len(kps) != len(self._sift_kps):
                return np.zeros(len(self._sift_kps) * 128, dtype=np.float32)
            return self._normalize_descriptors(des).ravel()

        # Normal SIFT detection
        kps, des = self._detect_normal_sift(final_img)

        if self.sift_mode == "normal":
            # Fixed 384-D vector: [Response-Weighted Mean (128), Max (128), Std (128)] + [kp_count]
            if des is None or len(kps) == 0:
                return np.zeros(128 * 3 + 1, dtype=np.float32)

            weights = np.array([kp.response for kp in kps], dtype=np.float32)
            weights = weights / (weights.sum() + 1e-7)

            weighted_mean = np.sum(des * weights[:, None], axis=0)
            max_pool = np.max(des, axis=0)
            std_pool = np.std(des, axis=0)
            kp_count = np.array([np.log1p(len(kps))], dtype=np.float32)
            return np.concatenate([weighted_mean, max_pool, std_pool, kp_count]).astype(np.float32)

        # sift_mode == "top_k": keep top K strongest keypoints (K * 128)
        out = np.zeros((self.sift_top_k, 128), dtype=np.float32)
        if des is not None and len(kps) > 0:
            n_keep = min(len(kps), self.sift_top_k)
            out[:n_keep] = des[:n_keep]
        return out.ravel()

    def extract_from_preprocessed(self, final_img: np.ndarray) -> np.ndarray:
        """Extracts concatenated HOG + SIFT features from a 64x64 uint8 image."""
        parts = []
        if self.use_hog:
            parts.append(self._extract_hog(final_img, visualize=False).astype(np.float32))
        if self.use_sift:
            parts.append(self._extract_sift(final_img))
        return np.concatenate(parts)

    def extract(
        self, img: Union[str, Path, np.ndarray], is_bgr: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs GlareRemover.transform() and returns (feature_vector, final_64x64_image)."""
        final_img = self.preprocessor.transform(img, is_bgr=is_bgr)
        features = self.extract_from_preprocessed(final_img)
        return features, final_img

    def get_visualizations(self, final_img: np.ndarray, upscale: int = 4) -> Dict[str, np.ndarray]:
        """Generates HOG and SIFT visual overlays from a preprocessed 64x64 image."""
        vis = {}
        if self.use_hog:
            _, hog_img = self._extract_hog(final_img, visualize=True)
            p99 = np.percentile(hog_img, 99.5)
            vis["hog"] = exposure.rescale_intensity(
                hog_img, in_range=(0, p99 if p99 > 0 else 1.0)
            )
        if self.use_sift:
            big = cv2.resize(
                final_img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_LINEAR
            )
            if self.sift_mode == "dense":
                kps_to_draw = self._sift_kps
            else:
                kps_detected, _ = self._detect_normal_sift(final_img)
                kps_to_draw = (
                    kps_detected[: self.sift_top_k]
                    if self.sift_mode == "top_k"
                    else kps_detected
                )

            kps_big = [
                cv2.KeyPoint(p.pt[0] * upscale, p.pt[1] * upscale, p.size * upscale, p.angle)
                for p in kps_to_draw
            ]
            sift_bgr = cv2.drawKeypoints(
                big, kps_big, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            )
            vis["sift"] = cv2.cvtColor(sift_bgr, cv2.COLOR_BGR2RGB)
        return vis