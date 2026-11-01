# model_trainer.py
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import cv2
import joblib
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from feature_extractor import HOGSIFTExtractor
from digit_refiner import DigitRefiner

class GlareTrackMLPTrainer:
    """
    Splits dataset by physical sign track, holds out a percentage of tracks per class,
    trains a non-convolutional MLPClassifier on HOG+SIFT features, outputs accuracy
    on the held-out tracks, and provides single-image prediction.
    """

    def __init__(
        self,
        extractor: Optional[HOGSIFTExtractor] = None,
        hidden_layer_sizes: Tuple[int, ...] = (256, 64),
        alpha: float = 1e-3,
        max_iter: int = 400,
        seed: int = 0,
        refiner: Optional[DigitRefiner] = None,
    ):
        self.extractor = extractor if extractor is not None else HOGSIFTExtractor()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.seed = seed
        self.refiner = refiner

        self.scaler: Optional[StandardScaler] = None
        self.clf: Optional[MLPClassifier] = None
        self.classes_: Optional[List[int]] = None
        self.test_acc_: Optional[float] = None

    # ---------- Track Parsing & Splitting ----------
    @staticmethod
    def parse_track_id(path: Path) -> str:
        """
        Extracts track identifier from '<ClassID>_<TrackID>_<FrameID>.png'.
        Falls back to file stem if the filename does not follow the 3-part convention.
        """
        parts = path.stem.split("_")
        if len(parts) >= 3:
            return f"{parts[0]}_{parts[1]}"
        return path.stem

    @staticmethod
    def compute_glare_score(path: Path, glare_L: int = 230) -> float:
        """Fraction of pixels with CIE L >= glare_L."""
        bgr = cv2.imread(str(path))
        if bgr is None:
            return -1.0
        L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
        return float((L >= glare_L).mean())

    def split_tracks_by_class(
        self,
        root: Union[str, Path],
        classes: List[int],
        val_track_frac: float = 0.25,
        max_tracks_per_class: Optional[int] = None,
        sort_by_glare: bool = True,
        glare_L: int = 230,
    ) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
        """
        Groups images by track name inside each class folder, optionally selects the
        worst-glare tracks, and holds out `val_track_frac` of the tracks per class.
        """
        root = Path(root)
        rng = random.Random(self.seed)
        train_samples: List[Tuple[Path, int]] = []
        test_samples: List[Tuple[Path, int]] = []

        for c in classes:
            class_dir = root / str(c)
            files = sorted(class_dir.glob("*.png"))
            if not files:
                raise FileNotFoundError(f"No .png files found in {class_dir}")

            tracks: Dict[str, List[Path]] = defaultdict(list)
            for f in files:
                tracks[self.parse_track_id(f)].append(f)

            track_list = list(tracks.values())

            if sort_by_glare:
                track_scores = [
                    np.mean([self.compute_glare_score(f, glare_L) for f in t_files])
                    for t_files in track_list
                ]
                paired = sorted(
                    zip(track_list, track_scores), key=lambda x: x[1], reverse=True
                )
                track_list = [t for t, _ in paired]

            if max_tracks_per_class is not None:
                track_list = track_list[:max_tracks_per_class]

            rng.shuffle(track_list)

            n_val_tracks = max(1, int(round(len(track_list) * val_track_frac)))
            val_tracks = track_list[:n_val_tracks]
            trn_tracks = track_list[n_val_tracks:]

            trn_files = [f for t in trn_tracks for f in t]
            val_files = [f for t in val_tracks for f in t]

            train_samples.extend((f, c) for f in trn_files)
            test_samples.extend((f, c) for f in val_files)

            print(
                f"Class {c}: {len(track_list)} tracks "
                f"-> {len(trn_tracks)} train tracks ({len(trn_files)} imgs), "
                f"{len(val_tracks)} held-out tracks ({len(val_files)} imgs)"
            )

        return train_samples, test_samples

    @staticmethod
    def _augment(bgr: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        h, w = bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(0.9, 1.1))
        out = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.8, 1.2), beta=rng.uniform(-20, 20))
        if rng.rand() < 0.3:
            out = cv2.GaussianBlur(out, (3, 3), 0)
        return out

    # ---------- Feature Matrix Construction ----------
    def _build_dataset(
        self, samples: List[Tuple[Path, int]], desc: str = "data"
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        X, y, finals = [], [], []
        for i, (path, label) in enumerate(samples):
            feat, final_img = self.extractor.extract(path)
            X.append(feat)
            y.append(label)
            finals.append(final_img)
            if (i + 1) % 100 == 0 or (i + 1) == len(samples):
                print(f"  [{desc}] processed {i + 1}/{len(samples)} images")
        return np.array(X, dtype=np.float32), np.array(y), finals

    # ---------- Training & Evaluation ----------
    def fit(
        self,
        root: Union[str, Path],
        classes: List[int],
        val_track_frac: float = 0.25,
        max_tracks_per_class: Optional[int] = None,
        sort_by_glare: bool = True,
        glare_L: int = 230,
    ) -> Dict[str, Any]:
        """Splits tracks, extracts features, fits StandardScaler + MLP, and evaluates."""
        self.classes_ = list(classes)
        train_s, test_s = self.split_tracks_by_class(
            root=root,
            classes=classes,
            val_track_frac=val_track_frac,
            max_tracks_per_class=max_tracks_per_class,
            sort_by_glare=sort_by_glare,
            glare_L=glare_L,
        )

        print(f"\nExtracting features (train={len(train_s)}, held-out={len(test_s)})...")
        Xtr, ytr, _ = self._build_dataset(train_s, "train")
        
        # augment class 0 (training images only): 150 -> about 1200 samples
        rng_aug = np.random.RandomState(self.seed)
        aug_X, aug_y = [], []
        for path, label in train_s:
            if label != 0:
                continue
            bgr = cv2.imread(str(path))
            for _ in range(3):
                feat, _ = self.extractor.extract(self._augment(bgr, rng_aug), is_bgr=True)
                aug_X.append(feat)
                aug_y.append(label)
        Xtr = np.concatenate([Xtr, np.array(aug_X, dtype=np.float32)])
        ytr = np.concatenate([ytr, np.array(aug_y)])

        Xte, yte, te_finals = self._build_dataset(test_s, "held-out")
        print(f"Feature vector dimension: {Xtr.shape[1]}")

        self.scaler = StandardScaler().fit(Xtr)
        self.clf = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            max_iter=self.max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=self.seed,
        )
        self.clf.fit(self.scaler.transform(Xtr), ytr)
        if self.refiner is not None:
            self.refiner.fit([p for p, _ in train_s], [c for _, c in train_s])

        train_acc = float(self.clf.score(self.scaler.transform(Xtr), ytr))
        pred_te = self.clf.predict(self.scaler.transform(Xte))
        if self.refiner is not None:
            print(f"Stage-1 only accuracy: {accuracy_score(yte, pred_te):.4f}")
            pred_te = self._refine(pred_te, [p for p, _ in test_s])
            print("(numbers below are stage 1 + stage 2)")
        self.test_acc_ = float(accuracy_score(yte, pred_te))
        cm = confusion_matrix(yte, pred_te, labels=self.classes_)

        print(f"\nTrain Accuracy   : {train_acc:.4f}")
        print(f"Held-Out Accuracy: {self.test_acc_:.4f}")
        print("Confusion Matrix (rows = true, cols = predicted):")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(yte, pred_te, labels=self.classes_))

        return {
            "train_acc": train_acc,
            "test_acc": self.test_acc_,
            "confusion_matrix": cm,
            "test_samples": test_s,
            "test_finals": te_finals,
            "test_preds": pred_te,
        }
    
    def _refine(self, preds, paths):
        """Re-decide every 0/1 prediction with the stage-2 refiner."""
        out = np.array(preds).copy()
        idx = [i for i, p in enumerate(out) if p in (0, 1)]
        if idx:
            out[idx] = self.refiner.predict_paths([paths[i] for i in idx])
        return out
    
    def plot_test_samples(
        self, fit_results: Dict[str, Any], n_show: int = 8
    ) -> None:
        """Plots random held-out samples with original, HOG, and SIFT rows."""
        test_s = fit_results["test_samples"]
        te_finals = fit_results["test_finals"]
        pred_te = fit_results["test_preds"]

        rng = random.Random(self.seed + 1)
        show = rng.sample(range(len(test_s)), min(n_show, len(test_s)))

        fig, ax = plt.subplots(3, len(show), figsize=(2.6 * len(show), 8.4), squeeze=False)
        for j, idx in enumerate(show):
            path, true_c = test_s[idx]
            final_img = te_finals[idx]
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            vis = self.extractor.get_visualizations(final_img)

            ok = pred_te[idx] == true_c
            ax[0, j].imshow(rgb)
            ax[0, j].set_title(
                f"true: {true_c} | pred: {pred_te[idx]}",
                color="green" if ok else "red",
                fontsize=11,
            )
            if "hog" in vis:
                ax[1, j].imshow(vis["hog"], cmap="gray")
            if "sift" in vis:
                ax[2, j].imshow(vis["sift"])
            for r in range(3):
                ax[r, j].axis("off")

        ax[0, 0].text(-0.08, 0.5, "original", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
        ax[1, 0].text(-0.08, 0.5, "HOG", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
        ax[2, 0].text(-0.08, 0.5, "SIFT", transform=ax[2, 0].transAxes, rotation=90, va="center", ha="right")
        fig.suptitle(f"Held-out accuracy: {self.test_acc_:.3f} (green = correct, red = wrong)")
        plt.tight_layout()
        plt.show()

    # ---------- Persistence ----------
    def save(self, model_path: Union[str, Path]) -> None:
        """Saves the entire trained pipeline (GlareRemover + HOGSIFTExtractor + Scaler + MLP)."""
        if self.clf is None or self.scaler is None:
            raise RuntimeError("Model has not been trained yet. Call fit() first.")
        model_path = Path(model_path)
        joblib.dump(self, model_path)
        print(f"Saved complete pipeline to {model_path.resolve()}")

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "GlareTrackMLPTrainer":
        """Loads a saved GlareTrackMLPTrainer bundle."""
        trainer: GlareTrackMLPTrainer = joblib.load(Path(model_path))
        print(
            f"Loaded model from {model_path} "
            f"(held-out accuracy: {trainer.test_acc_:.4f})"
        )
        return trainer

    # ---------- Single-Image Prediction ----------
    def predict(
        self,
        img_or_path: Union[str, Path, np.ndarray],
        is_bgr: bool = True,
        visualize: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs GlareRemover + HOGSIFTExtractor + MLP inference on a single image.
        Optionally plots the original image, glare-removed 64x64, HOG, and SIFT views.
        """
        if self.clf is None or self.scaler is None:
            raise RuntimeError("Model is not trained or loaded.")

        feat, final_img = self.extractor.extract(img_or_path, is_bgr=is_bgr)
        probs = self.clf.predict_proba(self.scaler.transform(feat[None, :]))[0]
        pred_label = int(self.clf.classes_[probs.argmax()])
        confidence = float(probs.max())
        class_probs = {int(c): float(p) for c, p in zip(self.clf.classes_, probs)}
        if getattr(self, "refiner", None) is not None and pred_label in (0, 1):
            p01 = self.refiner.predict_proba(img_or_path, is_bgr=is_bgr)
            print(f"stage 1 said {pred_label}; stage 2 -> P(0)={p01[0]:.3f}, P(1)={p01[1]:.3f}")
            pred_label = int(np.argmax(p01))
            confidence = float(p01.max())
        true_c = None
        if isinstance(img_or_path, (str, Path)):
            p = Path(img_or_path)
            if p.parent.name.isdigit():
                true_c = int(p.parent.name)
            print(f"{p}: predicted class {pred_label} (confidence {confidence:.3f})")
        else:
            print(f"Predicted class {pred_label} (confidence {confidence:.3f})")

        for c, prob in class_probs.items():
            print(f"  class {c}: {prob:.3f}")

        if visualize:
            if isinstance(img_or_path, (str, Path)):
                rgb = cv2.cvtColor(cv2.imread(str(img_or_path)), cv2.COLOR_BGR2RGB)
            else:
                rgb = cv2.cvtColor(img_or_path, cv2.COLOR_BGR2RGB) if is_bgr else img_or_path

            vis = self.extractor.get_visualizations(final_img)
            n_cols = 2 + len(vis)
            fig, ax = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4.5))

            title = f"pred: {pred_label} ({confidence:.2f})"
            if true_c is not None:
                title += f" | true: {true_c}"
            ok = (true_c is None) or (pred_label == true_c)

            ax[0].imshow(rgb)
            ax[0].set_title(title, color="green" if ok else "red")
            ax[1].imshow(final_img, cmap="gray", vmin=0, vmax=255)
            ax[1].set_title("after glare removal (64x64)")

            col_idx = 2
            if "hog" in vis:
                ax[col_idx].imshow(vis["hog"], cmap="gray")
                ax[col_idx].set_title("HOG")
                col_idx += 1
            if "sift" in vis:
                ax[col_idx].imshow(vis["sift"])
                ax[col_idx].set_title("SIFT")

            for a in ax:
                a.axis("off")
            plt.tight_layout()
            plt.show()

        return {
            "predicted_class": pred_label,
            "confidence": confidence,
            "probabilities": class_probs,
            "true_class": true_c,
            "final_img": final_img,
        }