# main.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glare_pipeline import GlareRemover
from feature_extractor import HOGSIFTExtractor
from model_trainer import GlareTrackMLPTrainer

_HERE      = Path(__file__).resolve().parent
MODEL_PATH = Path("glare_nn_model.joblib")
DATA_ROOT  = Path("Training Set") if Path("Training Set").exists() else (_HERE.parent / "Training Set")
CLASSES    = [0, 1, 2, 3, 4]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    predict_path = Path(args[0]) if args else None
    retrain = ("--train" in sys.argv) or (predict_path is None) or (not MODEL_PATH.exists())

    if retrain:
        # 1. Image-only glare removal & normalization pipeline
        glare_remover = GlareRemover(
            headroom_s0=65.0,
            step_T_H=0.31,
            iso_step_L=7.5,
            med_floor=145.0,
            p5_floor=55.0,
            drift_sigma=8.0,
            gain=65.0,
            size=(64, 64),
            smooth_mode="bilateral",
            sigma_color=8.0,
            pad_frac=0.5,
            use_clahe=True,
            clip_limit=1.8,
            tile_grid_size=(3, 3),
        )

        # 2. HOG + Dense RootSIFT feature extractor
        extractor = HOGSIFTExtractor(
            preprocessor=glare_remover,
            use_hog=True,
            use_sift=True,
            use_rootsift=True,
            hog_orientations=9,
            hog_pixels_per_cell=(8, 8),
            hog_cells_per_block=(2, 2),
            sift_step=8,
            sift_size=8,
        )

        # 3. Track-aware Multi-Branch Classical ML trainer (holds out 25% of physical tracks per class)
        trainer = GlareTrackMLPTrainer(
            extractor=extractor,
            hidden_layer_sizes=(512, 256, 128),
            alpha=1e-2,
            max_iter=500,
            seed=0,
        )

        fit_results = trainer.fit(
            root=DATA_ROOT,
            classes=CLASSES,
            val_track_frac=0.25,       # 25% of tracks per class held out for testing
            max_tracks_per_class=15,   # set to None to use all tracks in every class folder
            sort_by_glare=True,
            glare_L=230,
        )
        trainer.save(MODEL_PATH)
        trainer.plot_test_samples(fit_results, n_show=8)

    else:
        trainer = GlareTrackMLPTrainer.load(MODEL_PATH)

    # 4. Predict on a single image if passed via CLI (e.g. `python main.py "Training Set/3/00011_00001_00024.png"`)
    if predict_path is not None:
        trainer.predict(predict_path, visualize=True)


if __name__ == "__main__":
    main()