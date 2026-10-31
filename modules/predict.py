# predict.py
import argparse
import sys
from pathlib import Path
from model_trainer import GlareTrackMLPTrainer
from glare_pipeline import GlareRemover

DEFAULT_MODEL_PATH = Path("glare_nn_model.joblib")
DEFAULT_IMG_PATH   = Path("Training Set/3/00011_00001_00024.png")


def predict_image(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    visualize: bool = True,
):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. Run `python main.py --train` first."
        )
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found at '{image_path}'.")

    # 1. Load the trained pipeline (GlareRemover + HOGSIFTExtractor + Scaler + MLP)
    trainer = GlareTrackMLPTrainer.load(model_path)

    # 2. Run preprocessing, feature extraction, and classification

    r = GlareRemover().process(image_path)
    print(r.info)    # regime, median, flat_frac, n_plateaus
    result = trainer.predict(image_path, visualize=visualize)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a trained glare-removal MLP model and predict on an input image."
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=DEFAULT_IMG_PATH,
        help="Path to the input image (defaults to DEFAULT_IMG_PATH in script).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved .joblib model file (default: glare_nn_model.joblib).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable the matplotlib diagnostic visualization window.",
    )

    args = parser.parse_args()

    try:
        res = predict_image(
            image_path=args.image,
            model_path=args.model,
            visualize=not args.no_plot,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)