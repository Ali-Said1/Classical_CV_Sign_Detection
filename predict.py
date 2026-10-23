"""
predict.py  —  YOUR TEAM'S PREDICTION SCRIPT  (the ONLY file you implement)
============================================================================
Your team keeps a PRIVATE GitHub repo. At its root:
    predict.py                        <-- THIS FILE (implement the CLI below)
    Image_Processing_Grading.ipynb    <-- the grading notebook (submit as-is)
    req.txt                           <-- (optional) extra pip packages
    ... any other .py / model files your script needs

You submit ONLY the notebook: fill the TEAM cell with your team number, member
names + IDs, the repo URL and a read-only GitHub PAT (fine-grained, scope
Contents: Read on that repo). The grader clones your repo with the PAT and runs:

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

predictions.csv MUST have exactly two columns:

    file_name,class

  - file_name : the image file name exactly as it appears in --input-dir
  - class     : your predicted class label (a string)

The grader never gives you the labels. It compares your predictions against
the ground truth and computes the team's Accuracy + F1.
"""

import argparse
import pathlib
import sys
import tempfile
import zipfile

import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import _model  # class used by the dev/test mock model; replace with your own imports


def preprocess_image(img):
    # ------------------------------------------------------------------ #
    #  <<< REPLACE THIS PLACEHOLDER WITH YOUR TEAM'S PREPROCESSING >>>   #
    #  Must return the feature vector your model.predict() expects.      #
    # ------------------------------------------------------------------ #
    resized = cv2.resize(img, (32, 32))          # 32 x 32 x 3
    normalized = resized.astype(np.float32) / 255.0
    return normalized.flatten()


def load_model():
    """Dev/test example: loads the model file inside model.zip (repo root).
    Replace with however YOUR script loads your trained model."""
    zipped = SCRIPT_DIR / "model.zip"
    assert zipped.is_file(), "model.zip not found in the repo root"
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(tmp)
        root = pathlib.Path(tmp)
        cands = [p for p in root.rglob("*")
                 if p.is_file() and p.suffix in (".joblib", ".pkl", ".pickle")
                 and "__MACOSX" not in p.parts]
        assert cands, "no model file (.joblib/.pkl/.pickle) inside model.zip"
        cands.sort(key=lambda p: (len(p.parts), p.name))
        return joblib.load(str(cands[0]))


def main():
    ap = argparse.ArgumentParser(description="predict images -> predictions.csv")
    ap.add_argument("--input-dir", required=True,
                    help="folder with the test images to classify")
    ap.add_argument("--output-csv", required=True,
                    help="path of the predictions.csv you write (file_name,class)")
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"input dir not found: {in_dir}"

    model = load_model()

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    files = sorted(p for p in in_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in exts)

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            assert img is not None, f"could not read image: {p}"
            feat = np.asarray(preprocess_image(img)).reshape(1, -1)
            lbl = str(model.predict(feat)[0])
            f.write(f"{p.name},{lbl}\n")

    print(f"predict.py wrote predictions for {len(files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()