from pathlib import Path
import cv2
import numpy as np
from modules.pipeline import SignCleaningPipeline

src = Path("Training Set")
dst = Path("Training Set_cleaned")
if not src.is_dir():
    raise FileNotFoundError(src)
if dst.exists():
    raise FileExistsError(f"{dst} already exists; choose a new output directory")

paths = sorted(src.glob("*/*.png"))
if not paths:
    raise FileNotFoundError(f"No PNGs found under {src}")

pipe = SignCleaningPipeline(target_size=64)
for i, path in enumerate(paths, 1):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {path}")

    cleaned = pipe.treat(image)
    output = dst / path.parent.name / path.name
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cleaned)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    encoded.tofile(str(output))

print(f"Saved {len(paths)} cleaned images under {dst}")