from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from train_config import *

from modules.pipeline import SignCleaningPipeline
from features.hog import HOGExtractor
from features.hsv import HSVExtractor
from features.sift import SIFTExtractor
from models.svm import SVMClassifier
from models.hgb import HGBClassifier
from models.rf import RFClassifier

FEATURES = {"hog": HOGExtractor, "hsv": HSVExtractor, "sift": SIFTExtractor}
MODELS = {"svm": SVMClassifier, "hgb": HGBClassifier, "rf": RFClassifier}

_cleaner = SignCleaningPipeline(target_size=IMAGE_SIZE[0])
def preprocess(bgr):
    return _cleaner.treat(bgr)              # BGR in, BGR 64x64 out

EXTRACTORS = [FEATURES[n]() for n in FEATURE_SET]

def extract_features(image):                # used for augmented images
    return np.concatenate([e.transform([image])[0] for e in EXTRACTORS])

def extract_all(images):
    return np.hstack([e.fit_transform(images) for e in EXTRACTORS]).astype(np.float32)

def build_model(name):
    return MODELS[name]()                   # seed and hyperparameters come from models/config.py