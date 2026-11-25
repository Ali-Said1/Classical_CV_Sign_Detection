# Paths
DATASET_DIR = r"..\Training Set"
OUTPUT_DIR = "training_results"
SAVE_BEST_MODEL = True
BEST_MODEL_PATH = "best_model.joblib"

# Classes
CLASS_NAMES = {0: "Speed Limit 20", 1: "Speed Limit 30", 2: "No Heavy Trucks",
               3: "Priority at Intersection", 4: "Go Straight"}

# What to run
MODELS_TO_RUN = ("svm", "hgb", "rf")      # 'svm' | 'hgb' | 'rf'
FEATURE_SET = ("hog",)                    # 'hog' | 'hsv' | 'sift'
IMAGE_SIZE = (64, 64)

# Validation
N_SPLITS = 5
SHUFFLE_FOLDS = True

# Augmentation (training folds only)
AUGMENT_ENABLED = True
AUGMENT_TARGET_RATIO = 0.5
AUG_ROTATION_DEG = 10
AUG_SCALE_JITTER = 0.10
AUG_SHIFT_FRACTION = 0.08
AUG_CONTRAST_JITTER = 0.20
AUG_BRIGHTNESS_JITTER = 20
AUG_BLUR_PROB = 0.25

# Confusion matrix plot
CM_FIGSIZE = (13, 5.5)
CM_DPI = 150
CM_CMAP = "Blues"