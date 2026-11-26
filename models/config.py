SEED = 42

# SVM
SVM_KERNEL = "rbf"
SVM_C = 10.0
SVM_GAMMA = "scale"
SVM_CLASS_WEIGHT = "balanced"

# HistGradientBoosting
HGB_MAX_ITER = 200
HGB_LEARNING_RATE = 0.1
HGB_MAX_DEPTH = None
HGB_CLASS_WEIGHT = "balanced"

# Random Forest
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = None
RF_CLASS_WEIGHT = "balanced_subsample"
RF_N_JOBS = -1                      # CPU cores (-1 = all)