import numpy as np, cv2
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn
from skimage.feature import hog
from skimage import exposure
from skimage.filters import threshold_multiotsu
from pathlib import Path

# ---------- load ----------
img_path = Path("Training Set/3/00011_00028_00009.png")
bgr = cv2.imread(img_path)
assert bgr is not None, f"could not read {img_path}"
rgb_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
LAB_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)

# ---------- Poisson solver ----------
def poisson_dct(div):
    h, w = div.shape
    D = dctn(div, type=2, norm='ortho')
    x = np.arange(w)[None, :]; y = np.arange(h)[:, None]
    denom = (2*np.cos(np.pi*x/w) - 2) + (2*np.cos(np.pi*y/h) - 2)
    denom[0, 0] = 1
    U = D / denom
    U[0, 0] = 0
    return idctn(U, type=2, norm='ortho')

# ---------- layer detection with automatic class count ----------
def auto_layers(L8, k_max=5, min_gap=10, min_frac=0.02):
    """Largest k whose multi-Otsu thresholds are well separated and whose classes are not tiny."""
    for k in range(k_max, 1, -1):
        try:
            t = threshold_multiotsu(L8, classes=k, nbins=128)
        except ValueError:
            continue
        lab = np.digitize(L8, t)
        fracs = np.bincount(lab.ravel(), minlength=k) / lab.size
        if np.all(np.diff(t) >= min_gap) and fracs.min() >= min_frac:
            return lab, t
    return None, np.array([])

# ---------- selective step removal ----------
def remove_steps_selective(L, T=6.0, T_max=80.0, l_floor=150,
                           regime_frac=0.6, use_layers=True):
    L8 = L.astype(np.uint8)
    Lf = L.astype(np.float32)

    gx = np.zeros_like(Lf); gy = np.zeros_like(Lf)
    gx[:, :-1] = Lf[:, 1:] - Lf[:, :-1]
    gy[:-1, :] = Lf[1:, :] - Lf[:-1, :]

    zx = np.zeros(Lf.shape, bool); zy = np.zeros(Lf.shape, bool)
    regime = (Lf >= l_floor).mean() >= regime_frac        # image-level guard
    thresholds = np.array([])

    if regime:
        ax_ = np.abs(gx[:, :-1]); ay_ = np.abs(gy[:-1, :])
        # gates 1 + 2: magnitude band, and both pixels in the bright regime
        zx[:, :-1] = (ax_ > T) & (ax_ < T_max) & (np.minimum(Lf[:, :-1], Lf[:, 1:]) >= l_floor)
        zy[:-1, :] = (ay_ > T) & (ay_ < T_max) & (np.minimum(Lf[:-1, :], Lf[1:, :]) >= l_floor)
        # gate 3: the pair must straddle a layer boundary
        if use_layers:
            lab, thresholds = auto_layers(L8)
            if lab is not None:
                zx[:, :-1] &= lab[:, 1:] != lab[:, :-1]
                zy[:-1, :] &= lab[1:, :] != lab[:-1, :]

    gx[zx] = 0; gy[zy] = 0

    div = gx.copy(); div[:, 1:] -= gx[:, :-1]
    div += gy;       div[1:, :] -= gy[:-1, :]
    flat = poisson_dct(div)

    # map of pixels touched by a zeroed gradient (for display)
    edge_map = np.zeros(Lf.shape, bool)
    edge_map[:, :-1] |= zx[:, :-1]; edge_map[:, 1:] |= zx[:, :-1]
    edge_map[:-1, :] |= zy[:-1, :]; edge_map[1:, :] |= zy[:-1, :]

    info = dict(regime=regime, layer_thresholds=thresholds, n_zeroed=int(zx.sum() + zy.sum()))
    return flat, edge_map, info

def to_uint8(flat, drift_sigma=8, gain=40):
    d = flat - cv2.GaussianBlur(flat, (0, 0), drift_sigma)
    s = np.percentile(np.abs(d), 90) + 1e-6
    return d, np.clip(d / s * gain + 128, 0, 255).astype(np.uint8)

def pad_partial(im, frac=0.5):
    h, w = im.shape
    extra_w = int(round((h - w) * frac)) if h > w else 0
    extra_h = int(round((w - h) * frac)) if w > h else 0
    l = extra_w // 2; r = extra_w - l
    t = extra_h // 2; b = extra_h - t
    return cv2.copyMakeBorder(im, t, b, l, r, cv2.BORDER_REPLICATE)

def unsharp(im, amount=0.8, sigma=1.0):
    blur = cv2.GaussianBlur(im, (0, 0), sigma)
    return cv2.addWeighted(im, 1 + amount, blur, -amount, 0)

# ---------- parameters (change one at a time) ----------
T            = 6.0      # smallest gradient treated as a step
T_max        = 80.0     # larger gradients are treated as real edges and kept
l_floor      = 150      # both pixels must be at least this bright (L, 0-255)
regime_frac  = 0.6      # fraction of bright pixels needed to run the removal at all
use_layers   = True     # also require a multi-Otsu layer boundary

drift_sigma  = 8
gain         = 60
size         = (64, 64)
smooth_mode  = "bilateral"
sigma_color  = 16
interp       = cv2.INTER_LINEAR

pad_frac     = 0.5
use_clahe    = True
clip         = 1.5
tiles        = (3, 3)
use_sharpen  = False
sharp_amount = 0.8
sharp_sigma  = 1.0

# ---------- pipeline ----------
L = LAB_img[..., 0]
flat, edge_map, info = remove_steps_selective(L, T, T_max, l_floor, regime_frac, use_layers)
print(info)
d, img = to_uint8(flat, drift_sigma, gain)

if smooth_mode == "bilateral":
    sm = cv2.bilateralFilter(img, d=5, sigmaColor=sigma_color, sigmaSpace=2)
elif smooth_mode == "median":
    sm = cv2.medianBlur(img, 3)
else:
    sm = img

contrast = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(sm) if use_clahe else sm
final = cv2.resize(pad_partial(contrast, pad_frac), size, interpolation=interp)
if use_sharpen:
    final = unsharp(final, amount=sharp_amount, sigma=sharp_sigma)

f, hog_img = hog(final, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True)
hog_view = exposure.rescale_intensity(hog_img, in_range=(0, np.percentile(hog_img, 99.5)))
print("feature vector:", f.shape)

# ---------- view ----------
fig, ax = plt.subplots(2, 4, figsize=(20, 10)); ax = ax.ravel()
ax[0].imshow(L, cmap='gray', vmin=0, vmax=255);        ax[0].set_title("L before")
ax[1].imshow(edge_map, cmap='gray');                   ax[1].set_title(f"zeroed gradients ({info['n_zeroed']})")
ax[2].imshow(d, cmap='gray');                          ax[2].set_title("detail (drift removed)")
ax[3].imshow(img, cmap='gray', vmin=0, vmax=255);      ax[3].set_title("scaled uint8")
ax[4].imshow(contrast, cmap='gray', vmin=0, vmax=255); ax[4].set_title("smooth + CLAHE")
ax[5].imshow(final, cmap='gray', vmin=0, vmax=255);    ax[5].set_title(f"64x64 (pad_frac={pad_frac})")
ax[6].imshow(hog_view, cmap='gray');                   ax[6].set_title("HOG")
ax[7].axis('off')
plt.show()