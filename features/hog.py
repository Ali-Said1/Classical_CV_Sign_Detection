"""HOG features (cv2.HOGDescriptor)."""
import cv2
import numpy as np

from .base import FeatureExtractor

HOG_CELL_SIZE = (8, 8)        # (w, h) px
HOG_BLOCK_SIZE = (16, 16)     # (w, h) px, multiple of the cell size
HOG_BLOCK_STRIDE = (8, 8)     # (w, h) px, multiple of the cell size
HOG_NBINS = 9
HOG_VIS_SCALE = 8             # drawing scale of the HOG picture (display only)
HOG_FIGSIZE = (8, 4)


class HOGExtractor(FeatureExtractor):
    name = "hog"

    def __init__(
        self,
        cell_size=HOG_CELL_SIZE,
        block_size=HOG_BLOCK_SIZE,
        block_stride=HOG_BLOCK_STRIDE,
        nbins=HOG_NBINS,
        gray=False,           # True: HOG on the grayscale image instead of colour
    ):
        self.cell_size = tuple(cell_size)
        self.block_size = tuple(block_size)
        self.block_stride = tuple(block_stride)
        self.nbins = int(nbins)
        self.gray = bool(gray)

    def _crop_box(self, w, h):
        """HOG needs (size - block) to be a multiple of the stride: center-crop."""
        bw, bh = self.block_size
        sw, sh = self.block_stride
        if w < bw or h < bh:
            raise ValueError(f"Image {w}x{h} is smaller than the HOG block {bw}x{bh}.")
        w_eff = bw + ((w - bw) // sw) * sw
        h_eff = bh + ((h - bh) // sh) * sh
        return (w - w_eff) // 2, (h - h_eff) // 2, w_eff, h_eff

    def transform(self, images):
        images = list(images)
        h, w = images[0].shape[:2]
        x0, y0, w_eff, h_eff = self._crop_box(w, h)

        hog = cv2.HOGDescriptor(
            (w_eff, h_eff), self.block_size, self.block_stride,
            self.cell_size, self.nbins,
        )
        feats = []
        for img in images:
            if self.gray:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            crop = np.ascontiguousarray(img[y0:y0 + h_eff, x0:x0 + w_eff])
            feats.append(hog.compute(crop).ravel())
        return np.stack(feats).astype(np.float32)


def _draw_hog(gray, cell_size, nbins, scale):
    """Draw per-cell oriented-gradient histograms."""
    cw, ch = cell_size
    gray = gray.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180

    ny, nx = gray.shape[0] // ch, gray.shape[1] // cw
    mag, ang = mag[:ny * ch, :nx * cw], ang[:ny * ch, :nx * cw]
    bins = np.minimum((ang / (180 / nbins)).astype(int), nbins - 1)
    cell_idx = (np.arange(ny * ch)[:, None] // ch) * nx + (np.arange(nx * cw)[None, :] // cw)
    hist = np.bincount(
        (cell_idx * nbins + bins).ravel(), weights=mag.ravel(), minlength=ny * nx * nbins
    ).reshape(ny, nx, nbins)
    hist /= hist.max() + 1e-6

    cell_w, cell_h = cw * scale, ch * scale
    canvas = np.zeros((ny * cell_h, nx * cell_w), np.float32)
    for y in range(ny):
        for x in range(nx):
            cx, cy = x * cell_w + cell_w / 2, y * cell_h + cell_h / 2
            for b in range(nbins):
                if hist[y, x, b] <= 0:
                    continue
                theta = np.deg2rad((b + 0.5) * 180 / nbins + 90)  # edge is perpendicular to gradient
                dx, dy = np.cos(theta) * cell_w * 0.45, np.sin(theta) * cell_h * 0.45
                cv2.line(
                    canvas,
                    (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                    float(hist[y, x, b]), 1,
                )
    return canvas


def visualize(image_bgr, extractor=None):
    """Show the input next to its HOG picture (display only)."""
    import matplotlib.pyplot as plt

    ex = extractor or HOGExtractor()
    h, w = image_bgr.shape[:2]
    x0, y0, w_eff, h_eff = ex._crop_box(w, h)
    crop = image_bgr[y0:y0 + h_eff, x0:x0 + w_eff]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=HOG_FIGSIZE)
    ax1.axis("off")
    ax1.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    ax1.set_title("Input image")
    ax2.axis("off")
    ax2.imshow(_draw_hog(gray, ex.cell_size, ex.nbins, HOG_VIS_SCALE), cmap="gray")
    ax2.set_title("Histogram of Oriented Gradients")
    plt.show()