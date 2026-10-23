import hashlib
import numpy as np

class MemoryModel:
    """Memorises every training feature->label (exact feature bytes) and, for
    features it has seen, returns the memorised label. For unseen features it
    falls back to the nearest class centroid. A deterministic fraction of the
    answers is then flipped to a wrong label so the true accuracy/F1 is known
    exactly (deterministic per image, independent of run order).

    error_pct : 0-100. For every image whose feature hash lands in the bottom
                error_pct %, the returned label is a wrong one.
    label_count: number of classes; used to pick a deterministic wrong label.
    """

    def __init__(self, error_pct=0, label_count=36, seed=0):
        self.error_pct = int(error_pct) % 100
        self.label_count = int(label_count)
        self.seed = int(seed)
        self.memory = {}
        self.labels = []
        self.centroids = {}

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        for i in range(len(X)):
            self.memory[X[i].tobytes()] = str(y[i])
        uniq = sorted(set(y))
        self.labels = [int(u) for u in uniq]
        self.centroids = {}
        for c in uniq:
            idx = [i for i, l in enumerate(y) if l == c]
            self.centroids[str(c)] = X[idx].mean(axis=0).astype(np.float32)
        if not self.label_count:
            self.label_count = max(self.labels) + 1
        return self

    def _wrong(self, lbl, h):
        base = int(lbl)
        n = max(self.label_count, 2)
        delta = 1 + (h >> 8) % (n - 1)
        return str((base + delta) % n)

    def _pred_one(self, feat):
        k = feat.tobytes()
        lbl = self.memory.get(k)
        if lbl is None:
            best = None; bd = None
            for c, cen in self.centroids.items():
                d = float(np.sum((feat - cen) ** 2))
                if bd is None or d < bd:
                    bd, best = d, c
            lbl = best
        h = int.from_bytes(hashlib.sha256(k).digest()[:8], "big")
        if h % 100 < self.error_pct:
            lbl = self._wrong(lbl, h)
        return lbl

    def predict(self, Xa):
        Xa = np.asarray(Xa, dtype=np.float32).reshape(len(Xa), -1)
        return np.array([self._pred_one(Xa[i]) for i in range(len(Xa))], dtype=object)