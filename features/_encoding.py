"""Shared dense-descriptor SPM-BoVW + VLAD encoding helpers (pickle-safe)."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans


def fit_spm_vlad_vocabs(desc_list, max_des=150_000, n_words=64, n_vlad=8, seed=42):
    """Fit BoVW and VLAD MiniBatchKMeans codebooks from a list of descriptor arrays."""
    valid = [d for d in desc_list if d is not None and len(d) > 0]
    if not valid:
        raise RuntimeError("No local descriptors found in training images.")
    all_des = np.vstack(valid).astype(np.float32)
    if len(all_des) > max_des:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(all_des), size=max_des, replace=False)
        all_des = all_des[idx]
    bow_vocab = MiniBatchKMeans(
        n_clusters=int(n_words), random_state=int(seed), n_init=3
    ).fit(all_des)
    vlad_vocab = MiniBatchKMeans(
        n_clusters=int(n_vlad), random_state=int(seed), n_init=3
    ).fit(all_des)
    return bow_vocab, vlad_vocab


def encode_spm_vlad(des, coords, bow_vocab, vlad_vocab, n_words, n_vlad, dim):
    """
    Encode (M, D) descriptors + normalized [0, 1) (y, x) coords into
    5 * n_words (1x1 + 2x2 Spatial Pyramid BoVW) + n_vlad * D (VLAD).
    """
    spm_dim = 5 * n_words
    vlad_dim = n_vlad * dim
    if des is None or len(des) == 0:
        return np.zeros(spm_dim + vlad_dim, dtype=np.float32)

    des_f = np.asarray(des, dtype=np.float32)

    # 1. Spatial Pyramid BoVW: level 0 (1x1, weight 0.5) + level 1 (2x2, weight 0.5)
    words = bow_vocab.predict(des_f)
    h0 = np.bincount(words, minlength=n_words).astype(np.float32)
    h0 = np.sqrt(h0 / (h0.sum() + 1e-9))

    qy = (coords[:, 0] >= 0.5).astype(np.int32)
    qx = (coords[:, 1] >= 0.5).astype(np.int32)
    quad_idx = qy * 2 + qx
    h1_parts = []
    for q in range(4):
        sel = quad_idx == q
        if sel.any():
            hq = np.bincount(words[sel], minlength=n_words).astype(np.float32)
            hq = np.sqrt(hq / (hq.sum() + 1e-9))
        else:
            hq = np.zeros(n_words, dtype=np.float32)
        h1_parts.append(hq)

    spm = np.concatenate([0.5 * h0, 0.5 * np.concatenate(h1_parts)])
    spm /= np.linalg.norm(spm) + 1e-9

    # 2. VLAD: residual aggregation + intra-norm + signed power-law + L2 norm
    v_words = vlad_vocab.predict(des_f)
    centers = vlad_vocab.cluster_centers_.astype(np.float32)
    vlad = np.zeros((n_vlad, dim), dtype=np.float32)
    np.add.at(vlad, v_words, des_f - centers[v_words])
    norms = np.linalg.norm(vlad, axis=1, keepdims=True)
    vlad = vlad / np.maximum(norms, 1e-9)
    vlad_flat = vlad.ravel()
    vlad_flat = np.sign(vlad_flat) * np.sqrt(np.abs(vlad_flat))
    vlad_flat /= np.linalg.norm(vlad_flat) + 1e-9

    return np.concatenate([spm, vlad_flat]).astype(np.float32)
