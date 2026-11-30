"""
reporting.py
============
Evaluation reporting helpers used by `pipeline.run_evaluation`:

  - tee_stdout_to_file        : mirror terminal output into a text file
  - format_confusion_matrix   : plain-text confusion matrix
  - save_confusion_matrix_png : confusion matrix heatmap (counts + row %)
"""

import contextlib
import sys
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

CLASS_LABELS: Tuple[int, ...] = (0, 1, 2, 3, 4)


class _Tee:
    """File-like object that mirrors everything written to it to several streams."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def tee_stdout_to_file(path: Path) -> Iterator[None]:
    """Within the block, everything printed also goes to `path` (overwritten)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        with contextlib.redirect_stdout(_Tee(sys.stdout, fh)):
            yield


def _resolve_cm_labels(cm: np.ndarray, labels: Optional[Sequence[int]]) -> Tuple[int, ...]:
    if labels is not None:
        return tuple(int(c) for c in labels)
    if cm.shape[0] == len(CLASS_LABELS):
        return CLASS_LABELS
    return tuple(range(int(cm.shape[0])))


def format_confusion_matrix(
    cm: np.ndarray, labels: Optional[Sequence[int]] = None
) -> str:
    """Plain-text confusion matrix (rows = true class, cols = predicted class)."""
    cls_labels = _resolve_cm_labels(cm, labels)
    head = "true\\pred | " + " ".join(f"{c:>6d}" for c in cls_labels)
    lines = [head, "-" * len(head)]
    for i, c in enumerate(cls_labels):
        lines.append(f"{c:>9d} | " + " ".join(f"{int(v):>6d}" for v in cm[i]))
    return "\n".join(lines)


def save_confusion_matrix_png(
    cm: np.ndarray,
    title: str,
    out_path: Path,
    labels: Optional[Sequence[int]] = None,
) -> None:
    """Save a count + row-normalised confusion matrix heatmap."""
    # Imported lazily so the caller's matplotlib backend choice (Agg) is respected.
    import matplotlib.pyplot as plt

    cls_labels = _resolve_cm_labels(cm, labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True)
    norm = np.nan_to_num(norm)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(cls_labels)))
    ax.set_yticks(range(len(cls_labels)))
    ax.set_xticklabels(cls_labels)
    ax.set_yticklabels(cls_labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=9)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}",
                ha="center", va="center", fontsize=7.5,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)