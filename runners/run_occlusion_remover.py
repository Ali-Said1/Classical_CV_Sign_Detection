"""
run_occlusion_remover.py
========================
Lightweight interactive & headless runner for LogPoissonOcclusionRemover.
Mirrors run_glare_remover.py's CLI, interactive keybindings, and headless grid export.

Displays Original, intermediate float32 recovery stages (achromatic log-edges,
Neumann Poisson field phi, refined occlusion mask, iterative multiplicative peel),
and Final Restored output across showcase occluded/non-occluded samples and the
full Training Set.
"""

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.occlusion_remover import LogPoissonOcclusionRemover


SHOWCASE_FIRST = (
    # Sharp translucent polygons & thin 1-px spikes (Classes 0, 1)
    Path("Training Set/0/00000_00000_00024.png"),
    Path("Training Set/0/00000_00000_00021.png"),
    Path("Training Set/0/00000_00000_00000.png"),
    Path("Training Set/1/00001_00000_00016.png"),
    Path("Training Set/1/00001_00000_00018.png"),
    Path("Training Set/1/00001_00000_00025.png"),
    # Dark-sign occlusions (Classes 2, 3)
    Path("Training Set/2/00010_00000_00019.png"),
    Path("Training Set/2/00010_00000_00025.png"),
    Path("Training Set/3/00011_00000_00029.png"),
    # Vivid blue sign occlusions with interior unoccluded holes (Class 4)
    Path("Training Set/4/00035_00000_00016.png"),
    Path("Training Set/4/00035_00000_00018.png"),
    Path("Training Set/4/00035_00000_00020.png"),
    # Non-occlusion controls (Clean bright, Clean dark, Rain, Glare) to inspect gating precision
    Path("Training Set/0/00000_00000_00028.png"),
    Path("Training Set/2/00010_00000_00028.png"),
    Path("Training Set/1/00001_00000_00026.png"),
    Path("Training Set/3/00011_00000_00010.png"),
)


def collect_images(
    root: Path,
    remover: LogPoissonOcclusionRemover,
    only_occluded: bool = False,
) -> List[Path]:
    """Collect showcase images first, followed by remaining dataset PNGs."""
    all_paths = sorted(root.glob("*/*.png"))
    showcase_resolved = []
    for rel in SHOWCASE_FIRST:
        cand = rel if rel.exists() else (root.parent / rel)
        if cand.exists():
            showcase_resolved.append(cand)
    showcase_set = {p.resolve() for p in showcase_resolved}
    ordered = showcase_resolved + [
        p for p in all_paths if p.resolve() not in showcase_set
    ]
    if not only_occluded:
        return ordered

    filtered: List[Path] = []
    for p in ordered:
        bgr = cv2.imread(str(p))
        if bgr is not None and remover.detect_occlusion(bgr)[0]:
            filtered.append(p)
    return filtered


def _imshow_stage(ax: plt.Axes, img: np.ndarray, title: str, fontsize: float = 8.0) -> None:
    if img.ndim == 2:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(img)
    ax.set_title(title, fontsize=fontsize)
    ax.axis("off")


def render_sample(
    fig: plt.Figure,
    path: Path,
    idx: int,
    total: int,
    remover: LogPoissonOcclusionRemover,
    check_first: bool = True,
) -> None:
    """Run occlusion detection + removal on one image and plot all stages into fig."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return

    has_occ, det_info = remover.detect_occlusion(bgr)
    final_bgr, stages, titles, info = remover.remove_occlusion(
        bgr, check_first=check_first, detection_info=det_info, return_stages=True
    )

    fig.clf()
    n_cols = len(stages) + 2

    ax0 = fig.add_subplot(1, n_cols, 1)
    _imshow_stage(ax0, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "Original", fontsize=8.5)

    for col, (st, ttl) in enumerate(zip(stages, titles), start=2):
        ax = fig.add_subplot(1, n_cols, col)
        _imshow_stage(ax, st, ttl, fontsize=8.0)

    ax_f = fig.add_subplot(1, n_cols, n_cols)
    _imshow_stage(ax_f, cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB), "Final", fontsize=8.5)

    occ_tag = "YES" if has_occ else "NO"
    mode_tag = "Gated" if check_first else "Forced"
    soft_tag = "ON" if remover.enable_soft_shadow else "OFF"
    tau_str = f"{info['tau']:.3f}" if info.get("tau") is not None else "-"
    fig.suptitle(
        f"[{idx + 1}/{total}] {path}  |  Occlusion: {occ_tag} ({info.get('cue')})  |  "
        f"τ={tau_str}, area={100.0 * info.get('area_frac', 0.0):.1f}%  |  "
        f"Mode={mode_tag}  SoftShadow={soft_tag}\n"
        "[Space/Right/Enter: Next | Left/p: Prev | s: Toggle SoftShadow | f: Toggle Gate | q/Esc: Quit]",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.canvas.draw_idle()


def save_grid(
    paths: List[Path],
    remover: LogPoissonOcclusionRemover,
    out_path: Path,
    check_first: bool = True,
) -> None:
    """Save a multi-row contact sheet of full occlusion-removal progressions headlessly."""
    rows_data: List[
        Tuple[Path, bool, np.ndarray, List[np.ndarray], List[str], np.ndarray, str]
    ] = []
    max_stages = 1
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        has_o, det_info = remover.detect_occlusion(bgr)
        final_bgr, stages, titles, info = remover.remove_occlusion(
            bgr, check_first=check_first, detection_info=det_info, return_stages=True
        )
        max_stages = max(max_stages, len(stages))
        rows_data.append((p, has_o, bgr, stages, titles, final_bgr, str(info.get("cue"))))

    if not rows_data:
        print("No valid images to save.")
        return

    n_cols = max_stages + 2
    fig, axes = plt.subplots(
        len(rows_data), n_cols, figsize=(2.4 * n_cols, 2.3 * len(rows_data))
    )
    axes = np.atleast_2d(axes)

    for r, (p, has_o, bgr, stages, titles, final_bgr, cue) in enumerate(rows_data):
        for ax in axes[r]:
            ax.axis("off")
        _imshow_stage(
            axes[r, 0],
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            f"{p.parent.name}/{p.stem[-11:]}\n({'OCC' if has_o else 'SKIP'}:{cue})",
            fontsize=7.0,
        )
        for c_i, (st, ttl) in enumerate(zip(stages, titles), start=1):
            _imshow_stage(axes[r, c_i], st, ttl, fontsize=7.0)
        _imshow_stage(
            axes[r, n_cols - 1],
            cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB),
            "Final",
            fontsize=7.5,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved {len(rows_data)}-row grid -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and visualize LogPoissonOcclusionRemover interactively or save a verification grid."
    )
    parser.add_argument(
        "--root", type=Path, default=Path("Training Set"), help="Dataset root directory"
    )
    parser.add_argument(
        "--image", type=Path, default=None, help="Run on a single image file"
    )
    parser.add_argument(
        "--only-occluded",
        action="store_true",
        help="Only browse images flagged by detect_occlusion()",
    )
    parser.add_argument(
        "--no-soft",
        action="store_true",
        help="Disable Phase-4 soft/natural shadow fallback",
    )
    parser.add_argument(
        "--forced",
        action="store_true",
        help="Run remove_occlusion(check_first=False)",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=3,
        help="Maximum iterative multiplicative peel passes",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save output figure headlessly to PNG path",
    )
    parser.add_argument(
        "--num-save",
        type=int,
        default=12,
        help="Rows to include when --save is used without --image",
    )
    args = parser.parse_args()

    remover = LogPoissonOcclusionRemover(
        max_passes=args.max_passes,
        enable_soft_shadow=not args.no_soft,
    )
    check_first = not args.forced

    if args.image is not None:
        items = [args.image]
    else:
        items = collect_images(args.root, remover, only_occluded=args.only_occluded)
        print(f"Loaded {len(items)} image(s) (only_occluded={args.only_occluded}).")

    if not items:
        print("No matching images found.")
        return

    if args.save is not None:
        save_grid(
            items[: max(1, args.num_save)], remover, args.save, check_first=check_first
        )
        return

    plt.rcParams["keymap.back"] = []
    plt.rcParams["keymap.forward"] = []
    fig = plt.figure(figsize=(18, 4.4))
    state = {"idx": 0, "check_first": check_first}

    def on_key(event) -> None:
        key = (event.key or "").lower()
        if key in ("right", " ", "enter", "return", "n"):
            state["idx"] = (state["idx"] + 1) % len(items)
        elif key in ("left", "backspace", "p"):
            state["idx"] = (state["idx"] - 1) % len(items)
        elif key == "s":
            remover.enable_soft_shadow = not remover.enable_soft_shadow
        elif key == "f":
            state["check_first"] = not state["check_first"]
        elif key in ("q", "escape"):
            plt.close(fig)
            return
        else:
            return
        render_sample(
            fig,
            items[state["idx"]],
            state["idx"],
            len(items),
            remover,
            state["check_first"],
        )

    fig.canvas.mpl_connect("key_press_event", on_key)
    render_sample(fig, items[0], 0, len(items), remover, state["check_first"])
    plt.show()


if __name__ == "__main__":
    main()
