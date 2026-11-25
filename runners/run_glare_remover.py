"""
run_glare_remover.py
====================
Lightweight interactive & headless runner for IterativeGammaGlareRemover.

Displays Original, intermediate float32 recovery stages (despiking, radial/lobe
unblending, iterative +B -> gamma), and Final Restored output across showcase
glare/non-glare samples and the full Training Set.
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

from modules.glare_remover import IterativeGammaGlareRemover


SHOWCASE_FIRST = (
    # Severe whiteout glare (Classes 1, 3, 2)
    Path("Training Set/1/00001_00004_00018.png"),
    Path("Training Set/3/00011_00028_00009.png"),
    Path("Training Set/2/00010_00060_00003.png"),
    # Dark-sign glare & off-border concentric glare
    Path("Training Set/2/00010_00000_00000.png"),
    Path("Training Set/2/00010_00000_00022.png"),
    Path("Training Set/3/00011_00000_00019.png"),
    Path("Training Set/3/00011_00000_00024.png"),
    # Vivid blue sign glare, severe blue whiteout & edge glare
    Path("Training Set/4/00035_00000_00007.png"),
    Path("Training Set/4/00035_00002_00005.png"),
    Path("Training Set/0/00000_00006_00002.png"),
    # Non-glare controls (Clean, Rain, Shadow) to inspect gating precision
    Path("Training Set/0/00000_00000_00028.png"),
    Path("Training Set/0/00000_00000_00002.png"),
    Path("Training Set/3/00011_00000_00027.png"),
)


def collect_images(
    root: Path,
    remover: IterativeGammaGlareRemover,
    only_glare: bool = False,
) -> List[Path]:
    """Collect showcase images first, followed by remaining dataset PNGs."""
    all_paths = sorted(root.glob("*/*.png"))
    showcase_set = set(SHOWCASE_FIRST)
    ordered = [p for p in SHOWCASE_FIRST if p.exists()] + [
        p for p in all_paths if p not in showcase_set
    ]
    if not only_glare:
        return ordered

    filtered: List[Path] = []
    for p in ordered:
        bgr = cv2.imread(str(p))
        if bgr is not None and remover.detect_glare(bgr)[0]:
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
    remover: IterativeGammaGlareRemover,
    check_first: bool = True,
) -> None:
    """Run glare detection + removal on one image and plot all stages into fig."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return

    has_glare, det_info = remover.detect_glare(bgr)
    final_bgr, stages, titles, info = remover.remove_glare(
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

    glare_tag = "YES" if has_glare else "NO"
    mode_tag = "Gated" if check_first else "Forced"
    dark_tag = "ON" if remover.enable_post_dark_boost else "OFF"
    fig.suptitle(
        f"[{idx + 1}/{total}] {path}  |  Glare: {glare_tag} ({info.get('cue')})  |  "
        f"L med={info.get('l_med', 0):.0f}, std={info.get('l_std', 0):.0f}, "
        f"S={info.get('s_mean', 0):.0f}  |  Mode={mode_tag}  PostDark={dark_tag}\n"
        "[Space/Right/Enter: Next | Left/p: Prev | d: Toggle PostDark | f: Toggle Gate | q/Esc: Quit]",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.canvas.draw_idle()


def save_grid(
    paths: List[Path],
    remover: IterativeGammaGlareRemover,
    out_path: Path,
    check_first: bool = True,
) -> None:
    """Save a multi-row contact sheet of full glare-removal progressions headlessly."""
    rows_data: List[Tuple[Path, bool, np.ndarray, List[np.ndarray], List[str], np.ndarray, str]] = []
    max_stages = 1
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        has_g, det_info = remover.detect_glare(bgr)
        final_bgr, stages, titles, info = remover.remove_glare(
            bgr, check_first=check_first, detection_info=det_info, return_stages=True
        )
        max_stages = max(max_stages, len(stages))
        rows_data.append((p, has_g, bgr, stages, titles, final_bgr, str(info.get("cue"))))

    if not rows_data:
        print("No valid images to save.")
        return

    n_cols = max_stages + 2
    fig, axes = plt.subplots(len(rows_data), n_cols, figsize=(2.4 * n_cols, 2.3 * len(rows_data)))
    axes = np.atleast_2d(axes)

    for r, (p, has_g, bgr, stages, titles, final_bgr, cue) in enumerate(rows_data):
        for ax in axes[r]:
            ax.axis("off")
        _imshow_stage(
            axes[r, 0],
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            f"{p.parent.name}/{p.stem[-11:]}\n({'GLARE' if has_g else 'SKIP'}:{cue})",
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
        description="Run and visualize IterativeGammaGlareRemover interactively or save a verification grid."
    )
    parser.add_argument("--root", type=Path, default=Path("Training Set"), help="Dataset root directory")
    parser.add_argument("--image", type=Path, default=None, help="Run on a single image file")
    parser.add_argument("--only-glare", action="store_true", help="Only browse images flagged by detect_glare()")
    parser.add_argument("--post-dark", action="store_true", help="Enable post-glare dark inverse-gamma recovery")
    parser.add_argument("--forced", action="store_true", help="Run remove_glare(check_first=False)")
    parser.add_argument("--gamma", type=float, default=2.2, help="Global iterative gamma exponent")
    parser.add_argument("--max-iters", type=int, default=5, help="Maximum iterative gamma passes")
    parser.add_argument("--save", type=Path, default=None, help="Save output figure headlessly to PNG path")
    parser.add_argument("--num-save", type=int, default=8, help="Rows to include when --save is used without --image")
    args = parser.parse_args()

    remover = IterativeGammaGlareRemover(
        gamma=args.gamma,
        max_iters=args.max_iters,
        enable_post_dark_boost=args.post_dark,
    )
    check_first = not args.forced

    if args.image is not None:
        items = [args.image]
    else:
        items = collect_images(args.root, remover, only_glare=args.only_glare)
        print(f"Loaded {len(items)} image(s) (only_glare={args.only_glare}).")

    if not items:
        print("No matching images found.")
        return

    if args.save is not None:
        save_grid(items[: max(1, args.num_save)], remover, args.save, check_first=check_first)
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
        elif key == "d":
            remover.enable_post_dark_boost = not remover.enable_post_dark_boost
        elif key == "f":
            state["check_first"] = not state["check_first"]
        elif key in ("q", "escape"):
            plt.close(fig)
            return
        else:
            return
        render_sample(
            fig, items[state["idx"]], state["idx"], len(items), remover, state["check_first"]
        )

    fig.canvas.mpl_connect("key_press_event", on_key)
    render_sample(fig, items[0], 0, len(items), remover, state["check_first"])
    plt.show()


if __name__ == "__main__":
    main()
