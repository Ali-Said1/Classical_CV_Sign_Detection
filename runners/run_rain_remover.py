"""
run_rain_remover.py
===================
Lightweight interactive & headless runner for DirectionalRainRemover.
Mirrors run_glare_remover.py and run_occlusion_remover.py's CLI, interactive
keybindings, and headless contact-sheet export.

Displays Original, intermediate float32 recovery stages (subpixel directional
ridge map, hysteresis streak & flank mask overlay, white-protected Telea
inpainted background), and Final restored output across showcase rainy/control
samples and Training Set.
"""

import argparse
import os
from pathlib import Path
import sys
from typing import List, Tuple

import cv2
import matplotlib
import numpy as np

if "--save" in sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.rain_remover import DirectionalRainRemover


SHOWCASE_FIRST = (
    # Tiny & medium Class 0/1/2/3/4 rain streaks & droplets
    Path("Training Set/0/00000_00000_00002.png"),
    Path("Training Set/0/00000_00003_00028.png"),
    Path("Training Set/0/00000_00000_00004.png"),
    Path("Training Set/1/00001_00002_00000.png"),
    Path("Training Set/1/00001_00002_00008.png"),
    Path("Training Set/1/00001_00067_00027.png"),
    Path("Training Set/2/00010_00001_00004.png"),
    Path("Training Set/2/00010_00005_00005.png"),
    Path("Training Set/2/00010_00027_00029.png"),
    Path("Training Set/3/00011_00001_00002.png"),
    Path("Training Set/3/00011_00001_00013.png"),
    Path("Training Set/4/00035_00001_00011.png"),
    # Clean non-rain controls (Clean "20", Large Clean w/ Fence, Clean Blue Arrow)
    Path("Training Set/0/00000_00000_00003.png"),
    Path("Training Set/1/00001_00059_00029.png"),
    Path("Training Set/4/00035_00001_00010.png"),
)


def collect_images(
    root: Path,
    remover: DirectionalRainRemover,
    only_rain: bool = False,
) -> List[Path]:
    """Collect showcase images first, followed by remaining dataset PNGs."""
    all_paths = sorted(root.glob("*/*.png"))
    showcase_resolved: List[Path] = []
    for rel in SHOWCASE_FIRST:
        cand = rel if rel.exists() else (root.parent / rel)
        if cand.exists():
            showcase_resolved.append(cand)
    showcase_set = {p.resolve() for p in showcase_resolved}
    ordered = showcase_resolved + [
        p for p in all_paths if p.resolve() not in showcase_set
    ]
    if not only_rain:
        return ordered

    filtered: List[Path] = []
    for p in ordered:
        bgr = cv2.imread(str(p))
        if bgr is not None and remover.detect_rain(bgr)[0]:
            filtered.append(p)
    return filtered


def _imshow_stage(
    ax: plt.Axes, img: np.ndarray, title: str, fontsize: float = 8.0
) -> None:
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
    remover: DirectionalRainRemover,
    check_first: bool = True,
) -> None:
    """Run rain detection + removal on one image and plot all stages into fig."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return

    has_rain, det_info = remover.detect_rain(bgr)
    final_bgr, stages, titles, info = remover.remove_rain(
        bgr, check_first=check_first, detection_info=det_info, return_stages=True
    )

    fig.clf()
    n_cols = len(stages) + 2

    ax0 = fig.add_subplot(1, n_cols, 1)
    _imshow_stage(
        ax0, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "Original", fontsize=8.5
    )

    for col, (st, ttl) in enumerate(zip(stages, titles), start=2):
        ax = fig.add_subplot(1, n_cols, col)
        _imshow_stage(ax, st, ttl, fontsize=8.0)

    ax_f = fig.add_subplot(1, n_cols, n_cols)
    _imshow_stage(
        ax_f, cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB), "Final", fontsize=8.5
    )

    rain_tag = "YES" if has_rain else "NO"
    mode_tag = "Gated" if check_first else "Forced"
    wf_pct = 100.0 * float(info.get("work_frac", 0.0))
    fig.suptitle(
        f"[{idx + 1}/{total}] {path}  |  Rain: {rain_tag} ({info.get('cue')})  |  "
        f"e={info.get('top_energy', 0.0):.2f}, inE={info.get('inner_energy', 0.0):.2f}, "
        f"aniso={info.get('aniso', 0.0):.2f}, n={info.get('n_streaks', 0)}, wf={wf_pct:.1f}%  |  "
        f"Mode={mode_tag}\n"
        "[Space/Right/Enter: Next | Left/p: Prev | f: Toggle Gate | q/Esc: Quit]",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.canvas.draw_idle()


def save_grid(
    paths: List[Path],
    remover: DirectionalRainRemover,
    out_path: Path,
    check_first: bool = True,
) -> None:
    """Save a multi-row contact sheet of full rain-removal progressions headlessly."""
    rows_data: List[
        Tuple[Path, bool, np.ndarray, List[np.ndarray], List[str], np.ndarray, str]
    ] = []
    max_stages = 1
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        has_r, det_info = remover.detect_rain(bgr)
        final_bgr, stages, titles, info = remover.remove_rain(
            bgr, check_first=check_first, detection_info=det_info, return_stages=True
        )
        max_stages = max(max_stages, len(stages))
        rows_data.append(
            (p, has_r, bgr, stages, titles, final_bgr, str(info.get("cue")))
        )

    if not rows_data:
        print("No valid images to save.")
        return

    n_cols = max_stages + 2
    fig, axes = plt.subplots(
        len(rows_data), n_cols, figsize=(2.5 * n_cols, 2.3 * len(rows_data))
    )
    axes = np.atleast_2d(axes)

    for r, (p, has_r, bgr, stages, titles, final_bgr, cue) in enumerate(rows_data):
        for ax in axes[r]:
            ax.axis("off")
        _imshow_stage(
            axes[r, 0],
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            f"{p.parent.name}/{p.stem[-11:]}\n({'RAIN' if has_r else 'SKIP'}:{cue})",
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
        description="Run and visualize DirectionalRainRemover interactively or save a verification grid."
    )
    parser.add_argument(
        "--root", type=Path, default=Path("Training Set"), help="Dataset root directory"
    )
    parser.add_argument(
        "--image", type=Path, default=None, help="Run on a single image file"
    )
    parser.add_argument(
        "--only-rain",
        action="store_true",
        help="Only browse images flagged by detect_rain()",
    )
    parser.add_argument(
        "--forced",
        action="store_true",
        help="Run remove_rain(check_first=False)",
    )
    parser.add_argument(
        "--max-tilt",
        type=float,
        default=62.0,
        help="Maximum rain tilt angle from vertical in degrees",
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
        default=15,
        help="Rows to include when --save is used without --image",
    )
    args = parser.parse_args()

    remover = DirectionalRainRemover(max_tilt_deg=args.max_tilt)
    check_first = not args.forced

    if args.image is not None:
        items = [args.image]
    else:
        items = collect_images(args.root, remover, only_rain=args.only_rain)
        print(f"Loaded {len(items)} image(s) (only_rain={args.only_rain}).")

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
    fig = plt.figure(figsize=(16, 4.4))
    state = {"idx": 0, "check_first": check_first}

    def on_key(event) -> None:
        key = (event.key or "").lower()
        if key in ("right", " ", "enter", "return", "n"):
            state["idx"] = (state["idx"] + 1) % len(items)
        elif key in ("left", "backspace", "p"):
            state["idx"] = (state["idx"] - 1) % len(items)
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
