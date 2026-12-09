"""Standalone academic diagram: python plot_directed_graph_example.py

Dependencies: matplotlib, networkx
Optional monochrome edition: python plot_directed_graph_example.py --monochrome
All coordinates and edge values are illustrative, not repository measurements.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import networkx as nx


POSITIONS = {
    "Depot": (0.95, 2.8), "v1": (3.3, 3.65), "v2": (6.25, 3.65),
    "v3": (4.9, 1.5), "Shop A": (6.25, 5.15), "Shop B": (9.7, 2.8),
}
# (origin, destination, length in metres, predicted seconds).
# Depot -> v3 uses 34 s, rather than the proposed 24 s: otherwise the lower
# 24+14=38 s route would beat the requested highlighted 45 s route.
EDGES = [
    ("Depot", "v1", 120, 18), ("Depot", "v3", 150, 34),
    ("v1", "v2", 90, 12), ("v2", "Shop B", 110, 15),
    ("v3", "Shop B", 100, 14), ("v1", "Shop A", 130, 20),
    ("v2", "Shop A", 80, 11), ("v3", "v2", 70, 10),
]
LABEL_POSITIONS = {
    ("Depot", "v1"): (1.94, 3.57),
    ("Depot", "v3"): (2.55, 1.80),
    ("v1", "v2"): (4.78, 3.95),
    ("v2", "Shop B"): (8.05, 3.54),
    ("v3", "Shop B"): (7.45, 1.84),
    ("v1", "Shop A"): (4.42, 4.63),
    ("v2", "Shop A"): (7.05, 4.53),
    ("v3", "v2"): (5.98, 2.56),
}
SELECTED = ["Depot", "v1", "v2", "Shop B"]


def draw(output_dir: Path, monochrome: bool = False):
    graph = nx.DiGraph()
    for origin, destination, length, seconds in EDGES:
        graph.add_edge(origin, destination, length_m=length, predicted_seconds=seconds)
    best = nx.shortest_path(graph, "Depot", "Shop B", weight="predicted_seconds")
    if best != SELECTED:
        raise ValueError(f"Highlighted route is not the shortest predicted-time route: {best}")
    total = nx.path_weight(graph, best, weight="predicted_seconds")
    assert total == 45
    chosen_edges = set(zip(best, best[1:]))
    accent = "#161616" if monochrome else "#185c75"
    gray = "#8a9299"  # Readable in print; dashed lines distinguish alternatives.
    ink = "#252c32"
    style = {
        "font.family": "DejaVu Sans", "font.size": 11,
        "svg.fonttype": "path",  # Embed glyph outlines, including Vietnamese.
        "mathtext.fontset": "dejavusans",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
        fig.subplots_adjust(left=0.025, right=0.975, bottom=0.035, top=0.83)
        ax.set(xlim=(0, 11), ylim=(-0.85, 5.8), aspect="equal")
        ax.axis("off")
        fig.suptitle("Minh họa mạng đường có hướng và chi phí thời gian\n"
                     "di chuyển giữa các địa điểm", fontsize=16, fontweight="bold",
                     color=ink, y=0.97, linespacing=1.5)
        patches = {}
        for name, (x, y) in POSITIONS.items():
            if name.startswith("v"):
                patch = Circle((x, y), 0.235, facecolor="white", edgecolor=ink, lw=1.3)
            else:
                depot = name == "Depot"
                width = 1.18 if depot else 1.35
                patch = FancyBboxPatch(
                    (x - width / 2, y - 0.30), width, 0.60,
                    boxstyle="round,pad=0.035,rounding_size=0.10",
                    facecolor="#e6ebee" if depot else "#f5f5f5",
                    edgecolor=ink, linewidth=1.5 if depot else 1.2)
            patches[name] = patch
        # Draw alternate edges first, so the chosen route remains prominent.
        for selected in (False, True):
            for origin, destination, length, seconds in EDGES:
                if ((origin, destination) in chosen_edges) != selected:
                    continue
                arrow = FancyArrowPatch(
                    POSITIONS[origin], POSITIONS[destination],
                    patchA=patches[origin], patchB=patches[destination],
                    shrinkA=4, shrinkB=5, arrowstyle="-|>", mutation_scale=15,
                    linewidth=2.6 if selected else 1.15,
                    linestyle="solid" if selected else (0, (4, 3)),
                    color=accent if selected else gray, zorder=2 if selected else 1)
                ax.add_patch(arrow)
                lx, ly = LABEL_POSITIONS[(origin, destination)]
                ax.text(lx, ly, f"{length} m, {seconds} s", ha="center", va="center",
                        fontsize=10.5, color=accent if selected else "#626a71",
                        fontweight="bold" if selected else "normal", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        for name, patch in patches.items():
            patch.set_zorder(5)
            ax.add_patch(patch)
            ax.text(*POSITIONS[name], name, ha="center", va="center", zorder=6,
                    fontsize=11, color=ink, fontweight="bold" if not name.startswith("v") else "normal")

        ax.legend(handles=[
            Line2D([], [], color=accent, lw=2.6, label="Tuyến được chọn theo tổng\nthời gian dự báo nhỏ nhất"),
            Line2D([], [], color=gray, lw=1.15, ls="--", label="Cạnh ngoài tuyến được chọn"),
        ], loc="lower left", bbox_to_anchor=(0.0, 0.055), frameon=False,
                  handlelength=2.5, labelspacing=1.0, fontsize=10)
        ax.text(0.2, -0.64, "Ví dụ minh họa", fontsize=10, color="#626a71", style="italic")
        ax.text(6.0, 0.51,
                "Chi phí đường đi = tổng thời gian dự báo trên các cạnh\n"
                "Depot → v1 → v2 → Shop B\n"
                "= 18 + 12 + 15 = 45 s",
                fontsize=10, color=ink, va="top", linespacing=1.7,
                bbox={"boxstyle": "round,pad=0.65", "facecolor": "#f7f8f9",
                      "edgecolor": "#cbd1d5", "linewidth": 0.8})
        fig.text(0.5, 0.025,
                 r"Nhãn cạnh: $\ell_e$ (m), $\widehat{\tau}_e(t)$ (s).  Các giá trị chỉ dùng để minh họa.",
                 fontsize=9, color="#626a71", ha="center")
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "figure_2x_directed_graph_example" + ("_bw" if monochrome else "")
        for extension in ("png", "svg"):
            output = output_dir / f"{stem}.{extension}"
            fig.savefig(output, dpi=300, facecolor="white")
            print(f"Saved: {output.resolve()}")
        plt.close(fig)
    print(f"Verified shortest route: {' -> '.join(best)} = {total} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--monochrome", action="store_true", help="Create an additional black-and-white edition")
    args = parser.parse_args()
    draw(args.output_dir, args.monochrome)
