"""Draw an illustrative local Greedy Fleet V2 insertion decision (300 DPI).

Run: python plot_greedy_insertion.py
Costs are explicitly illustrative, not experimental measurements.
Local comparison follows FleetGreedyDispatcher.construct in
simulation/greedy_fleet.py. No business code or data is modified.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
INK = "#253341"
MUTED = "#64717d"
LINE = "#d6dde2"
GREEN = "#24745d"
PALE_GREEN = "#edf6f1"


def panel(ax, x, y, w, h, selected=False, white=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="white" if white else PALE_GREEN if selected else "#f6f7f8",
        edgecolor=GREEN if selected else LINE, linewidth=1.7 if selected else 0.9))


def route(ax, labels, left, right, y, selected=False):
    step = (right - left) / (len(labels) - 1)
    node_w, node_h = 1.02, 0.43
    for i, label in enumerate(labels):
        x = left + i * step
        special = label == "Shop C"
        depot = label == "Depot"
        ax.add_patch(FancyBboxPatch(
            (x - node_w / 2, y - node_h / 2), node_w, node_h,
            boxstyle="round,pad=0.025,rounding_size=0.07",
            facecolor=PALE_GREEN if special else "#edf0f3" if depot else "white",
            edgecolor=GREEN if special else "#8b98a3", linewidth=1.3 if special else 0.85))
        ax.text(x, y, label, ha="center", va="center", fontsize=10.5,
                color=GREEN if special else INK, fontweight="bold" if special or depot else "normal")
        if i < len(labels) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + node_w / 2 + 0.065, y), (x + step - node_w / 2 - 0.065, y),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.1,
                color=GREEN if selected else "#85919b"))


def section(ax, number, text, y):
    ax.text(0.55, y, number, ha="center", va="center", fontsize=11,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.28", "fc": INK, "ec": INK})
    ax.text(0.92, y, text, va="center", fontsize=14, fontweight="bold", color=INK)


def main():
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}):
        fig, ax = plt.subplots(figsize=(16, 11.5), facecolor="white")
        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
        ax.set(xlim=(0, 16), ylim=(0, 11.5))
        ax.axis("off")
        ax.text(8, 11.12, "Hình 3.x. Minh họa cơ chế chèn Task và lựa chọn phương án",
                ha="center", va="center", fontsize=19, fontweight="bold", color=INK)
        ax.text(8, 10.72, "của Greedy Fleet V2", ha="center", va="center",
                fontsize=19, fontweight="bold", color=INK)

        section(ax, "1", "Tuyến hiện tại", 10.06)
        panel(ax, 0.40, 8.83, 10.25, 0.94, white=True)
        route(ax, ["Depot", "Shop A", "Shop B", "Depot"], 1.18, 9.85, 9.40)
        ax.text(5.53, 8.99, "Chuyến hiện tại (ví dụ minh họa)", ha="center", fontsize=10, color=MUTED)
        panel(ax, 11.05, 8.83, 4.5, 0.94, selected=True)
        ax.text(11.28, 9.49, r"Task mới: $T_{\mathrm{new}}$", fontsize=12,
                fontweight="bold", color=GREEN)
        ax.text(11.28, 9.08, "Shop: C   |   Quantity: 3 kiện", fontsize=11, color=INK)

        section(ax, "2", "Các phương án chèn Task mới", 8.36)
        options = [
            ("Phương án 1", ["Depot", "Shop C", "Shop A", "Shop B", "Depot"], 0.40, 6.69, False),
            ("Phương án 2", ["Depot", "Shop A", "Shop C", "Shop B", "Depot"], 8.15, 6.69, True),
            ("Phương án 3", ["Depot", "Shop A", "Shop B", "Shop C", "Depot"], 0.40, 5.14, False),
            ("Phương án 4 — Mở chuyến mới", ["Depot", "Shop C", "Depot"], 8.15, 5.14, False),
        ]
        for label, labels, x, y, selected in options:
            panel(ax, x, y, 7.40, 1.30, selected=selected)
            ax.text(x + 0.20, y + 0.99, label, fontsize=11.5, fontweight="bold",
                    color=GREEN if selected else INK)
            if selected:
                ax.text(x + 7.18, y + 0.99, "ĐƯỢC CHỌN", ha="right",
                        fontsize=10, fontweight="bold", color=GREEN)
            if len(labels) == 3:
                route(ax, labels, x + 1.10, x + 6.30, y + 0.49)
            else:
                route(ax, labels, x + 0.76, x + 6.64, y + 0.49, selected)

        section(ax, "3", "So sánh chi phí và chọn phương án tốt nhất", 4.63)
        ax.text(0.43, 4.19, "So sánh các phương án khả thi", fontsize=10.5, color=MUTED)
        rows = [["PA1", "0", "90"], ["PA2  •  Chọn", "0", "35"],
                ["PA3", "120", "20"], ["PA4", "0", "70"]]
        table = ax.table(cellText=rows,
                         colLabels=["Phương án", r"$\Delta\hat{L}$ (giây)", r"$\Delta\hat{T}$ (giây)"],
                         cellLoc="center", colLoc="center",
                         bbox=[0.026, 1.56 / 11.5, 0.457, 2.38 / 11.5])
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor(LINE)
            cell.set_linewidth(0.7)
            cell.set_facecolor(PALE_GREEN if row == 2 else "#f4f5f6" if row == 0 else "white")
            cell.set_text_props(color=GREEN if row == 2 else INK,
                                fontweight="bold" if row in (0, 2) else "normal")
            if row == 2:
                cell.set_edgecolor(GREEN)
                cell.set_linewidth(1.25)

        panel(ax, 8.15, 1.56, 7.40, 2.65, selected=True)
        ax.text(8.40, 3.88, "Greedy Fleet V2 chọn theo thứ tự từ điển cục bộ:",
                fontsize=11.5, fontweight="bold", color=INK)
        ax.text(8.40, 3.40,
                r"Ưu tiên $\Delta\hat{L}$ nhỏ nhất, sau đó $\Delta\hat{T}$ nhỏ nhất.",
                fontsize=12, color=INK)
        ax.text(8.40, 2.85, "Kết quả chọn: PA2", fontsize=15, fontweight="bold", color=GREEN)
        ax.text(8.40, 2.36,
                r"Lý do: cùng $\Delta\hat{L}=0$ nhưng $\Delta\hat{T}$ nhỏ nhất (35 giây).",
                fontsize=11.5, color=INK)
        ax.text(8.40, 1.91, "PA3 có thời gian tăng ít hơn, nhưng làm tăng độ trễ.",
                fontsize=10.5, color=MUTED)

        ax.text(0.43, 1.15,
                r"$\Delta\hat{L}$: mức tăng tổng độ trễ dự báo.   "
                r"$\Delta\hat{T}$: mức tăng tổng thời gian di chuyển dự báo.",
                fontsize=11, color=INK)
        ax.text(8, 0.72,
                r"Chọn phương án tốt nhất theo $\arg\min\,(\Delta\hat{L},\,\Delta\hat{T})$"
                " theo thứ tự từ điển (lexicographic).",
                fontsize=12, ha="center", color=INK)
        ax.text(8, 0.25,
                r"Các giá trị $\Delta\hat{L}$ và $\Delta\hat{T}$ trong hình là ví dụ minh họa, không phải số liệu thực nghiệm.",
                ha="center", fontsize=10.5, color=MUTED)
        output = ROOT / "greedy_fleet_v2_insertion.png"
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"Saved: {output} (4800 × 3450 px, 300 DPI)")


if __name__ == "__main__":
    main()
