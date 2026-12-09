"""Render Chapter 5 figures from existing, read-only experiment artifacts."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ft2font
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "speed": "ml/artifacts/edge_speed_metrics.json",
    "metadata": "ml/artifacts/edge_speed_metadata.json",
    "summary": "data/simulation/final_validation/summary.json",
    "analysis": "data/simulation/final_validation/analysis.json",
    "pairs": "data/simulation/final_validation/pairs.csv",
    "risk": "data/late_risk/final_validation/metrics.json",
}
COLORS = ("#426B8A", "#A66A46", "#7C8775")
COMPONENTS = ("unserved_tasks", "total_lateness_seconds",
              "total_simulated_actual_travel_seconds")
LENGTHS = ("length_le50m", "length_gt50_le150m",
           "length_gt150_le300m", "length_gt300m")


class ArtifactError(ValueError):
    """Missing artifact or incompatible experimental data."""


def require(condition, message):
    if not condition:
        raise ArtifactError(message)


def field(data, path, source):
    value = data
    for key in path.split("."):
        require(isinstance(value, dict) and key in value,
                f"{source}: thiếu field {path}")
        value = value[key]
    return value


def number(value, location, *, integer=False, positive=False):
    require(value is not None and not isinstance(value, bool),
            f"{location}: null hoặc giá trị không hợp lệ")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ArtifactError(f"{location}: không phải số ({value!r})") from exc
    require(math.isfinite(result) and result >= 0, f"{location}: số âm/NaN/Inf")
    require(not positive or result > 0, f"{location}: phải lớn hơn 0")
    require(not integer or result.is_integer(), f"{location}: phải là số nguyên")
    return int(result) if integer else result


def numeric(data, path, source, **kwargs):
    return number(field(data, path, source), f"{source}:{path}", **kwargs)


def read_artifacts():
    result = {}
    for key, relative in SOURCES.items():
        path = ROOT / relative
        require(path.is_file(), f"Thiếu artifact: {path}")
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                result[key] = list(csv.DictReader(stream)) if key == "pairs" else json.load(stream)
        except (ValueError, OSError) as exc:
            raise ArtifactError(f"Không đọc được {path}: {exc}") from exc
    return result


def calculate_metrics(data):
    speed, metadata = data["speed"], data["metadata"]
    require(field(metadata, "target.unit", SOURCES["metadata"]) == "mph",
            "edge_speed_metadata.json: target.unit phải là mph")
    speed_values, speed_counts = [], []
    for protocol in ("temporal", "edge_holdout"):
        base = f"protocols.{protocol}.splits.test"
        models = ("lightgbm", "baseline_global_train_median")
        counts = [numeric(speed, f"{base}.{model}.count", SOURCES["speed"],
                          integer=True, positive=True) for model in models]
        require(counts[0] == counts[1], f"{protocol}: số mẫu TEST khác nhau")
        speed_counts.append(counts[0])
        speed_values.append([numeric(speed, f"{base}.{model}.speed_mph.mae",
                                     SOURCES["speed"]) for model in models])
    length_values, length_counts = [], []
    for group in LENGTHS:
        base = f"protocols.temporal.test_groups.{group}.lightgbm"
        length_values.append(numeric(speed, base + ".derived_time_seconds.mae", SOURCES["speed"]))
        length_counts.append(numeric(speed, base + ".count", SOURCES["speed"], integer=True, positive=True))
    require(sum(length_counts) == speed_counts[0], "Nhóm chiều dài không phủ đủ TEST Temporal")

    rows, summary, analysis = data["pairs"], data["summary"], data["analysis"]
    require(len(rows) == 300, f"pairs.csv: cần 300 cặp, nhận {len(rows)}")
    for key in ("summary", "analysis"):
        require(field(data[key], "status", SOURCES[key]) == "PASS", f"{key}: status khác PASS")
        require(numeric(data[key], "completed_pairs", SOURCES[key], integer=True) == len(rows),
                f"{key}: completed_pairs không khớp CSV")
    require(numeric(summary, "expected_pairs", SOURCES["summary"], integer=True) == 300,
            "summary.json: expected_pairs khác 300")
    seen, counts = set(), {w: Counter() for w in (60, 100, 140, 180)}
    totals = {method: [0.0, 0.0, 0.0] for method in ("greedy", "alns")}
    for i, row in enumerate(rows, start=2):
        source = f"{SOURCES['pairs']}:dòng {i}"
        case = field(row, "case_id", source)
        require(case and case not in seen, f"{source}: case_id rỗng/trùng {case}")
        seen.add(case)
        workload = numeric(row, "tasks", source, integer=True)
        require(workload in counts, f"{source}: mức tải không hợp lệ {workload}")
        objectives = {}
        for method in totals:
            values = [numeric(row, f"{method}_{component}", source, integer=(j == 0))
                      for j, component in enumerate(COMPONENTS)]
            objectives[method] = tuple(values)
            totals[method] = [a + b for a, b in zip(totals[method], values)]
        a, g = objectives["alns"], objectives["greedy"]
        outcome = "win" if a < g else "loss" if a > g else "tie"
        require(field(row, "alns_lexicographic_outcome", source) == outcome,
                f"{source}: kết quả lexicographic U → L → T không khớp")
        counts[workload][outcome] += 1
    overall = sum(counts.values(), Counter())
    require(overall == Counter(field(summary, "outcomes", SOURCES["summary"])),
            "summary.json: outcomes không khớp CSV")
    for workload, counter in counts.items():
        base = f"by_workload.{workload}"
        require(sum(counter.values()) == 75, f"Mức tải {workload}: không đủ 75 cặp")
        require(numeric(analysis, base + ".cases", SOURCES["analysis"], integer=True) == 75,
                f"analysis.json: {base}.cases không khớp")
        require(field(analysis, base + ".win_tie_loss", SOURCES["analysis"]) ==
                [counter[k] for k in ("win", "tie", "loss")], f"analysis.json: {base} không khớp CSV")
    operational = ("unpicked_released_tasks", "pickup_lateness_seconds", "executed_travel_seconds")
    for method, values in totals.items():
        for component, value in zip(operational, values):
            recorded = numeric(analysis, f"operational_totals.{method}.{component}", SOURCES["analysis"])
            require(math.isclose(value, recorded, rel_tol=1e-10, abs_tol=1e-5),
                    f"analysis.json: tổng {method}.{component} không khớp CSV")
    require(totals["greedy"][0] == 249 and totals["alns"][0] == 29,
            "Tổng U không đúng giá trị kiểm tra Greedy=249, ALNS=29")
    require(all(v > 0 for v in totals["greedy"]), "Tổng Greedy bằng 0: không thể tính mức giảm")
    reductions = [(g - a) / g * 100 for g, a in zip(totals["greedy"], totals["alns"])]

    calibration = {}
    base = "overall.all_early_warning_offline.early_warning.pooled"
    for model in ("slack_calibrated", "group_residual", "catboost"):
        source = SOURCES["risk"] + ":" + base + "." + model
        entry = field(data["risk"], base + "." + model, SOURCES["risk"])
        n = numeric(entry, "n", source, integer=True, positive=True)
        bins = field(entry, "calibration.fixed_bins", source)
        require(isinstance(bins, list) and bins, f"{source}: fixed_bins rỗng/sai schema")
        points, total_n, skipped = [], 0, 0
        for i, bin_ in enumerate(bins):
            location = f"{source}.calibration.fixed_bins[{i}]"
            count = numeric(bin_, "n", location, integer=True)
            total_n += count
            x = field(bin_, "mean_probability", location)
            y = field(bin_, "late_rate", location)
            if count == 0 or x is None or y is None:
                skipped += count
                continue
            x, y = number(x, location), number(y, location)
            require(x <= 1 and y <= 1, f"{location}: xác suất ngoài [0,1]")
            points.append((x, y, count))
        require(total_n == n and points, f"{source}: tổng n của bin không khớp hoặc không có bin hợp lệ")
        calibration[model] = {"n": n, "points": points, "skipped": skipped}
    require(len({v['n'] for v in calibration.values()}) == 1, "Calibration: số mẫu các phương pháp khác nhau")
    return dict(speed=speed_values, speed_counts=speed_counts, lengths=length_values,
                length_counts=length_counts, counts=counts, totals=totals,
                reductions=reductions, calibration=calibration)


def configure_style():
    font = font_manager.findfont("DejaVu Sans", fallback_to_default=False)
    supported = ft2font.FT2Font(font).get_charmap()
    require(all(ord(c) in supported for c in "Tiếng Việt ắằẳẵặấầẩẫậếềểễệốồổỗộớờởỡợứừửữựđĐ"),
            "Font DejaVu Sans thiếu ký tự tiếng Việt; hãy cài Matplotlib với font đi kèm đầy đủ")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def canvas(title, ylabel):
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.78, bottom=0.22)
    fig.suptitle(title, y=0.98, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    return fig, ax


def legend_above(ax, columns):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=columns, frameon=False)


def note(fig, text):
    fig.text(0.14, 0.025, text, fontsize=7, va="bottom")


def save_figure(fig, name, output):
    try:
        plt.figure(fig.number)
        for extension in ("pdf", "png"):
            path = output / f"{name}.{extension}"
            plt.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08)
            print(path)
    finally:
        plt.close(fig)


def plot_speed(metrics):
    fig, ax = canvas("LightGBM và baseline trên tập TEST", "MAE tốc độ (mph)")
    for j, label in enumerate(("LightGBM", "Trung vị TRAIN")):
        bars = ax.bar([i + (j - 0.5) * 0.32 for i in range(2)],
                      [v[j] for v in metrics["speed"]], width=0.32,
                      color=COLORS[j], edgecolor="#333333", linewidth=0.5,
                      hatch=("", "///")[j], label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks([0, 1], [f"Temporal\nn = {metrics['speed_counts'][0]:,}",
                              f"Edge holdout\nn = {metrics['speed_counts'][1]:,}"])
    ax.set_ylim(0, max(max(v) for v in metrics["speed"]) * 1.22)
    legend_above(ax, 2)
    note(fig, "Mỗi baseline được xác định từ TRAIN của giao thức tương ứng.")
    return fig


def plot_length(metrics):
    fig, ax = canvas("Sai số LightGBM theo chiều dài cạnh", "MAE thời gian cạnh suy ra (giây)")
    bars = ax.bar(range(4), metrics["lengths"], width=0.56, color=COLORS[0],
                  edgecolor="#333333", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    labels = ("≤ 50 m", "> 50–150 m", "> 150–300 m", "> 300 m")
    ax.set_xticks(range(4), [f"{label}\nn = {n:,}" for label, n in zip(labels, metrics["length_counts"])])
    ax.set_ylim(0, max(metrics["lengths"]) * 1.2)
    note(fig, "TEST Temporal; sai số thời gian trên từng cạnh, không phải ETA toàn tuyến.")
    return fig


def plot_workload(metrics):
    fig, ax = canvas("So sánh Greedy–ALNS theo mức tải", "Số cặp thực nghiệm")
    bottom = [0] * 4
    workloads = list(metrics["counts"])
    for key, label, color, hatch in zip(("win", "tie", "loss"),
            ("ALNS thắng", "Hòa", "Greedy thắng"), COLORS, ("", "///", "xx")):
        values = [metrics["counts"][w][key] for w in workloads]
        bars = ax.bar(range(4), values, bottom=bottom, width=0.55, label=label,
                      color=color, hatch=hatch, edgecolor="#333333", linewidth=0.5)
        ax.bar_label(bars, labels=[str(v) if v >= 4 else "" for v in values],
                     label_type="center", fontsize=8, color="white" if key == "win" else "black")
        for i, value in enumerate(values):
            if 0 < value < 4:
                ax.annotate(str(value), (i, bottom[i] + value), xytext=(0, 5),
                            textcoords="offset points", ha="center", fontsize=8)
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_xticks(range(4), [str(w) for w in workloads])
    ax.set_xlabel("Mức tải (Task)")
    ax.set_ylim(0, 80)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    legend_above(ax, 3)
    note(fig, "300 cặp; 75 cặp/mức tải. So sánh từ điển U → L → T (ưu tiên giá trị nhỏ hơn).")
    return fig


def plot_reductions(metrics):
    fig, ax = canvas("Mức giảm của ALNS so với Greedy", "Mức giảm tương đối (%)")
    bars = ax.bar(range(3), metrics["reductions"], width=0.55, color=COLORS,
                  edgecolor="#333333", linewidth=0.5)
    for bar, hatch in zip(bars, ("", "///", "xx")):
        bar.set_hatch(hatch)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    ax.set_xticks(range(3), ["U\nTask chưa pickup", "L\nThời gian trễ (giây)",
                            "T\nDi chuyển mô phỏng (giây)"])
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.margins(y=0.2)
    note(fig, "Tính trên tổng của 300 cặp: (Greedy − ALNS) / Greedy × 100.\n"
              "Ba thành phần riêng biệt; không phải hàm mục tiêu tổng có trọng số.")
    return fig


def plot_calibration(metrics):
    fig, ax = canvas("Hiệu chuẩn xác suất trễ", "Tỷ lệ trễ quan sát theo bin")
    ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1, label="Lý tưởng y = x")
    for model, label, color, marker, style in zip(
            ("slack_calibrated", "group_residual", "catboost"),
            ("Slack calibrated", "Group residual", "CatBoost"),
            COLORS, ("o", "s", "^"), ("-", "--", "-.",)):
        entry = metrics["calibration"][model]
        points = entry["points"]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=color,
                linestyle=style, linewidth=1, marker=marker, markersize=4,
                markerfacecolor="white", label=f"{label} (N={entry['n']:,})")
        for sparse in (False, True):
            subset = [p for p in points if (p[2] < 20) == sparse]
            ax.scatter([p[0] for p in subset], [p[1] for p in subset],
                       marker=marker, s=28, facecolors="white" if sparse else color,
                       edgecolors=color, linewidths=1, zorder=3)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.03, 1.05), xlabel="Xác suất dự báo trung bình theo bin")
    legend_above(ax, 2)
    note(fig, "Pooled · all_early_warning_offline · early_warning. Ký hiệu rỗng: n < 20.\n"
              "Điểm tổng hợp fixed_bins; đường nối chỉ để dẫn mắt; bỏ bin rỗng/null.")
    return fig


def main():
    # Windows pipes can default to cp1252, which cannot display Vietnamese errors.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/figures/chapter5")
    args = parser.parse_args()
    try:
        metrics = calculate_metrics(read_artifacts())
        configure_style()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, plot in (("fig01_lightgbm_baseline", plot_speed),
                           ("fig02_edge_length_error", plot_length),
                           ("fig03_workload_outcomes", plot_workload),
                           ("fig04_alns_reductions", plot_reductions),
                           ("fig05_calibration", plot_calibration)):
            save_figure(plot(metrics), name, args.output_dir)
        print("Validated totals U,L,T:", metrics["totals"])
        print("Reductions (%):", metrics["reductions"])
        for model, entry in metrics["calibration"].items():
            print(f"{model}: N={entry['n']}; plotted bins={len(entry['points'])}; "
                  f"observations skipped for null values={entry['skipped']}")
    except (ArtifactError, OSError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
