"""Render the first 10 released Tasks from the saved 100/30/11001/7301 case.

Run: python plot_task_dataset.py
Requires pandas and matplotlib. Reads the saved experiment artifact directly;
does not run the scenario generator, optimizer, or modify business data/code.
Scenario fields follow simulation/scenarios.py:serialize_scenario and
simulation/run_alns.py. The stored summary records the requested demand seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "data/simulation/phase7_validation/n100_d30.json"
COLUMNS = ["task_id", "shop_id", "quantity", "release_time", "ready_time", "deadline"]
TIME_COLUMNS = COLUMNS[3:]
TIMEZONE = "America/New_York"


def load_tasks(path):
    raw = path.read_bytes()
    document = json.loads(raw)
    scenario, summary = document["scenario"], document["summary"]
    expected = {"tasks": 100, "deadline_minutes": 30, "demand_seed": 11001, "traffic_seed": 7301}
    for name, value in expected.items():
        if summary[name] != value:
            raise ValueError(f"Wrong scenario: {name}={summary[name]}, expected {value}")
    if scenario["traffic_seed"] != 7301 or scenario["scenario_id"] != "pilot_n100_d30_g11001_t7301":
        raise ValueError("Artifact scenario identity does not match the requested case")
    # Same canonical JSON digest as simulation.checks.replay_digest, without
    # importing simulation dependencies or triggering any execution workflow.
    scenario_digest = hashlib.sha256(json.dumps(
        scenario, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if scenario_digest != summary["scenario_sha256"]:
        raise ValueError("Stored scenario checksum mismatch")
    frame = pd.DataFrame(scenario["tasks"])[COLUMNS].copy()
    if len(frame) != 100 or not frame.task_id.is_unique or frame.isna().any().any():
        raise ValueError("Expected exactly 100 complete, uniquely identified Tasks")
    for column in TIME_COLUMNS:
        # Source ISO strings have explicit UTC offsets. Convert instants before
        # formatting; do not interpret these values in the machine timezone.
        if any(pd.Timestamp(t).tzinfo is None for t in frame[column]):
            raise ValueError(f"Timezone missing in {column}")
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_convert(TIMEZONE)
    valid = frame.release_time.le(frame.ready_time) & frame.ready_time.le(frame.deadline)
    if not valid.all():
        raise ValueError(f"Invalid Task time ordering: {frame.loc[~valid, 'task_id'].tolist()}")
    if not (frame.deadline - frame.ready_time).eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Some Tasks do not have the requested 30-minute deadline after ready_time")
    # Cross-check the immutable Task fields in both stored execution results.
    by_id = {t["task_id"]: {c: t[c] for c in COLUMNS} for t in scenario["tasks"]}
    for algorithm in ("greedy", "alns"):
        saved = document[algorithm]["simulation"]["state"]["tasks"]
        if len(saved) != 100:
            raise ValueError(f"{algorithm}: wrong Task count")
        for task in saved:
            original = by_id[task["task_id"]]
            for field in COLUMNS:
                left, right = task[field], original[field]
                if field in TIME_COLUMNS:
                    left, right = pd.Timestamp(left), pd.Timestamp(right)
                if left != right:
                    raise ValueError(f"{algorithm}: Task field mismatch: {task['task_id']} / {field}")
    return frame, hashlib.sha256(raw).hexdigest()


def render(frame, output):
    # Stable sorting retains artifact order when release times tie.
    preview = frame.sort_values("release_time", kind="stable").head(10).copy()
    if any(not preview[c].dt.normalize().eq(preview[c].dt.normalize().iloc[0]).all()
           for c in TIME_COLUMNS):
        raise ValueError("HH:MM:SS alone would hide different dates in this preview")
    day = preview.release_time.iloc[0].strftime("%d/%m/%Y")
    for column in TIME_COLUMNS:
        if (preview[column].dt.microsecond != 0).any():
            raise ValueError("HH:MM:SS would hide fractional seconds")
        preview[column] = preview[column].dt.strftime("%H:%M:%S")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig = plt.figure(figsize=(11, 6.6), facecolor="white")
        ax = fig.add_axes([0.035, 0.035, 0.93, 0.93])
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(0, 0.97, "Dữ liệu yêu cầu thu gom (Task)", fontsize=19,
                fontweight="bold", va="top", color="#222222")
        ax.text(0, 0.875, "Kịch bản 100 Task | Deadline 30 phút | Demand seed 11001",
                fontsize=11.5, va="top", color="#555555")
        table = ax.table(cellText=list(preview.itertuples(index=False, name=None)),
                         rowLabels=[str(i) for i in preview.index], colLabels=COLUMNS,
                         colWidths=[0.17, 0.15, 0.13, 0.19, 0.18, 0.18],
                         cellLoc="right", colLoc="right", bbox=[0.035, 0.09, 0.965, 0.68])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (row, col), cell in table.get_celld().items():
            cell.PAD = 0.10
            cell.set_edgecolor("#ffffff")
            cell.set_linewidth(0.6)
            cell.set_facecolor("#f3f3f3" if row > 0 and row % 2 else "#ffffff")
            cell.set_text_props(color="#222222", fontweight="bold" if row == 0 or col == -1 else "normal")
        for y in (0.09, 0.77 - 0.68 / 11):
            ax.plot([0, 1], [y, y], transform=ax.transAxes, color="#d4d4d4", lw=0.7)
        ax.text(0, 0.035, f"{day} | {TIMEZONE} | 10 Task đầu theo release_time",
                fontsize=9, color="#666666", va="top")
        fig.savefig(output, dpi=300, facecolor="white",
                    metadata={"Title": "Dữ liệu yêu cầu thu gom (Task)",
                              "Source": str(ARTIFACT.relative_to(ROOT)),
                              "Description": "100 Tasks; deadline 30 minutes; demand seed 11001; traffic seed 7301. "
                                             "10 earliest released Tasks; times in America/New_York."})
        plt.close(fig)
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "task_dataset_preview.png")
    args = parser.parse_args()
    if args.output.resolve() == ARTIFACT.resolve():
        parser.error("Output must not overwrite the source artifact")
    frame, original_digest = load_tasks(ARTIFACT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview = render(frame, args.output)
    if hashlib.sha256(ARTIFACT.read_bytes()).hexdigest() != original_digest:
        raise RuntimeError("Artifact changed during rendering")
    print(f"Artifact: {ARTIFACT}")
    print(f"Artifact SHA256: {original_digest}")
    print(f"Validated: {len(frame)}/100 Tasks satisfy release_time <= ready_time <= deadline")
    print("Deadline verified: ready_time + 30 minutes; saved Greedy/ALNS Task fields match")
    print(f"DataFrame: {frame.shape}; preview: {preview.shape}")
    print(preview.to_string())
    print(f"Image: {args.output.resolve()} (300 DPI)")


if __name__ == "__main__":
    main()
