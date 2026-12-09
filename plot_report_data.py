"""Reproduce section 3.2.2 tables using only existing repository data.

Run: python plot_report_data.py [--output-dir PATH]
Requires pandas, numpy, pyarrow, matplotlib. Inputs are read-only.
NPZ mapping follows ml/check_movement.py and ml/prepare_edge_speed.py:
row i = CSV positional row i; column = (March day - 1) * 24 + hour.
Source hours have no timezone metadata; the project interprets them as NYC
local civil time. No rounding, imputation, or label conversion is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/uber_movement"
IDS = ["osm_way_id", "osm_start_node_id", "osm_end_node_id"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cell_text(value):
    """Shortest round-trip float representation, without display rounding."""
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if pd.isna(value):
        return "NaN"
    return str(value)


def render_table(frame, headers, title, subtitle, notes, output):
    """Notebook-like header, zebra rows, and light horizontal separators."""
    rows = [[str(index)] + [cell_text(v) for v in row]
            for index, row in zip(frame.index, frame.itertuples(index=False, name=None))]
    labels = ["row"] + headers
    lengths = [max(len(line) for line in label.splitlines()) for label in labels]
    for row in rows:
        lengths = [max(length, len(value)) for length, value in zip(lengths, row)]
    widths = [max(0.55, length * 0.082 + 0.30) for length in lengths]
    width = max(10.5, sum(widths) + 0.65)
    height = 2.40 + 0.43 * (len(frame) + 1) + 0.19 * len(notes)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0.025, 0.02, 0.95, 0.96])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, 0.96, title, fontsize=15, fontweight="bold", color="#222222", va="top")
    ax.text(0, 0.865, subtitle, fontsize=10, color="#555555", va="top")
    table_bottom = 0.25 + 0.023 * max(0, len(notes) - 3)
    table = ax.table(cellText=rows, colLabels=labels, cellLoc="right", colLoc="right",
                     colWidths=[w / sum(widths) for w in widths],
                     bbox=[0, table_bottom, 1, 0.75 - table_bottom])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.09
        cell.set_edgecolor("#ffffff")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#ffffff")
            cell.set_text_props(fontweight="bold", color="#222222")
        else:
            cell.set_facecolor("#f3f3f3" if row % 2 else "#ffffff")
            cell.set_text_props(color="#222222", fontweight="bold" if col == 0 else "normal")
    # Horizontal separators match the DataFrame HTML style without a dense grid.
    for y in (table_bottom, 0.75 - (0.75 - table_bottom) / (len(frame) + 1)):
        ax.plot([0, 1], [y, y], transform=ax.transAxes, color="#d5d5d5", lw=0.7)
    ax.text(0, table_bottom - 0.055, "\n".join(notes), fontsize=9, color="#555555",
            va="top", linespacing=1.7)
    fig.savefig(output, dpi=300, facecolor="white",
                metadata={"Title": title, "Description": "\n".join([subtitle] + notes)})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    paths = {
        "road.csv": DATA / "feasibility/road.csv",
        "hourly_speed_mat_2019_3.npz": DATA / "feasibility/hourly_speed_mat_2019_3.npz",
        "observations.parquet": DATA / "phase3d/observations.parquet",
        "edge_features.parquet": DATA / "phase3d/edge_features.parquet",
    }
    before = {name: sha256(path) for name, path in paths.items()}
    road = pd.read_csv(paths["road.csv"])
    with np.load(paths["hourly_speed_mat_2019_3.npz"], allow_pickle=False) as archive:
        if archive.files != ["arr_0"]:
            raise ValueError("Unexpected NPZ schema")
        matrix = archive["arr_0"]
    if matrix.shape != (len(road), 264):
        raise ValueError("NPZ dimensions do not match the repository's row/calendar mapping")
    times = pd.date_range("2019-03-01", periods=matrix.shape[1], freq="h")
    speeds = pd.DataFrame(matrix, index=road.index, columns=times)
    observations = pd.read_parquet(paths["observations.parquet"])
    features = pd.read_parquet(paths["edge_features.parquet"])
    merged = observations.merge(features, on="edge_id", how="left", sort=False,
                                validate="many_to_one", indicator=True,
                                suffixes=("_observation", "_feature"))
    if len(merged) != len(observations) or not merged["_merge"].eq("both").all():
        raise ValueError("Some observations do not have exactly one matching feature row")
    for shared in ("physical_group", "edge_holdout_split"):
        if not merged[shared + "_observation"].equals(merged[shared + "_feature"]):
            raise ValueError(f"Observation/feature metadata disagree: {shared}")
    merged = merged.drop(columns="_merge")
    raw_sample = road.loc[:, IDS].head(5).copy()
    hourly_sample = pd.concat([road.loc[:, IDS].head(5), speeds.iloc[:5, :8]], axis=1)
    processed_columns = ["edge_id", "start_latitude", "start_longitude", "length_m",
                         "oneway", "departure_local", "observed_speed_mps"]
    # First two existing observations for each edge; first three edges in file order.
    selected = merged.groupby("edge_id", sort=False).head(2).head(6)
    processed_sample = selected.loc[:, processed_columns].copy()
    # Verify labels against the exact raw observations; no generated values allowed.
    source_values = matrix[observations["uber_row"].to_numpy(), observations["column"].to_numpy()]
    if not np.allclose(observations["observed_speed_mps"].to_numpy(), source_values * 0.44704,
                       rtol=1e-14, atol=0):
        raise ValueError("Processed labels do not match the recorded mph-to-m/s conversion")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / name for name in
               ("uber_road_raw.png", "uber_hourly_speeds.png", "edge_speed_processed.png")]
    render_table(raw_sample, IDS, "Uber Movement | Raw road identifiers",
                 f"road.csv: {len(road):,} rows × {road.shape[1]} columns | First 5 rows, 3 identifier columns",
                 ["Source: data/uber_movement/feasibility/road.csv",
                  "row = zero-based CSV row position. Unnamed: 0 is an exported index, omitted here.",
                  "Identifier integers are shown exactly; source row order is preserved."], outputs[0])
    render_table(hourly_sample, IDS + [f"{t:%H:%M}\n(mph)" for t in times[:8]],
                 "Uber Movement | Raw hourly speeds (mph)",
                 f"2019-03-01, 00:00–07:00 | NPZ: {speeds.shape[0]:,} rows × {speeds.shape[1]} hourly columns",
                 ["Sources: feasibility/road.csv + feasibility/hourly_speed_mat_2019_3.npz [arr_0]",
                  "NPZ row i = CSV positional row i; column j = (March day - 1) × 24 + hour.",
                  "0.0 denotes a missing observation, not measured zero speed. All raw values are retained.",
                  "Hours follow the project's NYC local-time interpretation; NPZ stores no timezone or UTC epochs."], outputs[1])
    render_table(processed_sample,
                 ["edge_id", "start_latitude\n(degrees N)", "start_longitude\n(degrees E)",
                  "length_m\n(m)", "oneway\n(0/1)", "departure_local\n(NYC wall time)",
                  "observed_speed_mps\n(m/s)"],
                 "Edge speed | Processed observations and road features",
                 f"Join on edge_id: {len(merged):,} rows × {merged.shape[1]} columns | 6 rows, 7 representative columns",
                 ["Sources: phase3d/observations.parquet + phase3d/edge_features.parquet; validated many-to-one left join.",
                  "Selection: first two observations per edge, then first six rows in source order. row = merged row position.",
                  "Coordinates: WGS84. oneway: 1 = one-way, 0 = two-way. Speed is the stored observed label, not a prediction.",
                  "Float values use their shortest round-trip representation; no display rounding or imputation."], outputs[2])
    after = {name: sha256(path) for name, path in paths.items()}
    if before != after:
        raise RuntimeError("Source checksums changed during figure generation")
    frames = {"road": road, "hourly_speeds": speeds, "observations": observations,
              "edge_features": features, "merged": merged, "raw_display": raw_sample,
              "hourly_display": hourly_sample, "processed_display": processed_sample}
    report = {"dataframe_shapes": {name: {"rows": len(frame), "columns": frame.shape[1]}
                                    for name, frame in frames.items()},
              "source_sha256": before, "source_files_unchanged": before == after,
              "dpi": 300, "outputs": [str(p.resolve()) for p in outputs],
              "processed_source_row_positions": selected.index.tolist(),
              "hourly_source_row_positions": list(range(5)),
              "hourly_source_columns": list(range(8)),
              "float_display": "Shortest round-trip representation; no rounding",
              "join": "left, many_to_one, edge_id; all observations matched"}
    (args.output_dir / "report_data_figures_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
