"""Plot the TWO fixed old-v2 CNY failures after the fixed-route ablation finishes.

No fitting or case selection.  Raw station-day observations and predictions are
preserved; daily medians are only display summaries.  --check-inputs is read-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform

for _key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_key, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/changsha_optimization_20261112"
OUT = BASE / "论文图_v3"
ABL = BASE / "春节消融"
MAIN = BASE / "模型训练"
V2 = ROOT / "outputs/changsha_stage2_stage3_20261111/双目标验证"
SOURCE = ROOT / "outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv"
STEM = "Fig07_原最差春节过程_新旧模型与固定春节消融"
KEYS = ["source_excel_row", "Site", "Date"]
TARGETS = {"CPM": "PM₂.₅", "CO3": "O₃"}
CASES = [("DUAL-20240208", "2024-02-08", "2024-02-11"), ("DUAL-20250128", "2025-01-28", "2025-01-29")]
MODELS = {
    "v2_history_XGB": ("旧v2气象/前期气象35", "#746580", ":", "^"),
    "main_global": ("主49 · 全年选路", "#0072B2", "-", "o"),
    "main_season_gate": ("主49 · 季节选路", "#D55E00", "-", "s"),
    "no_CNY_global": ("删春节45 · 固定全年路线", "#0072B2", "--", "o"),
    "no_CNY_season_gate": ("删春节45 · 固定季节路线", "#D55E00", "--", "s"),
}
INPUTS = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def track(path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    if expected is not None and expected != actual:
        raise ValueError(f"Hash mismatch: {path}")
    if str(path) in INPUTS and INPUTS[str(path)] != actual:
        raise ValueError(f"Input changed: {path}")
    INPUTS[str(path)] = actual
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding="utf-8"))


def read_csv(path, dates=()):
    return pd.read_csv(track(path), parse_dates=list(dates) or None, float_precision="round_trip")


def close(actual, expected, tolerance=1e-6):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Incomplete numerical comparison.")
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.
    if error > tolerance:
        raise ValueError(f"Numerical difference {error} exceeds {tolerance}.")
    return error


def align(table, reference):
    if len(table) != len(reference) or table.duplicated(KEYS).any():
        raise ValueError("Expected complete unique common OOF keys.")
    table = table.sort_values(["Date", "Site"], kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(table[KEYS], reference[KEYS], check_dtype=False, check_exact=True)
    return table


def static_inputs():
    source = read_csv(SOURCE, ["Date"]).sort_values(["Date", "Site"], kind="stable").reset_index(drop=True)
    if len(source) != 35646 or source.Site.nunique() != 10 or source.duplicated(KEYS).any():
        raise ValueError("Original all-station source changed.")
    reference = source[source.custom_year.between(2018, 2024)].reset_index(drop=True)
    if len(reference) != 24974:
        raise ValueError("Original complete OOF key count changed.")
    protocol = read_json(ABL / "运行协议.json")
    removed = ["cny_relative_day", "cny_eve", "cny_day0", "cny_week0_6"]
    if protocol["removed_columns"] != removed:
        raise ValueError("The fixed four-control ablation changed.")
    for setting in protocol["configurations"].values():
        if len(setting["features"]) != 45 or any(c in setting["features"] for c in removed):
            raise ValueError("Ablation feature contract must retain45 columns without CNY controls.")
    track(SOURCE, protocol["source_sha256"])
    track(MAIN / "运行协议.json", protocol["main_protocol_sha256"])
    cny_path = BASE / "春节日期_2015至2025_官方核对.csv"
    track(cny_path, protocol["CNY_table_sha256"])
    cny = read_csv(cny_path, ["CNY_date"])
    dates = cny.set_index("calendar_year").CNY_date
    if dates.loc[2024] != pd.Timestamp("2024-02-10") or dates.loc[2025] != pd.Timestamp("2025-01-29"):
        raise ValueError("Official CNY date binding changed.")
    diagnosis_meta = read_json(BASE / "诊断/诊断计算元数据.json")
    diagnosis_path = BASE / "诊断/原150过程_PM固定OOF误差.csv"
    track(diagnosis_path, diagnosis_meta["output_sha256"][diagnosis_path.name])
    diagnosis = read_csv(diagnosis_path, ["start", "end"])
    for event_id, start, end in CASES:
        selected = diagnosis[diagnosis.event_id.eq(event_id) & diagnosis.model.eq("weather_history__XGB")]
        if len(selected) != 1 or selected.start.iloc[0] != pd.Timestamp(start) or selected.end.iloc[0] != pd.Timestamp(end):
            raise ValueError("A fixed old-diagnosis case or its core dates changed.")
    return source, reference, protocol, dates, diagnosis


def completed_predictions(source, reference, protocol):
    meta = read_json(ABL / "春节固定选择消融计算元数据.json")
    if meta["completed_folds"] != 14 or meta["OOF_rows_per_target"] != 24974 or meta["additional_inner_fits"] != 0:
        raise ValueError("All14 fixed-route ablation folds must be complete.")
    if meta["selection_repeated_or_changed"] or meta["raw_prediction_clipped"] or meta["signature"] != protocol["signature"] or meta["main_protocol_signature"] != protocol["main_protocol_signature"]:
        raise ValueError("Ablation selection/raw-prediction contract differs.")
    track(SOURCE, meta["source_sha256"])
    oldmeta = read_json(V2 / "双目标验证计算元数据.json")
    track(SOURCE, oldmeta["source_sha256"])
    oldpath = V2 / "OOF_双目标各规格逐站日预测.csv"
    track(oldpath, oldmeta["output_sha256"][oldpath.name])
    old = align(read_csv(oldpath, ["Date"]), reference)
    aggregate_path = ABL / "OOF_春节固定选择消融_长表.csv"
    track(aggregate_path, meta["output_sha256"][aggregate_path.name])
    aggregate = read_csv(aggregate_path, ["Date"])
    parts, errors = {}, []
    for target in TARGETS:
        part = align(aggregate[aggregate.target.eq(target)].copy(), reference)
        close(part.target_value, reference[target], 0)
        for year in range(2018, 2025):
            folder = ABL / "逐外年" / str(year) / target
            checkpoint = folder / "完成校验.json"
            track(checkpoint, meta["checkpoint_sha256"][f"{year}/{target}"])
            seal = read_json(checkpoint)
            if seal["signature"] != protocol["signature"]:
                raise ValueError("Ablation fold protocol differs.")
            for name, expected in seal["artifact_sha256"].items():
                track(folder / name, expected)
            track(MAIN / "逐外年" / str(year) / target / "完成校验.json", seal["main_checkpoint_sha256"])
            native = read_csv(folder / "OOF_春节消融预测.csv", ["Date"])
            fold_reference = reference[reference.custom_year.eq(year)].reset_index(drop=True)
            native = align(native, fold_reference)
            actual = part[part.custom_year.eq(year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, native, check_dtype=False, check_exact=True)
            fixed = read_json(folder / "模型与固定选择元数据.json")
            if fixed["selection_repeated_or_changed"]:
                raise ValueError("Ablation routes were reselected.")
            mainfolder = MAIN / "逐外年" / str(year) / target
            track(mainfolder / "模型与训练参数.json", fixed["main_metadata_sha256"])
            original = read_json(mainfolder / "模型与训练参数.json")
            if original["routes"]["global"] != fixed["routes"]["global"] or original["routes"]["season_gate"] != fixed["routes"]["season_gate"]:
                raise ValueError("Ablation changed the fixed main routes.")
            saved = align(read_csv(mainfolder / "OOF预测.csv", ["Date"]), fold_reference)
            for strategy in ["global", "season_gate"]:
                close(actual["pred_" + strategy + "_with_CNY"], saved["pred_" + strategy], 1e-6)
                if not actual["route_" + strategy].eq(saved["route_" + strategy]).all():
                    raise ValueError("Ablation source-row route identities differ.")
            errors.append({"target": target, "outer_year": year, "n_records": len(native), "routes_equal": True, "aggregate_equals_sealed_fold": True})
        frame = reference[[*KEYS, "custom_year", "get_season", "Regime_code", target]].copy()
        frame["v2_history_XGB"] = old[f"pred_{target}__weather_history__XGB"].to_numpy()
        for strategy in ["global", "season_gate"]:
            frame["main_" + strategy] = part[f"pred_{strategy}_with_CNY"].to_numpy()
            frame["no_CNY_" + strategy] = part[f"pred_{strategy}_no_CNY"].to_numpy()
        if not np.isfinite(frame[[target, *MODELS]].to_numpy()).all():
            raise ValueError("Missing raw observations or unmodified predictions.")
        parts[target] = frame
    return parts, errors


def draw(source, parts, cny_dates, diagnosis):
    for path in [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\msyh.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family": ["Times New Roman", "Microsoft YaHei", "DejaVu Sans"], "font.size": 9,
        "axes.unicode_minus": False, "svg.fonttype": "none", "axes.linewidth": .65})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.1), squeeze=False)
    fig.subplots_adjust(left=.075, right=.985, top=.85, bottom=.23, hspace=.30, wspace=.18)
    station_rows, daily_rows, metrics = [], [], []
    for col, (event_id, first, last) in enumerate(CASES):
        first, last = pd.Timestamp(first), pd.Timestamp(last)
        begin, finish = first - pd.Timedelta(days=2), last + pd.Timedelta(days=2)
        calendar = pd.date_range(begin, finish)
        festival = cny_dates.loc[first.year]
        for row, (target, label) in enumerate(TARGETS.items()):
            ax = axes[row, col]
            part = parts[target][parts[target].Date.between(begin, finish)].copy()
            if part.Site.nunique() != 10 or len(part) != len(source[source.Date.between(begin, finish)]):
                raise ValueError("A fixed case lost an original station or source record.")
            for _, station in part.groupby("Site", sort=True):
                values = station.set_index("Date")[target].reindex(calendar)
                ax.plot(calendar, values, color="#a6a6a6", alpha=.45, lw=.62, zorder=1)
            grouped = part.groupby("Date", sort=True)
            median = grouped[target].median()
            ax.plot(median.index, median, color="#111111", lw=1.8, marker="o", ms=3.5, label="观测站点中位数", zorder=6)
            for model, (name, color, ls, marker) in MODELS.items():
                predicted = grouped[model].median()
                ax.plot(predicted.index, predicted, color=color, ls=ls, marker=marker, lw=1.2, ms=2.7, label=name, zorder=4)
            ax.axvspan(first - pd.Timedelta(hours=10), last + pd.Timedelta(hours=10), color="#D8E6F4", alpha=.45, zorder=-3)
            ax.axvline(festival, color="#21684E", ls=(0, (2, 2)), lw=1.1, zorder=2)
            ax.text(festival, .965, f"春节 {festival:%m-%d}", transform=ax.get_xaxis_transform(),
                va="top", ha="center", color="#21684E", fontsize=8.7, bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none", "pad": 1.5})
            ax.set_xlim(begin - pd.Timedelta(hours=4), finish + pd.Timedelta(hours=4))
            ax.set_xticks(calendar); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax.set_ylabel(label + "（原表浓度量纲）", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8.7, direction="out", length=3)
            ax.grid(axis="y", color="#dddddd", lw=.45); ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(f"({chr(97 + col)}) {first.year}年 · {event_id}\n固定核心 {first:%m-%d}—{last:%m-%d}", loc="left", fontsize=10.3)
            else:
                ax.set_xlabel(f"真实日历日期（{first.year}年）", fontsize=9)
            for date, day in grouped:
                daily_rows.append({"event_id": event_id, "target": target, "Date": date, "within_fixed_core": first <= date <= last,
                    "official_CNY_date": festival, "n_available_sites": day.Site.nunique(), "observed_median": day[target].median(),
                    **{m + "_median": day[m].median() for m in MODELS}})
            export = part.rename(columns={target: "observed"}).copy()
            export["event_id"], export["target"] = event_id, target
            export["within_fixed_core"] = export.Date.between(first, last); export["official_CNY_date"] = festival
            station_rows.append(export)
            core = part[part.Date.between(first, last)]
            for model in MODELS:
                error = core[model] - core[target]
                values = {"event_id": event_id, "target": target, "model": model, "fixed_start": first, "fixed_end": last,
                    "n_station_days": len(core), "n_dates": core.Date.nunique(), "n_sites": core.Site.nunique(),
                    "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(np.abs(error))), "bias": float(error.mean())}
                if target == "CPM" and model == "v2_history_XGB":
                    old = diagnosis[diagnosis.event_id.eq(event_id) & diagnosis.model.eq("weather_history__XGB")].iloc[0]
                    close([values["RMSE"], values["bias"]], [old.RMSE, old.bias], 1e-5)
                metrics.append(values)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.insert(0, Line2D([], [], color="#a6a6a6", lw=.8)); labels.insert(0, "原10站观测细线")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=3, frameon=False, fontsize=8.6)
    fig.text(.075, .965, "旧v2 PM₂.₅最大过程误差：两个固定春节个例", fontsize=13, weight="bold")
    fig.text(.075, .922, "核心前后各2日；黑线为观测中位数，浅蓝为原固定核心，绿线为官方春节日。", fontsize=9.3)
    fig.text(.075, .038, "49列与删春节45列使用同一已选管线/轮数/训练键；45列仅移除4个春节控制并重拟合，不重新选路。", fontsize=8.6)
    fig.text(.075, .013, "所有站点保留于模型与误差评价；每日中位数仅展示。两例由旧v2失败诊断指定，未按新误差换例。", fontsize=8.6)
    return fig, pd.concat(station_rows, ignore_index=True), pd.DataFrame(daily_rows), pd.DataFrame(metrics)


def run(check_only=False):
    source, reference, protocol, dates, diagnosis = static_inputs()
    complete = ABL / "春节固定选择消融计算元数据.json"
    if check_only:
        print(json.dumps({"mode": "read_only_check", "source_rows": len(source), "OOF_rows_each_target": len(reference),
            "fixed_cases": CASES, "ablation_final_metadata_present": complete.exists(), "writes": 0}, ensure_ascii=False, indent=2))
        return
    parts, fold_qa = completed_predictions(source, reference, protocol)
    fig, station, daily, metrics = draw(source, parts, dates, diagnosis)
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for frame, suffix in [(station, "_原站点日绘图数据.csv"), (daily, "_每日中位展示数据.csv"), (metrics, "_固定核心逐站日误差.csv"), (pd.DataFrame(fold_qa), "_十四折同键固定路线QA.csv")]:
        path = OUT / (STEM + suffix); frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g"); outputs.append(path)
    for extension in ["png", "svg"]:
        path = OUT / (STEM + "." + extension)
        kwargs = {"dpi": 450} if extension == "png" else {"metadata": {"Date": None}}
        fig.savefig(path, facecolor="white", **kwargs); outputs.append(path)
    plt.close(fig)
    for path, digest in INPUTS.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input changed during plotting: {path}")
    meta = {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": sha(__file__),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "input_sha256": INPUTS, "output_sha256": {p.name: sha(p) for p in outputs}, "dpi": 450,
        "fixed_old_v2_failure_cases": CASES, "models": list(MODELS), "buffer_days": 2,
        "case_selection_changed": False, "case_selection_target": "CPM", "new_fits_by_plot_script": 0, "source_stations": 10, "full_source_rows": len(source),
        "OOF_rows_each_target": len(reference), "exported_station_target_days": len(station), "display_summary_only": "daily station median",
        "score_unit": "original station-days over fixed core", "official_CNY_dates": {str(y): str(dates.loc[y].date()) for y in [2024, 2025]},
        "ablation": "same main selected routes, training keys, policy, alpha and rounds; four CNY controls removed; no inner reselection",
        "model_average_before_fit": False, "predictions_clipped": False, "frozen_inputs_unchanged": True}
    (OUT / (STEM + "_QA元数据.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("CNY_FIXED_FAILURE_FIGURE_COMPLETE", OUT / (STEM + ".png"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Read-only checks of fixed old cases, official dates and available ablation metadata; no plotting.")
    args = parser.parse_args()
    run(check_only=args.check_inputs)
