"""Publication figures for the frozen 2026-11-12 Changsha optimization.

Read-only consumer: no model imports, fits, inference, event selection or changes
to scientific artifacts.  The default run requires the completed independent
evaluation.  ``--check-inputs`` inspects the static contract without writing.
All deliverables, including plot-source CSVs and hashes, go to 论文图_v3.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

for _option in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_option, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/changsha_optimization_20261112"
MAIN = BASE / "模型训练"
EVAL = BASE / "独立评价"
OUT = BASE / "论文图_v3"
OLD = ROOT / "outputs/changsha_stage2_stage3_20261111"
CLUSTER = ROOT / "outputs/changsha_kmeans_for_advisor_annotated_20261106"
SOURCE = CLUSTER / "长沙全部站点_Kmeans聚类结果.csv"
PROFILE = CLUSTER / "类别特征与占比.csv"
THIRD = OLD / "第三步个例"
TARGETS = ["CPM", "CO3"]
TARGET_LABELS = {"CPM": "PM₂.₅", "CO3": "O₃"}
KEYS = ["source_excel_row", "Site", "Date"]
SEASONS = ["春季", "夏季", "秋季", "冬季"]
REGIMES = [f"{s}-C{k}" for s, n in [("SPR", 3), ("SUM", 2), ("AUT", 3), ("WIN", 3)] for k in range(1, n + 1)]
CURRENT = ["近地面风速", "近地面风向", "高空风速", "高空风向", "气温", "边界层高度", "相对湿度", "海平面气压", "太阳辐射", "总云量", "降水"]
PAST = ["前期相对湿度", "前期边界层高度", "前期气温", "前期太阳辐射", "前期降水"]
PHYSICS = ["通风耦合代理", "温湿耦合代理", "前期近地面风速", "前期七日降水", "前期七日太阳辐射"]
CONTROLS = ["年内季节周期", "长期时间趋势", "春节相位", "周内周期", "站点"]
WEATHER = CURRENT + PAST + PHYSICS
DISPLAY = WEATHER + CONTROLS
SCOPES = [("pooled", "ALL", "全年"), *[("season", s, s) for s in SEASONS]]
PRIMARY = ["v2_history_XGB", "main_global", "main_season_gate", "catboost_global", "catboost_season_gate"]
BACKGROUND = ["main_season_gate", "history55_global", "history55_season_gate", "conditional56_global", "conditional56_season_gate"]
MODEL = {
    "v2_history_XGB": ("v2 气象＋前期气象35列", "#777777", "o", ":"),
    "main_global": ("XGB管线49 · 全年选路", "#0072B2", "o", "--"),
    "main_season_gate": ("XGB管线49 · 季节选路", "#D55E00", "s", "-"),
    "catboost_global": ("CatBoost49 · 全年选路", "#009E73", "^", "--"),
    "catboost_season_gate": ("CatBoost49 · 季节选路", "#8B3F98", "D", "-"),
    "history55_global": ("污染历史55 · 全年选路", "#0072B2", "o", "--"),
    "history55_season_gate": ("污染历史55 · 季节选路", "#0072B2", "s", "-"),
    "conditional56_global": ("同日另一污染物56 · 全年选路", "#A63603", "^", "--"),
    "conditional56_season_gate": ("同日另一污染物56 · 季节选路", "#A63603", "D", "-"),
}
EVENT_IDS = ["DUAL-20241231", "DUAL-20200828", "HUM-20210610", "HUM-20230205", "SUN-20220909", "SUN-20210909"]
CATEGORIES = [("compound", "复合高值"), ("humid_pm", "高湿低边界层PM₂.₅高值"), ("photo_o3", "偏暖强辐射O₃高值")]
INPUT_HASHES: dict[str, str] = {}
OUTPUTS: list[Path] = []


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def track(path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Input hash mismatch: {path}")
    key = str(path)
    if key in INPUT_HASHES and INPUT_HASHES[key] != actual:
        raise ValueError(f"Input changed during this run: {path}")
    INPUT_HASHES[key] = actual
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding="utf-8"))


def read_csv(path, dates=()):
    return pd.read_csv(track(path), float_precision="round_trip", parse_dates=list(dates) or None)


def owner_hash(metadata, base, path):
    relative = str(Path(path).relative_to(base))
    possible = [relative, relative.replace("\\", "/"), relative.replace("/", "\\")]
    candidates = [metadata["output_sha256"][key] for key in possible if key in metadata["output_sha256"]]
    if not candidates:
        raise ValueError(f"No owning completion hash for {path}")
    track(path, candidates[0])


def output_csv(frame, name):
    path = OUT / name
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")
    OUTPUTS.append(path)
    return path


def output_json(body, name):
    path = OUT / name
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    OUTPUTS.append(path)
    return path


def close(a, b, tol=1e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing/nonfinite values or unequal comparison shape.")
    maximum = float(np.max(np.abs(a - b))) if a.size else 0.
    if maximum > tol:
        raise ValueError(f"Numerical mismatch: {maximum:.9g} > {tol}")
    return maximum


def align(table, reference):
    if len(table) != len(reference) or table.duplicated(KEYS).any():
        raise ValueError("A complete unique common-key table is required.")
    table = table.sort_values(["Date", "Site"], kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(table[KEYS], reference[KEYS], check_dtype=False, check_exact=True)
    for field in ["custom_year", "get_season", "Regime_code"]:
        if field in table and not table[field].eq(reference[field]).all():
            raise ValueError(f"Common-key context differs: {field}")
    return table


def style():
    for name in [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\msyh.ttc"]:
        if Path(name).exists():
            font_manager.fontManager.addfont(name)
    plt.rcParams.update({"font.family": ["Times New Roman", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 9, "axes.unicode_minus": False, "svg.fonttype": "none", "mathtext.fontset": "stix",
        "axes.linewidth": .65, "lines.linewidth": 1.15, "figure.facecolor": "white", "savefig.facecolor": "white"})


def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3, width=.6, pad=3)
    if grid:
        ax.grid(axis=grid, color="#dedede", lw=.45, zorder=-10)
    ax.set_axisbelow(True)


def save_figure(fig, stem, details):
    paths = [OUT / f"{stem}.png", OUT / f"{stem}.svg"]
    fig.savefig(paths[0], dpi=450, facecolor="white")
    fig.savefig(paths[1], facecolor="white", metadata={"Date": None})
    plt.close(fig)
    OUTPUTS.extend(paths)
    plot_data = [p for p in OUTPUTS if p.suffix == ".csv" and p.name.startswith(stem)]
    output_json({"figure": stem, "dpi": 450, "script_sha256": sha(__file__),
        "input_sha256": dict(INPUT_HASHES), "details": details,
        "plot_data_sha256": {p.name: sha(p) for p in plot_data},
        "output_sha256": {p.name: sha(p) for p in paths}}, f"{stem}_图元数据.json")


def static_contract():
    protocol = read_json(MAIN / "运行协议.json")
    schema = read_json(MAIN / "输出schema与模型描述.json")
    source = read_csv(SOURCE, ["Date"]).sort_values(["Date", "Site"], kind="stable").reset_index(drop=True)
    track(SOURCE, protocol["source_sha256"])
    if len(source) != 35646 or source.Site.nunique() != 10 or source.duplicated(KEYS).any():
        raise ValueError("Original all-record source contract changed.")
    reference = source[source.custom_year.between(2018, 2024)].reset_index(drop=True)
    if len(reference) != 24974:
        raise ValueError("Expected the fixed 24,974 OOF source keys.")
    profiles = read_csv(PROFILE)
    if profiles.code.tolist() != REGIMES or len(profiles) != 11 or profiles.n.sum() != len(source):
        raise ValueError("Original 11-class full-record profiles changed.")
    counts = source.groupby("Regime_code").size().reindex(REGIMES)
    close(profiles.n, counts, 0)
    for code, row in profiles.set_index("code").iterrows():
        part = source[source.Regime_code.eq(code)]
        for field, prefix in [("Wind_speed", "WS"), ("Day_BLH", "BLH")]:
            observed = [part[field].min(), part[field].quantile(.25), part[field].median(), part[field].quantile(.75), part[field].max(), part[field].mean()]
            given = [row[prefix + "_" + x] for x in ["min", "q25", "median", "q75", "max", "mean"]]
            close(given, observed, 1e-5)
    for target in TARGETS:
        setting = protocol["configurations"][target + "__weather_history_physics_calendar49"]
        if len(setting["features"]) != 49 or set(setting["groups"]) != set(DISPLAY):
            raise ValueError("The 49-column / 26-group feature contract changed.")
    if schema["OOF_rows_per_target"] != len(reference) or len(schema["fold_descriptors"]) != 14:
        raise ValueError("Unexpected producer output schema.")
    third_meta = read_json(THIRD / "第三步计算元数据_v2.json")
    event_file = THIRD / "推荐模拟候选.csv"
    track(event_file, third_meta["output_sha256"][event_file.name])
    events = read_csv(event_file, ["start", "end"])
    if events.event_id.tolist() != EVENT_IDS or events.groupby("category").size().to_dict() != {c: 2 for c, _ in CATEGORIES}:
        raise ValueError("The original six recommended events must remain fixed.")
    track(SOURCE, third_meta["source_sha256"])
    return protocol, source, reference, profiles, events


def check_inputs():
    protocol, source, reference, profiles, events = static_contract()
    present = {name: (EVAL / name).exists() for name in ["独立评价计算元数据_v3.json", "独立OOF评分_v3.csv", "日期块配对CI_v3.csv", "已核同键全部预测_v3.csv"]}
    sample = next(iter(sorted((MAIN / "逐外年").glob("*/*/OOF_可加解释_global.csv"))), None)
    native_sample = None
    if sample is not None:
        header = pd.read_csv(track(sample), nrows=0).columns.tolist()
        for prefix in ["linear::", "tree::", "group::"]:
            if {x[len(prefix):] for x in header if x.startswith(prefix)} != set(DISPLAY):
                raise ValueError(f"Native sample schema differs: {prefix}")
        native_sample = {"path": str(sample), "groups_each_component": 26, "columns": len(header)}
    result = {"mode": "read_only_check", "source_rows": len(source), "OOF_rows_each_target": len(reference),
        "profiles": len(profiles), "weather_groups": len(WEATHER), "control_groups": len(CONTROLS),
        "fixed_event_ids": events.event_id.tolist(), "native_sample": native_sample,
        "final_evaluation_files_present": present, "ready_for_default_run": all(present.values()),
        "input_sha256": INPUT_HASHES, "writes": 0}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def load_completed(reference):
    meta = read_json(EVAL / "独立评价计算元数据_v3.json")
    if meta["status"] != "complete" or meta["completion_counts"] != {"main": 14, "catboost": 14, "background": 28}:
        raise ValueError("All frozen training families and the independent evaluation must finish first.")
    if meta["OOF_keys_each_target"] != 24974:
        raise ValueError("Independent evaluation key count changed.")
    if not meta["all56_hash_key_chronology_inner_native_model_component_audits_PASS"]:
        raise ValueError("Independent component/key audit is incomplete.")
    bindings_path = EVAL / "生产结果接口绑定.json"
    track(bindings_path, meta["producer_bindings_sha256"])
    bindings = read_json(bindings_path)
    for key, path in bindings["paths"].items():
        track(path, bindings["sha256"][key])
    track(EVAL / "评价科学协议.json", meta["scientific_protocol_sha256"])
    for name in ["独立OOF评分_v3.csv", "日期块配对CI_v3.csv", "已核同键全部预测_v3.csv"]:
        owner_hash(meta, EVAL, EVAL / name)
    scores = read_csv(EVAL / "独立OOF评分_v3.csv")
    cis = read_csv(EVAL / "日期块配对CI_v3.csv")
    wide = read_csv(EVAL / "已核同键全部预测_v3.csv", ["Date"])
    parts = {}
    for target in TARGETS:
        frame = align(wide[wide.target.eq(target)].copy(), reference)
        close(frame[target], reference[target], 0)
        required = set(PRIMARY + BACKGROUND)
        if not required.issubset(frame.columns) or not np.isfinite(frame[list(required)].to_numpy()).all():
            raise ValueError("Incomplete verified prediction columns.")
        parts[target] = frame
    # Recompute the exact visible scores from the verified same-key predictions.
    for target, frame in parts.items():
        for model in set(PRIMARY + BACKGROUND):
            for scope, group, _ in SCOPES:
                p = frame if scope == "pooled" else frame[frame.get_season.eq(group)]
                actual, pred = p[target].to_numpy(), p[model].to_numpy()
                error = pred - actual
                expected = [np.sqrt(np.mean(error ** 2)), 1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2), error.mean()]
                row = scores[scores.target.eq(target) & scores.model.eq(model) & scores.scope.eq(scope) & scores["group"].eq(group) & scores.subset.eq("all")]
                if len(row) != 1 or int(row.n_records.iloc[0]) != len(p):
                    raise ValueError("Visible score context is incomplete or duplicated.")
                close(row[["RMSE", "R2", "bias"]].iloc[0], expected, 2e-6)
    return meta, scores, cis, parts


def performance_figure(scores, models, stem, richer=False):
    chosen = scores[scores.model.isin(models) & scores.subset.eq("all") & scores.scope.isin(["pooled", "season"])].copy()
    output_csv(chosen, stem + "_绘图数值.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12.1, 6.9))
    fig.subplots_adjust(left=.072, right=.986, bottom=.215, top=.915, wspace=.29, hspace=.36)
    offsets = np.linspace(-.24, .24, len(models))
    for row, target in enumerate(TARGETS):
        for col, metric in enumerate(["RMSE", "R2", "bias"]):
            ax = axes[row, col]
            for offset, model in zip(offsets, models):
                values = []
                for scope, group, _ in SCOPES:
                    context = chosen[chosen.target.eq(target) & chosen.model.eq(model) & chosen.scope.eq(scope) & chosen["group"].eq(group)]
                    if len(context) != 1:
                        raise ValueError("Missing visible performance cell.")
                    values.append(float(context[metric].iloc[0]))
                label, color, marker, _ = MODEL[model]
                ax.plot(np.arange(5) + offset, values, lw=.65, alpha=.9, color=color,
                    marker=marker, ms=4.4, markeredgewidth=.6, label=label)
            ax.axvline(.5, lw=.7, color="#999999", ls="--")
            if metric in ["bias", "R2"]:
                ax.axhline(0, color="#444444", lw=.8, zorder=-2)
            ax.set_xticks(range(5), [c[2] for c in SCOPES])
            ax.set_xlim(-.48, 4.48)
            ax.set_title(f"({chr(97 + row * 3 + col)}) {TARGET_LABELS[target]} · " + {"RMSE": "RMSE", "R2": "R²", "bias": "平均偏差"}[metric], loc="left", fontsize=10.5)
            ax.set_ylabel("R²" if metric == "R2" else "原表浓度量纲")
            clean(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .085), ncol=3, frameon=False, fontsize=8.6)
    fig.text(.072, .969, "污染背景参照：更多观测信息" if richer else "双目标时间外OOF：全年与四季表现", fontsize=13, weight="bold")
    fig.text(.072, .049, "55列加入PM₂.₅/O₃各前1日、前3/7日历史；56列再加同日另一污染物。" if richer else "v2为35列气象/前期气象；新模型为相同49列气象/天气历史/外生日历与站点输入。", fontsize=8.5)
    fig.text(.072, .019, "固定24,974条共同站点日；平均偏差＝预测－观测。全年与各季分别评分。", fontsize=8.4)
    save_figure(fig, stem, {"models": models, "contexts": SCOPES, "richer_pollution_information_panel": richer,
        "metrics": ["RMSE", "R2", "bias_prediction_minus_observed"], "source": "independent_verified_same_key_scores"})


def ci_figure(cis):
    stem = "Fig01b_相对v2的日期块配对改善"
    selected = cis[cis.baseline_model.eq("v2_history_XGB") & cis.comparison_model.isin(PRIMARY[1:]) & cis.subset.eq("all") & cis.metric.eq("RMSE") & cis.block_days.eq(14) & cis.scope.isin(["pooled", "season"])].copy()
    if len(selected) != 40:
        raise ValueError("Expected 2 targets × 5 contexts × 4 paired comparisons.")
    if not selected.repeats.eq(2000).all():
        raise ValueError("Expected the frozen 2,000 bootstrap draws.")
    close(selected.gain_baseline_minus_comparison, selected.baseline - selected.comparison_value, 2e-6)
    output_csv(selected, stem + "_绘图数值.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8.1, 7.3), sharex=False)
    fig.subplots_adjust(left=.11, right=.97, top=.91, bottom=.185, hspace=.38)
    offsets = np.linspace(-.24, .24, 4)
    for ax, target in zip(axes, TARGETS):
        for offset, model in zip(offsets, PRIMARY[1:]):
            label, color, marker, _ = MODEL[model]
            for i, (scope, group, _) in enumerate(SCOPES):
                p = selected[selected.target.eq(target) & selected.comparison_model.eq(model) & selected.scope.eq(scope) & selected["group"].eq(group)]
                if len(p) != 1:
                    raise ValueError("Missing paired interval context.")
                p = p.iloc[0]
                y, estimate = i + offset, p.gain_baseline_minus_comparison
                if pd.notna(p.gain_lo95) and pd.notna(p.gain_hi95):
                    ax.hlines(y, p.gain_lo95, p.gain_hi95, color=color, lw=1.3)
                    ax.plot([p.gain_lo95, p.gain_hi95], [y, y], "|", ms=4, color=color)
                ax.plot(estimate, y, marker=marker, color=color, ms=4.3, label=label if i == 0 else None)
        ax.axvline(0, color="#444444", lw=.85)
        ax.set_yticks(range(5), [c[2] for c in SCOPES]); ax.invert_yaxis()
        ax.set_title(TARGET_LABELS[target], loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("RMSE改善＝v2气象/前期气象35列－新模型49列（原表浓度量纲）")
        clean(ax, "x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .055), ncol=2, frameon=False, fontsize=8.6)
    fig.text(.11, .96, "固定OOF预测的配对日期块区间", fontsize=13, weight="bold")
    fig.text(.11, .017, "14日日期块，同日全站共块，分层重采样2,000次；线为95%区间，正值表示误差减少。", fontsize=8.2)
    save_figure(fig, stem, {"comparison_baseline": "v2_history_XGB", "metric": "RMSE", "block_days": 14,
        "bootstrap_draws": 2000, "interval": "fixed-OOF descriptive paired percentile 95%", "new_blind_test": False})


def native_contributions(reference, parts):
    meta = read_json(MAIN / "优化训练计算元数据.json")
    if meta["completed_folds"] != 14 or meta["OOF_records_each_target"] != 24974:
        raise ValueError("The native main-model aggregation is incomplete.")
    summary, diagnostics = [], []
    for target in TARGETS:
        for strategy in ["global", "season_gate"]:
            path = MAIN / f"OOF_可加解释_{target}__{strategy}.csv"
            owner_hash(meta, MAIN, path)
            frame = align(read_csv(path, ["Date"]), reference)
            # Bind the convenient aggregate back to every independently audited fold.
            for year in range(2018, 2025):
                folder = MAIN / "逐外年" / str(year) / target
                checkpoint = folder / "完成校验.json"
                track(checkpoint, meta["fold_checkpoint_sha256"][f"{year}/{target}"])
                seal = read_json(checkpoint)
                filename = f"OOF_可加解释_{strategy}.csv"
                track(folder / filename, seal["artifact_sha256"][filename])
                fold_reference = reference[reference.custom_year.eq(year)].reset_index(drop=True)
                fold = align(read_csv(folder / filename, ["Date"]), fold_reference)
                aggregate_slice = frame[frame.custom_year.eq(year)].reset_index(drop=True)
                pd.testing.assert_frame_equal(aggregate_slice, fold, check_dtype=False, check_exact=True)
            if not frame.target.eq(target).all() or not frame.strategy.eq(strategy).all():
                raise ValueError("Contribution identity differs.")
            close(frame.target_value, reference[target], 0)
            values = {prefix: frame[[prefix + "::" + g for g in DISPLAY]].to_numpy(float) for prefix in ["linear", "tree", "group"]}
            component_error = close(values["group"], values["linear"] + values["tree"], .003)
            reconstruction_error = close(values["group"].sum(axis=1) + frame.linear_bias + frame.tree_bias, frame.prediction, .003)
            prediction_error = close(frame.prediction, parts[target]["main_" + strategy], 2e-6)
            diagnostics.append({"target": target, "strategy": strategy, "n_records": len(frame),
                "n_routes": frame.pipeline_id.nunique(), "component_max_abs_error": component_error,
                "prediction_reconstruction_max_abs_error": reconstruction_error, "verified_prediction_max_abs_error": prediction_error})
            for code in REGIMES:
                mask = frame.Regime_code.eq(code).to_numpy()
                if not mask.any():
                    raise ValueError("A native contribution class is missing.")
                magnitudes = np.abs(values["group"][mask]).mean(axis=0)
                denominator = float(magnitudes.sum())
                if denominator <= 0:
                    raise ValueError("Zero contribution denominator.")
                ranks = pd.Series(magnitudes, index=DISPLAY).loc[WEATHER].rank(ascending=False, method="min")
                for j, group in enumerate(DISPLAY):
                    vector = values["group"][mask, j]
                    summary.append({"target": target, "strategy": strategy, "Regime_code": code, "feature_group": group,
                        "group_type": "当日气象" if group in CURRENT else "前期气象" if group in PAST else "派生与过程气象" if group in PHYSICS else "时间/站点控制",
                        "n_records": int(mask.sum()), "n_dates": frame.loc[mask, "Date"].nunique(),
                        "mean_abs_combined_component": magnitudes[j], "mean_combined_component": vector.mean(),
                        "mean_abs_linear_component": np.abs(values["linear"][mask, j]).mean(),
                        "mean_abs_tree_SHAP": np.abs(values["tree"][mask, j]).mean(),
                        "positive_share": np.mean(vector > 1e-9), "negative_share": np.mean(vector < -1e-9),
                        "share_of_all_26_groups_pct": 100 * magnitudes[j] / denominator,
                        "weather_rank": int(ranks[group]) if group in WEATHER else np.nan})
    result = pd.DataFrame(summary)
    if len(result) != 2 * 2 * 11 * 26:
        raise ValueError("Native summary cell count differs.")
    output_csv(result, "新OOF_原生26组贡献_逐目标路线气象类.csv")
    output_csv(pd.DataFrame(diagnostics), "新OOF_可加组件绘图重构检查.csv")
    return result


def contribution_figure(summary, strategy):
    stem = "Fig02" + ("a_全年选路" if strategy == "global" else "b_季节条件选路") + "_气象类别原生贡献"
    subset = summary[summary.strategy.eq(strategy)].copy()
    output_csv(subset, stem + "_绘图数值.csv")
    vmax = max(5., 5. * math.ceil(float(subset.share_of_all_26_groups_pct.max()) / 5.))
    norm, cmap = Normalize(0, vmax), plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 11.4), sharey=True)
    fig.subplots_adjust(left=.153, right=.925, bottom=.14, top=.87, wspace=.066)
    for panel, (target, ax) in enumerate(zip(TARGETS, axes)):
        part = subset[subset.target.eq(target)]
        matrix = part.pivot(index="feature_group", columns="Regime_code", values="share_of_all_26_groups_pct").reindex(index=DISPLAY, columns=REGIMES)
        if matrix.isna().any().any():
            raise ValueError("A contribution heatmap cell is missing.")
        close(matrix.sum(axis=0), np.full(11, 100.), 1e-7)
        image = ax.imshow(matrix, norm=norm, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(11), [c.split("-")[1] for c in REGIMES])
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5)
        ax.set_yticks(range(26), DISPLAY, fontsize=9.2)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_xticks(np.arange(-.5, 11, 1), minor=True); ax.set_yticks(np.arange(-.5, 26, 1), minor=True)
        ax.tick_params(which="minor", length=0); ax.grid(which="minor", color="white", lw=.32)
        for separator in [10.5, 15.5, 20.5, 24.5]:
            ax.axhline(separator, color="white", lw=2.6)
        for separator in [2.5, 4.5, 7.5]:
            ax.axvline(separator, color="white", lw=2.6)
        begin = 0
        for season, n in zip(SEASONS, [3, 2, 3, 3]):
            ax.text((begin + n / 2) / 11, 1.045, season, transform=ax.transAxes, ha="center", fontsize=10)
            begin += n
        ax.set_title(f"({chr(97 + panel)}) {TARGET_LABELS[target]}", loc="left", weight="bold", fontsize=13, pad=49)
        for col, code in enumerate(REGIMES):
            cls = part[part.Regime_code.eq(code)].set_index("feature_group")
            top = cls.loc[WEATHER].sort_values("mean_abs_combined_component", ascending=False, kind="stable").head(3).index
            for row, feature in enumerate(DISPLAY):
                value = matrix.loc[feature, code]
                luminance = np.dot(cmap(norm(value))[:3], [.2126, .7152, .0722])
                ax.text(col, row, f"{value:.1f}", ha="center", va="center", color="#111111" if luminance > .53 else "white", fontsize=8.5,
                    weight="bold" if feature in top else "normal")
                if feature in top:
                    ax.add_patch(Rectangle((col - .445, row - .435), .89, .87, fill=False, edgecolor="white", lw=1.3))
                    ax.add_patch(Rectangle((col - .445, row - .435), .89, .87, fill=False, edgecolor="#151515", lw=.4))
            ax.text((col + .5) / 11, -.022, f"{int(cls.n_records.iloc[0]):,}\n{int(cls.n_dates.iloc[0])}", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, linespacing=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for tick in axes[0].get_yticklabels()[21:]:
        tick.set_color("#6B4A3A")
    cax = fig.add_axes([.944, .235, .012, .59])
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("占本类全部26组平均绝对组件之和（%）", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(.153, .974, "同一原气象类别内的时间外预测贡献", fontsize=13, weight="bold")
    fig.text(.153, .943, "全年选路" if strategy == "global" else "季节选路：按已知季节条件解释所选管线", fontsize=10.4)
    fig.text(.153, .082, "单格＝mean |线性组件＋树SHAP有符号组和| 的占比；每列26组合计100%。边框为21个气象组中的Top3。", fontsize=8.4)
    fig.text(.153, .054, "时间控制与站点单独分区并计入分母；n / d 为OOF站点日 / 日期数。颜色线性，未截顶。", fontsize=8.4)
    fig.text(.153, .026, "线性组件与原生树SHAP分别保存。季节选路解释已条件化的管线；贡献幅度不表示促进/抑制或因果效应。", fontsize=8.2)
    save_figure(fig, stem, {"strategy": strategy, "targets": TARGETS, "groups": DISPLAY, "weather_groups": WEATHER,
        "conditional_on_known_calendar_route": strategy == "season_gate", "mean_abs_formula": "mean(abs(linear_group + tree_group))",
        "denominator": "sum over all26 groups", "colormap": "viridis", "linear_range_percent": [0, vmax], "cells": len(subset)})


def profile_tables(summary, profiles):
    original = profiles.rename(columns={c: "original_all_records_" + c for c in profiles if c != "code"}).rename(columns={"code": "Regime_code"})
    joined = summary.merge(original, on="Regime_code", validate="many_to_one")
    output_csv(joined, "原气象类全部物理字段与新OOF全部26组贡献.csv")
    rows = []
    for (target, strategy, code), frame in summary.groupby(["target", "strategy", "Regime_code"], sort=False):
        p = profiles.set_index("code").loc[code]
        top = frame[frame.feature_group.isin(WEATHER)].sort_values("mean_abs_combined_component", ascending=False, kind="stable").head(3)
        record = {"target": target, "strategy": strategy, "Regime_code": code,
            **{"original_all_records_" + c: p[c] for c in profiles if c != "code"},
            "new_OOF_n_records": int(frame.n_records.iloc[0]), "new_OOF_n_dates": int(frame.n_dates.iloc[0]),
            "weather_groups_ranked": 21, "groups_in_denominator": 26}
        for rank, row in enumerate(top.itertuples(), 1):
            for field in ["feature_group", "mean_abs_combined_component", "share_of_all_26_groups_pct", "mean_combined_component", "mean_abs_linear_component", "mean_abs_tree_SHAP"]:
                record[f"weather_top{rank}_{field}"] = getattr(row, field)
        record["compressed_physical_description"] = (f"{p.description}；全记录风速中位{p.WS_median:.2f} m/s、BLH中位{p.BLH_median:.0f} m，"
            f"来向圆均值{p.WD_circular_mean_deg:.0f}°、R={p.direction_R:.2f}；新OOF气象Top3：" + "、".join(top.feature_group))
        rows.append(record)
    result = pd.DataFrame(rows)
    output_csv(result, "原气象类全记录画像与新双目标气象Top3.csv")
    return result


def profile_figure(profiles, ranking, strategy):
    stem = "Fig03" + ("a_全年选路" if strategy == "global" else "b_季节条件选路") + "_原气象类物理画像与新贡献"
    output_csv(ranking[ranking.strategy.eq(strategy)], stem + "_绘图数值.csv")
    fig, axes = plt.subplots(1, 5, figsize=(15.2, 7.7), sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.15, 1.15, 2.45, 2.45]})
    fig.subplots_adjust(left=.215, right=.985, top=.865, bottom=.125, wspace=.15)
    y = np.arange(11)
    colors = ["#0072B2", "#D55E00", "#008267"]
    for i, p in enumerate(profiles.itertuples()):
        color = colors[int(p.cluster) - 1]
        for ax, prefix in zip(axes[:2], ["WS", "BLH"]):
            med, q1, q3 = [getattr(p, prefix + "_" + s) for s in ["median", "q25", "q75"]]
            ax.errorbar(med, i, xerr=[[med - q1], [q3 - med]], fmt="o", color=color, ms=4.5, capsize=2, lw=1.3)
        axes[2].scatter(p.WD_circular_mean_deg, i, color=color, s=18 + p.direction_R * 40, zorder=3)
        axes[2].text(375, i, f"{p.direction_R:.2f}", ha="left", va="center", fontsize=8)
        for ax, target in zip(axes[3:], TARGETS):
            selected = ranking[ranking.target.eq(target) & ranking.strategy.eq(strategy) & ranking.Regime_code.eq(p.code)]
            if len(selected) != 1:
                raise ValueError("Compressed profile ranking cell missing.")
            r = selected.iloc[0]
            text = "\n".join(f"{k}  {r[f'weather_top{k}_feature_group']}  {r[f'weather_top{k}_share_of_all_26_groups_pct']:.1f}%" for k in range(1, 4))
            ax.text(.02, i, text, va="center", ha="left", fontsize=8.5, linespacing=1.32)
    labels = [f"{p.code}  {p.description}" for p in profiles.itertuples()]
    axes[0].set_yticks(y, labels, fontsize=8.5)
    for ax in axes:
        ax.set_ylim(10.6, -.6)
        for sep in [2.5, 4.5, 7.5]:
            ax.axhline(sep, color="#bbbbbb", lw=.8)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_title("(a) 合成风速", fontsize=10, loc="left"); axes[0].set_xlabel("中位数 / IQR（m s⁻¹）", fontsize=8)
    axes[1].set_title("(b) 边界层高度", fontsize=10, loc="left"); axes[1].set_xlabel("中位数 / IQR（m）", fontsize=8)
    axes[2].set_title("(c) 来向 / R", fontsize=10, loc="left"); axes[2].set_xlim(-10, 450)
    axes[2].set_xticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"]); axes[2].set_xlabel("圆均值；右侧为集中度R", fontsize=8)
    for ax, target, letter in zip(axes[3:], TARGETS, ["d", "e"]):
        ax.set_xlim(0, 1); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.set_title(f"({letter}) {TARGET_LABELS[target]} 气象Top3", fontsize=10, loc="left")
    for ax in axes[:3]:
        ax.grid(axis="x", color="#dddddd", lw=.45); ax.set_axisbelow(True)
    fig.text(.215, .965, "原气象类别的物理画像与新OOF贡献排序", fontsize=13, weight="bold")
    fig.text(.215, .928, "全年选路" if strategy == "global" else "已知季节条件下的选路管线", fontsize=10)
    fig.text(.215, .059, "物理画像使用原全35,646条站点日；贡献排名使用固定24,974条OOF，同一类别分别统计。", fontsize=8.5)
    fig.text(.215, .026, "Top3仅在21个气象/天气历史/派生组内排名，百分比仍以全部26组为分母。圆来向需结合R及CSV中完整八方位比例。", fontsize=8.3)
    save_figure(fig, stem, {"physical_profiles_records": 35646, "contribution_records_each_target": 24974,
        "strategy": strategy, "ranked_groups": 21, "denominator_groups": 26, "all_original_profile_fields_exported": True})


def episode_figures(events, source, parts):
    for index, (category, title) in enumerate(CATEGORIES):
        chosen = events[events.category.eq(category)]  # Preserve original recommendation order.
        if len(chosen) != 2:
            raise ValueError("Two fixed recommendations per category required.")
        stem = f"Fig05{chr(97 + index)}_原推荐六事件_{category}_双目标OOF轨迹"
        fig, axes = plt.subplots(2, 2, figsize=(11.1, 6.8), squeeze=False)
        fig.subplots_adjust(left=.075, right=.985, bottom=.225, top=.85, wspace=.18, hspace=.3)
        rows, scores = [], []
        for col, event in enumerate(chosen.itertuples()):
            start, end = event.start - pd.Timedelta(days=2), event.end + pd.Timedelta(days=2)
            for row, target in enumerate(TARGETS):
                ax = axes[row, col]
                part = parts[target][parts[target].Date.between(start, end)].copy()
                expected = source[source.Date.between(start, end)]
                if len(part) != len(expected):
                    raise ValueError("An original event buffer lacks complete OOF coverage.")
                grouped = part.groupby("Date", sort=True)
                median = grouped[target].median(); q1 = grouped[target].quantile(.25); q3 = grouped[target].quantile(.75)
                xx = (median.index - event.start).days.to_numpy()
                ax.axvspan(-.45, (event.end - event.start).days + .45, color="#D8E6F4", alpha=.5, zorder=-5)
                ax.fill_between(xx, q1, q3, color="#bcbcbc", alpha=.46, lw=0, label="观测站点IQR")
                ax.plot(xx, median, "o-", color="#171717", ms=3, lw=1.5, label="观测站点中位数", zorder=5)
                for model in PRIMARY:
                    label, color, marker, ls = MODEL[model]
                    pred = grouped[model].median()
                    ax.plot(xx, pred, ls=ls, marker=marker, ms=2.4, color=color, lw=1.05, label=label)
                for date in median.index:
                    day = part[part.Date.eq(date)]
                    record = {"event_id": event.event_id, "category": category, "target": target, "Date": date,
                        "relative_day": int((date - event.start).days), "within_fixed_core": event.start <= date <= event.end,
                        "n_sites": day.Site.nunique(), "observed_median": median.loc[date], "observed_q25": q1.loc[date], "observed_q75": q3.loc[date]}
                    record.update({model + "_median": day[model].median() for model in PRIMARY})
                    rows.append(record)
                core = part[part.Date.between(event.start, event.end)]
                for model in PRIMARY:
                    error = core[model] - core[target]
                    scores.append({"event_id": event.event_id, "category": category, "target": target, "model": model,
                        "fixed_start": event.start, "fixed_end": event.end, "n_core_station_days": len(core),
                        "RMSE_station_days": np.sqrt(np.mean(error ** 2)), "bias_station_days": error.mean(), "MAE_station_days": np.abs(error).mean()})
                ax.set_xticks(xx); ax.set_ylabel(TARGET_LABELS[target] + "（原表浓度量纲）", fontsize=8.5)
                if row == 0:
                    ax.set_title(f"({chr(97 + col)}) {event.event_id}\n{event.start:%Y-%m-%d}—{event.end:%Y-%m-%d}", loc="left", fontsize=9.7)
                else:
                    ax.set_xlabel("距固定过程起始日（日）", fontsize=8.5)
                clean(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .07), ncol=3, fontsize=8.2, frameon=False)
        fig.text(.075, .965, title + "：原推荐两例", fontsize=13, weight="bold")
        fig.text(.075, .927, "原观测筛选与核心日期保持固定；阴影为核心过程，前后各展示2日。", fontsize=9)
        fig.text(.075, .025, "各日均对同一组可用站点聚合；中位数与IQR仅用于展示。事件误差CSV按原站点日计算。", fontsize=8.4)
        output_csv(pd.DataFrame(rows), stem + "_每日展示数值.csv")
        output_csv(pd.DataFrame(scores), stem + "_固定核心逐站日误差.csv")
        save_figure(fig, stem, {"fixed_event_ids": chosen.event_id.tolist(), "core_dates_reselected": False,
            "models": PRIMARY, "daily_summary": "same available stations median, observations IQR", "buffer_days": 2,
            "event_scores": "unaggregated station-days, original fixed core"})


def optional_interaction_figures(reference, parts):
    folder = BASE / "条件交互_v3"
    completion = folder / "精确交互完成元数据.json"
    if not completion.exists():
        return {"status": "pending", "reason": "exact conditional56 interaction completion metadata not yet present"}
    meta = read_json(completion)
    if meta["status"] != "complete" or meta["n_models"] != 14 or meta["n_rows"] != 49948 or meta["model_refits"] != 0:
        raise ValueError("Unexpected exact-interaction completion contract.")
    track(SOURCE, meta["source_sha256"])
    track(folder / "精确交互预定义协议.json", meta["rule_sha256"])
    path = folder / "双目标条件56_全OOF精确交互.csv"
    owner_hash(meta, folder, path)
    interactions = read_csv(path, ["Date"])
    limits = {}
    for index, target in enumerate(TARGETS):
        other = "CO3" if target == "CPM" else "CPM"
        table = align(interactions[interactions.target.eq(target)].copy(), reference)
        if not table.spec.eq("conditional56").all() or not table.strategy.eq("global").all():
            raise ValueError("The interaction figure must use the conditional56 global route.")
        # Producer CSVs retain10 significant digits; compare to full source floats.
        close(table[["Day_RH", "CPM", "CO3"]], reference[["Day_RH", "CPM", "CO3"]], 1e-6)
        close(table.prediction, parts[target].conditional56_global, 1e-5)
        close(table.pair2Phi, table.Phi_RH_other + table.Phi_other_RH, 1e-6)
        for year in range(2018, 2025):
            done = read_json(folder / f"{year}_{target}_完成.json")
            track(folder / "精确交互预定义协议.json", done["rule_sha256"])
            track(BASE / "污染背景参照" / "逐外年" / str(year) / (target + "__conditional56") / "完成校验.json", done["checkpoint_sha256"])
            piece_path = folder / f"{year}_{target}_精确交互.csv"
            track(piece_path, done["output_sha256"])
            fold_reference = reference[reference.custom_year.eq(year)].reset_index(drop=True)
            piece = align(read_csv(piece_path, ["Date"]), fold_reference)
            subset = table[table.custom_year.eq(year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(subset, piece, check_dtype=False, check_exact=True)
            if piece.model_path.nunique() != 1:
                raise ValueError("An interaction fold must retain one fixed global model.")
            track(piece.model_path.iloc[0], done["model_sha256"])
        xedges = np.quantile(table.Day_RH, np.linspace(0, 1, 11))
        yedges = np.quantile(table[other], np.linspace(0, 1, 11))
        if np.any(np.diff(xedges) <= 0) or np.any(np.diff(yedges) <= 0):
            raise ValueError("Actual decile edges are not unique; binning must be explicitly revised.")
        table["RH_bin"] = pd.cut(table.Day_RH, bins=xedges, labels=False, include_lowest=True)
        table["other_bin"] = pd.cut(table[other], bins=yedges, labels=False, include_lowest=True)
        cells = []
        for iy in range(10):
            for ix in range(10):
                cell = table[table.RH_bin.eq(ix) & table.other_bin.eq(iy)]
                count, dates = len(cell), cell.Date.nunique()
                cells.append({"target": target, "spec": "conditional56", "strategy": "global", "other_pollutant": other,
                    "RH_bin": ix, "other_bin": iy, "RH_lower_actual": xedges[ix], "RH_upper_actual": xedges[ix + 1],
                    "other_lower_actual": yedges[iy], "other_upper_actual": yedges[iy + 1], "first_RH_bin_includes_lower_edge": ix == 0,
                    "first_other_bin_includes_lower_edge": iy == 0,
                    "n_station_days": count, "n_dates": dates, "n_sites": cell.Site.nunique(), "supported": count >= 30 and dates >= 10,
                    "mean_pair2Phi": cell.pair2Phi.mean(), "median_pair2Phi": cell.pair2Phi.median(),
                    "mean_abs_pair2Phi": cell.pair2Phi.abs().mean()})
        bins = pd.DataFrame(cells)
        stem = f"Fig06{chr(97 + index)}_{target}_条件56湿度与同日{other}_精确交互"
        output_csv(bins, stem + "_全部分箱计数边界及交互.csv")
        output_csv(pd.DataFrame({"quantile": np.linspace(0, 1, 11), "RH_actual_edge": xedges, "other_actual_edge": yedges}), stem + "_实际十分位边界.csv")
        raw = bins.mean_pair2Phi.to_numpy().reshape(10, 10)
        support = bins.supported.to_numpy().reshape(10, 10)
        if not support.any():
            raise ValueError("No interaction bin satisfies the declared support rule.")
        magnitude = float(np.nanmax(np.abs(raw[support])))
        magnitude = magnitude if magnitude > 0 else np.finfo(float).eps
        limits[target] = [-magnitude, magnitude]
        fig, ax = plt.subplots(figsize=(8.1, 6.9))
        fig.subplots_adjust(left=.11, right=.80, bottom=.15, top=.82)
        cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#ececec")
        image = ax.pcolormesh(xedges, yedges, np.ma.masked_where(~support, raw), cmap=cmap,
            norm=TwoSlopeNorm(vmin=-magnitude, vcenter=0, vmax=magnitude), shading="flat", edgecolors="white", linewidth=.45)
        for cell in bins[~bins.supported].itertuples():
            ax.add_patch(Rectangle((cell.RH_lower_actual, cell.other_lower_actual),
                cell.RH_upper_actual - cell.RH_lower_actual, cell.other_upper_actual - cell.other_lower_actual,
                facecolor="#ececec", edgecolor="#b7b7b7", hatch="///", lw=.3))
        ax.set_xlabel("当日相对湿度（原始RH，%）", fontsize=10)
        ax.set_ylabel(TARGET_LABELS[other] + "（同日另一污染物；原表浓度量纲）", fontsize=10)
        ax.set_xticks(xedges[::2]); ax.set_yticks(yedges[::2]); ax.tick_params(labelsize=9)
        bar = fig.colorbar(image, cax=fig.add_axes([.84, .20, .025, .57]))
        bar.set_label("mean 2Φ（" + TARGET_LABELS[target] + "原表量纲）", fontsize=10)
        bar.ax.tick_params(labelsize=9)
        fig.text(.11, .963, TARGET_LABELS[target] + "响应：RH × 同日" + TARGET_LABELS[other] + "精确交互", fontsize=13, weight="bold")
        fig.text(.11, .919, "conditional56 · 全年选路 · 含两污染物历史及同日另一污染物", fontsize=10)
        fig.text(.11, .868, "本图使用该目标独立色标，勿按颜色深浅跨目标比较。", fontsize=10.5, color="#8E2A24", weight="bold")
        fig.text(.11, .074, "按实际观测十分位划分；斜线箱为支持不足（<30站点日或<10日期）。", fontsize=8.7)
        fig.text(.11, .032, "2Φ为原生精确SHAP交互的双向之和；每箱均值。完整边界、计数及未掩膜数值另存CSV。", fontsize=8.5)
        save_figure(fig, stem, {"target": target, "other_pollutant": other, "spec": "conditional56", "strategy": "global",
            "n_models_for_target": 7, "n_records": len(table), "binning": "actual observed target-specific deciles",
            "min_station_days": 30, "min_dates": 10, "supported_cells": int(support.sum()), "total_cells": 100,
            "display": "actual physical bin widths, unsupported bins hatched", "independent_target_color_scale": True,
            "linear_symmetric_color_limits": [-magnitude, magnitude], "interaction": "Phi_RH_other + Phi_other_RH",
            "input_layer": "49 weather/calendar +6 earlier-pollution covariates +current other pollutant"})
    return {"status": "complete", "independent_target_color_limits": limits}


def run():
    INPUT_HASHES.clear(); OUTPUTS.clear()
    protocol, source, reference, profiles, events = static_contract()
    independent, scores, cis, parts = load_completed(reference)
    # All gating/identity checks occur before the first file is created.
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    summary = native_contributions(reference, parts)
    rankings = profile_tables(summary, profiles)
    performance_figure(scores, PRIMARY, "Fig01a_双目标总体与四季表现")
    ci_figure(cis)
    performance_figure(scores, BACKGROUND, "Fig04_污染背景信息层单列参照", richer=True)
    for strategy in ["global", "season_gate"]:
        contribution_figure(summary, strategy)
        profile_figure(profiles, rankings, strategy)
    episode_figures(events, source, parts)
    interaction_status = optional_interaction_figures(reference, parts)
    for path, digest in INPUT_HASHES.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input changed during plotting: {path}")
    metadata = {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "input_sha256": INPUT_HASHES, "output_sha256": {p.name: sha(p) for p in OUTPUTS},
        "source_rows": len(source), "OOF_keys_each_target": len(reference), "native_summary_cells": len(summary),
        "fixed_event_ids": events.event_id.tolist(), "trained_models": 0, "old_SHAP_consumed": False,
        "prediction_clipping": False, "weather_groups_ranked": 21, "all_model_groups_in_denominator": 26,
        "season_gate_scope": "linear additive plus native tree SHAP of route conditioned on known season; no unconditional switching-function SHAP",
        "independent_evaluation_sha256": sha(EVAL / "独立评价计算元数据_v3.json"),
        "frozen_input_hashes_unchanged": True, "dpi": 450, "figure_count": sum(p.suffix == ".png" for p in OUTPUTS)}
    metadata["optional_conditional56_interactions"] = interaction_status
    output_json(metadata, "论文图_v3_总元数据.json")
    print("V3_PUBLICATION_FIGURES_COMPLETE", metadata["figure_count"], "figures;", len(summary), "native cells;", OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Read-only static schemas, physical profiles and fixed-event validation; creates no files.")
    parser.add_argument("--interactions-only", action="store_true", help="After independent completion, add exact conditional56 interaction figures without redrawing the main figures.")
    parser.add_argument("--wait-for-final", action="store_true", help="Wait read-only for the final independent metadata, then execute the normal guarded figure run.")
    args = parser.parse_args()
    if args.wait_for_final:
        print("V3_FIGURE_WAITER_STARTED", os.getpid(), flush=True)
        while not (EVAL / "独立评价计算元数据_v3.json").exists():
            time.sleep(30)
        print("V3_FINAL_EVALUATION_METADATA_FOUND", flush=True)
    if args.check_inputs:
        check_inputs()
    elif args.interactions_only:
        _, _, reference, _, _ = static_contract()
        _, _, _, parts = load_completed(reference)
        OUT.mkdir(parents=True, exist_ok=True); style()
        status = optional_interaction_figures(reference, parts)
        for path, digest in INPUT_HASHES.items():
            if sha(path) != digest:
                raise ValueError(f"Frozen input changed: {path}")
        if status["status"] == "complete":
            output_json({"status": status, "script_sha256": sha(__file__), "input_sha256": INPUT_HASHES,
                "output_sha256": {p.name: sha(p) for p in OUTPUTS}}, "条件56交互图_补充总元数据.json")
        print(json.dumps(status, ensure_ascii=False))
    else:
        run()
