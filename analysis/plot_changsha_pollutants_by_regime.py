"""Describe the original pollutant values within each seasonal weather cluster."""

import numpy as np
import pandas as pd

from met_benchmark_common import SEASONS, plt, style


POLLUTANTS = {"CPM": "PM₂.₅", "CO3": "O₃"}
COLORS = {1: "#0072B2", 2: "#D55E00", 3: "#008267"}


def per_regime_summary(data):
    """Return site-day counts and exact percentiles by season and cluster."""
    if not data["get_season"].isin(SEASONS).all():
        raise ValueError("存在未识别的季节")
    if not data["Kmeans_cluster"].isin(COLORS).all():
        raise ValueError("存在未识别的聚类编号")
    if not np.isfinite(data[list(POLLUTANTS)].to_numpy(dtype=float)).all():
        raise ValueError("污染物记录含缺失值或非有限值")

    rows = []
    for season in SEASONS:
        seasonal = data.loc[data["get_season"] == season]
        for cluster, group in seasonal.groupby("Kmeans_cluster", sort=True):
            row = {"season": season, "cluster": int(cluster), "n": len(group)}
            for field in POLLUTANTS:
                p05, q1, median, q3, p95 = np.percentile(
                    group[field].to_numpy(dtype=float), [5, 25, 50, 75, 95]
                )
                row.update({
                    f"{field}_P05": p05,
                    f"{field}_Q1": q1,
                    f"{field}_median": median,
                    f"{field}_Q3": q3,
                    f"{field}_P95": p95,
                    f"{field}_IQR": q3 - q1,
                })
            rows.append(row)
    return pd.DataFrame(rows)


def pollutant_figure(data):
    """Return a two-row seasonal figure with matched scales within pollutant."""
    style()
    summary = per_regime_summary(data)
    fig, axes = plt.subplots(2, 4, figsize=(11.7, 8.27), sharey="row")
    fig.subplots_adjust(left=.092, right=.975, top=.834, bottom=.218,
                        wspace=.18, hspace=.43)
    fig.text(.092, .943, "长沙四季气象类型下的 PM₂.₅ 与 O₃ 分布",
             fontsize=19, weight="bold", va="top")
    fig.text(.092, .89, "按气象 K-means 类别汇总各站点日记录",
             fontsize=11, color="#424242", va="top")

    for row, (field, name) in enumerate(POLLUTANTS.items()):
        lower = min(0, summary[f"{field}_P05"].min())
        upper = summary[f"{field}_P95"].max()
        pad = .07 * max(upper - lower, 1)
        axes[row, 0].set_ylim(lower, upper + pad)
        axes[row, 0].set_ylabel(f"{name}（{field} 原始数值）", fontsize=11)
        for col, season in enumerate(SEASONS):
            ax = axes[row, col]
            seasonal = summary.loc[summary["season"] == season]
            groups = seasonal["cluster"].tolist()
            boxes = [{
                "med": record[f"{field}_median"],
                "q1": record[f"{field}_Q1"],
                "q3": record[f"{field}_Q3"],
                "whislo": record[f"{field}_P05"],
                "whishi": record[f"{field}_P95"],
            } for record in seasonal.to_dict("records")]
            artists = ax.bxp(
                boxes, positions=groups, widths=.44, patch_artist=True,
                showfliers=False, manage_ticks=False,
                boxprops={"edgecolor": "#282828", "linewidth": 1},
                medianprops={"color": "#202020", "linewidth": 1.7},
                whiskerprops={"color": "#282828", "linewidth": 1},
                capprops={"color": "#282828", "linewidth": 1},
            )
            for box, cluster in zip(artists["boxes"], groups):
                box.set_facecolor(COLORS[cluster])
                box.set_alpha(.44)

            if row == 0:
                ax.set_title(season, fontsize=13, weight="bold", pad=10)
            ax.set_xticks(groups, [
                f"C{cluster}\n{n:,}条"
                for cluster, n in zip(groups, seasonal["n"])
            ], fontsize=9)
            ax.set_xlim(.5, 3.5)
            ax.tick_params(axis="x", length=0, pad=5)
            ax.tick_params(axis="y", labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFDFDF", linewidth=.55)
            ax.spines[["top", "right"]].set_visible(False)

    fig.text(
        .092, .136,
        "C 为该季节的气象类别编号，编号下方标出该类站点日记录数。同一污染物在四季采用相同纵轴刻度。",
        fontsize=10, va="top",
    )
    fig.text(
        .092, .105,
        "箱体跨第25至75百分位，中线为中位数，须端为第5和95百分位。须外点未单独显示，统计纳入全部记录。",
        fontsize=10, va="top",
    )
    fig.text(
        .092, .074,
        "纵轴沿用原表数值。两种污染物的单位和统计时段待确认。",
        fontsize=10, va="top",
    )
    return fig
