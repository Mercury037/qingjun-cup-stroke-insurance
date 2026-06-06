# -*- coding: utf-8 -*-
"""
group_selected_beta_gpd_only_holm_v3.py

按最终人工选择结果，只保留 6 组各自指定的分段模型：

1. F 30-45, d=2000, small: scaled Beta, tail: raw GPD excess X-d
2. F 45-60, d=1500, small: scaled Beta, tail: raw GPD excess X-d
3. F 60+,   d=1500, small: scaled Beta, tail: raw GPD excess X-d
4. M 30-45, d=1000, small: scaled Beta, tail: raw GPD excess X-d
5. M 45-60, d=1000, small: scaled Beta, tail: raw GPD excess X-d
6. M 60+,   d=2000, small: scaled Beta, tail: loglog transformed GPD excess

输出内容严格精简为：
- 6 个组别文件夹；
- 每个组别文件夹内 4 张图：
  1) 01_hist_log_payment.png
  2) 02_qq_tail_selected_gpd.png
  3) 03_qq_small_scaled_beta.png
  4) 04_qq_overall_piecewise_selected_model.png          # 双 log 坐标
- 每个组别文件夹内 1 个模型参数文件：selected_model_params.csv
- 总输出目录下 1 个汇总模型参数表：selected_model_params_summary.csv
- 总输出目录下 1 个两两 KS 检验表：pairwise_ks_tests_6_groups.csv，含 Holm 多重比较校正

默认输入文件需和脚本放在同一目录下：
    理赔金额data.xlsx
如文件名或列名不同，改“0. 基本设置”即可。
"""

from pathlib import Path
import argparse
import itertools
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize


# ============================================================
# 0. 基本设置
# ============================================================
INPUT_FILE = Path("理赔金额data.xlsx")
SHEET_NAME = 0
OUTPUT_DIR = Path("./group_selected_beta_gpd_only")

PAYMENT_COL = "payment_180total"
GENDER_COL = "gender"
AGE_GROUP_COL = "年龄分类"
AGE_COL_FOR_FALLBACK = "inpatient_age"

GENDER_ORDER = ["F", "M"]
AGE_GROUP_ORDER = ["30-45", "45-60", "60+"]

# 最终人工选择的 6 组模型。tail_model 只允许："gpd" 或 "loglog_gpd"。
SELECTED_CONFIG = {
    "F_30-45": {"gender": "F", "age_group": "30-45", "d": 2000.0, "small_model": "scaled_beta", "tail_model": "gpd"},
    "F_45-60": {"gender": "F", "age_group": "45-60", "d": 1500.0, "small_model": "scaled_beta", "tail_model": "gpd"},
    "F_60+":   {"gender": "F", "age_group": "60+",   "d": 1500.0, "small_model": "scaled_beta", "tail_model": "gpd"},
    "M_30-45": {"gender": "M", "age_group": "30-45", "d": 1000.0, "small_model": "scaled_beta", "tail_model": "gpd"},
    "M_45-60": {"gender": "M", "age_group": "45-60", "d": 1000.0, "small_model": "scaled_beta", "tail_model": "gpd"},
    "M_60+":   {"gender": "M", "age_group": "60+",   "d": 2000.0, "small_model": "scaled_beta", "tail_model": "loglog_gpd"},
}

EPS = 1e-10
MIN_N_SEGMENT = 10
RANDOM_SEED = 123

plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. 通用工具函数
# ============================================================
def safe_filename(s: object) -> str:
    s = str(s).strip().replace("+", "plus")
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", s)
    return s.strip("_")


def qq_probs(n: int) -> np.ndarray:
    return (np.arange(1, n + 1) - 0.5) / n


def ks_statistic(data, cdf_func) -> float:
    data = np.sort(np.asarray(data, dtype=float))
    data = data[np.isfinite(data)]
    n = len(data)
    if n == 0:
        return np.nan
    F = np.asarray(cdf_func(data), dtype=float)
    F = np.clip(F, 0, 1)
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - F)
    d_minus = np.max(F - (i - 1) / n)
    return float(max(d_plus, d_minus))


def save_empty_plot(save_path: Path, title: str, message: str):
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def save_qq_plot(sample, q_theory, title, xlabel, ylabel, save_path, log_axis=False):
    sample_sorted = np.sort(np.asarray(sample, dtype=float))
    q_theory = np.asarray(q_theory, dtype=float)

    if len(sample_sorted) != len(q_theory) or len(sample_sorted) == 0:
        save_empty_plot(save_path, title, "No valid QQ data")
        return

    finite = np.isfinite(sample_sorted) & np.isfinite(q_theory)
    sample_sorted = sample_sorted[finite]
    q_theory = q_theory[finite]

    if log_axis:
        positive = (sample_sorted > 0) & (q_theory > 0)
        sample_sorted = sample_sorted[positive]
        q_theory = q_theory[positive]

    if len(sample_sorted) == 0:
        save_empty_plot(save_path, title, "No valid positive QQ data")
        return

    fig, ax = plt.subplots(figsize=(6.7, 6.2))
    ax.scatter(q_theory, sample_sorted, s=10, alpha=0.65, rasterized=True)

    low = np.nanmin([np.nanmin(q_theory), np.nanmin(sample_sorted)])
    high = np.nanmax([np.nanmax(q_theory), np.nanmax(sample_sorted)])
    ax.plot([low, high], [low, high], linestyle="--", linewidth=1.2)

    if log_axis:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def save_log_payment_hist(x, group_label, save_path, bins=70):
    x = np.asarray(x, dtype=float)
    y = np.log(x[np.isfinite(x) & (x > 0)])
    if len(y) == 0:
        save_empty_plot(save_path, f"Histogram of log(payment): {group_label}", "No positive payment data")
        return

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.hist(y, bins=bins, density=True, alpha=0.70, edgecolor="black")
    ax.set_xlabel("log(payment)")
    ax.set_ylabel("Density")
    ax.set_title(f"Histogram of log(payment): {group_label}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


# ============================================================
# 2. 数据读取与分组
# ============================================================
def make_age_group(age):
    if pd.isna(age):
        return np.nan
    age = float(age)
    if 30 <= age < 45:
        return "30-45"
    if 45 <= age < 60:
        return "45-60"
    if age >= 60:
        return "60+"
    return np.nan


def normalize_age_group_value(v):
    s = str(v).strip()
    s = s.replace("—", "-").replace("–", "-").replace("~", "-").replace("至", "-")
    # 容错：用户口头写成 45=60 时，也归到 45-60。
    if s in {"45=60", "45_60", "45 60"}:
        return "45-60"
    if s in {"30=45", "30_45", "30 45"}:
        return "30-45"
    if s in {"60plus", "60以上", "60及以上", "60岁以上", "60+"}:
        return "60+"
    return s


def read_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=SHEET_NAME)

    required = [PAYMENT_COL, GENDER_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"输入表缺少必要列: {missing}\n当前列名: {list(df.columns)}")

    if AGE_GROUP_COL not in df.columns:
        if AGE_COL_FOR_FALLBACK not in df.columns:
            raise ValueError(
                f"输入表既没有 {AGE_GROUP_COL!r}，也没有备用年龄列 {AGE_COL_FOR_FALLBACK!r}。\n"
                f"当前列名: {list(df.columns)}"
            )
        df[AGE_GROUP_COL] = df[AGE_COL_FOR_FALLBACK].apply(make_age_group)

    out = df.copy()
    out[PAYMENT_COL] = pd.to_numeric(out[PAYMENT_COL], errors="coerce")
    out[GENDER_COL] = out[GENDER_COL].astype(str).str.strip().str.upper()
    out[AGE_GROUP_COL] = out[AGE_GROUP_COL].apply(normalize_age_group_value)

    out = out[out[PAYMENT_COL].notna()]
    out = out[out[PAYMENT_COL] > 0]
    out = out[out[GENDER_COL].isin(GENDER_ORDER)]
    out = out[out[AGE_GROUP_COL].isin(AGE_GROUP_ORDER)]
    return out


def build_groups(df: pd.DataFrame) -> dict:
    groups = {}
    for label, cfg in SELECTED_CONFIG.items():
        mask = (df[GENDER_COL] == cfg["gender"]) & (df[AGE_GROUP_COL] == cfg["age_group"])
        x = df.loc[mask, PAYMENT_COL].dropna().astype(float).to_numpy()
        x = np.sort(x[np.isfinite(x) & (x > 0)])
        groups[label] = {
            "gender": cfg["gender"],
            "age_group": cfg["age_group"],
            "d": float(cfg["d"]),
            "small_model": cfg["small_model"],
            "tail_model": cfg["tail_model"],
            "x": x,
        }
    return groups


# ============================================================
# 3. 两两 KS 检验 + Holm 多重比较校正
# ============================================================
def holm_adjust_pvalues(p_values) -> np.ndarray:
    """
    Holm-Bonferroni step-down adjusted p-values.

    返回值与输入同长度；NaN 会保持为 NaN。
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    idx = np.where(valid)[0]
    m = len(idx)
    if m == 0:
        return adjusted

    order = idx[np.argsort(p_values[idx])]
    sorted_p = p_values[order]
    sorted_adj = np.empty(m, dtype=float)

    running_max = 0.0
    for rank, pval in enumerate(sorted_p):
        # rank 从 0 开始，对应 Holm 系数 m-rank。
        raw_adj = (m - rank) * pval
        running_max = max(running_max, raw_adj)
        sorted_adj[rank] = min(running_max, 1.0)

    adjusted[order] = sorted_adj
    return adjusted


def run_pairwise_ks(groups: dict, output_dir: Path) -> pd.DataFrame:
    rows = []
    for g1, g2 in itertools.combinations(groups.keys(), 2):
        x1 = groups[g1]["x"]
        x2 = groups[g2]["x"]
        if len(x1) < 2 or len(x2) < 2:
            rows.append({
                "group_1": g1,
                "group_2": g2,
                "n_1": len(x1),
                "n_2": len(x2),
                "ks_statistic": np.nan,
                "p_value_raw": np.nan,
                "reject_5pct_raw": False,
                "conclusion_raw": "样本量不足，未检验",
            })
            continue

        res = stats.ks_2samp(x1, x2, alternative="two-sided", method="asymp")
        reject_raw = bool(res.pvalue < 0.05)
        rows.append({
            "group_1": g1,
            "group_2": g2,
            "n_1": len(x1),
            "n_2": len(x2),
            "ks_statistic": float(res.statistic),
            "p_value_raw": float(res.pvalue),
            "reject_5pct_raw": reject_raw,
            "conclusion_raw": "原始 p<0.05，可认为两组经验分布有显著差异" if reject_raw else "原始 p>=0.05，未能拒绝同分布",
        })

    ks_df = pd.DataFrame(rows)
    ks_df["n_tests"] = int(ks_df["p_value_raw"].notna().sum())
    ks_df["p_value_holm"] = holm_adjust_pvalues(ks_df["p_value_raw"].to_numpy())
    ks_df["reject_5pct_holm"] = ks_df["p_value_holm"] < 0.05
    ks_df["conclusion_holm"] = np.where(
        ks_df["p_value_holm"].isna(),
        "样本量不足，未检验",
        np.where(
            ks_df["reject_5pct_holm"],
            "Holm 校正后 p<0.05，可认为两组经验分布有显著差异",
            "Holm 校正后 p>=0.05，未能拒绝同分布",
        ),
    )

    # 为兼容旧代码，也保留 p_value / reject_5pct 两列，但它们现在代表 Holm 校正后的结论。
    ks_df["p_value"] = ks_df["p_value_holm"]
    ks_df["reject_5pct"] = ks_df["reject_5pct_holm"]

    ordered_cols = [
        "group_1", "group_2", "n_1", "n_2", "ks_statistic",
        "p_value_raw", "reject_5pct_raw",
        "p_value_holm", "reject_5pct_holm", "n_tests",
        "conclusion_raw", "conclusion_holm",
        "p_value", "reject_5pct",
    ]
    ks_df = ks_df[ordered_cols]
    ks_df.to_csv(output_dir / "pairwise_ks_tests_6_groups.csv", index=False, encoding="utf-8-sig")
    return ks_df


# ============================================================
# 4. 小额段 scaled Beta：X <= d, U=X/d ~ Beta(alpha,beta)
# ============================================================
def fit_beta_scaled_0_d(x_small, d):
    x_small = np.asarray(x_small, dtype=float)
    x_small = x_small[np.isfinite(x_small) & (x_small > 0) & (x_small <= d)]
    if d <= 0:
        raise ValueError("d 必须大于 0，才能拟合 scaled Beta。")
    if len(x_small) < MIN_N_SEGMENT:
        raise ValueError(f"小额段样本量不足，n_small={len(x_small)}")

    u = np.clip(x_small / d, EPS, 1 - EPS)
    m = float(np.mean(u))
    v = float(np.var(u, ddof=1)) if len(u) > 1 else 0.0
    if v <= 0 or not np.isfinite(v):
        a0, b0 = 1.0, 1.0
    else:
        common = m * (1 - m) / v - 1
        if common <= 0 or not np.isfinite(common):
            a0, b0 = 1.0, 1.0
        else:
            a0 = max(m * common, 1e-3)
            b0 = max((1 - m) * common, 1e-3)

    def nll(theta):
        a = np.exp(theta[0])
        b = np.exp(theta[1])
        val = -np.sum(stats.beta.logpdf(u, a, b))
        return val if np.isfinite(val) else np.inf

    try:
        res = minimize(
            nll,
            x0=np.log([a0, b0]),
            method="L-BFGS-B",
            bounds=[(np.log(1e-4), np.log(1e4)), (np.log(1e-4), np.log(1e4))],
            options={"maxiter": 300},
        )
        if res.success and np.isfinite(res.fun):
            a, b = np.exp(res.x)
            success = True
        else:
            a, b = a0, b0
            success = False
    except Exception:
        a, b = a0, b0
        success = False

    return {"alpha": float(a), "beta": float(b), "d": float(d), "success": bool(success)}


def beta_cdf_x(x_value, params):
    x_value = np.asarray(x_value, dtype=float)
    d = params["d"]
    u = x_value / d
    out = np.zeros_like(u, dtype=float)
    out[x_value >= d] = 1.0
    mask = (x_value > 0) & (x_value < d)
    out[mask] = stats.beta.cdf(np.clip(u[mask], EPS, 1 - EPS), params["alpha"], params["beta"])
    return np.clip(out, 0, 1)


def beta_ppf_x(p, params):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return params["d"] * stats.beta.ppf(p, params["alpha"], params["beta"])


# ============================================================
# 5. GPD 尾部拟合
# ============================================================
def fit_gpd_positive_excess(excess):
    excess = np.asarray(excess, dtype=float)
    excess = excess[np.isfinite(excess) & (excess > 0)]
    if len(excess) < MIN_N_SEGMENT:
        raise ValueError(f"excess 样本量不足，n={len(excess)}")

    mean_excess = max(float(np.mean(excess)), EPS)
    max_excess = max(float(np.max(excess)), EPS)

    def nll(theta):
        xi = theta[0]
        scale = np.exp(theta[1])
        z = 1.0 + xi * excess / scale
        if scale <= 0 or np.any(z <= 0) or not np.all(np.isfinite(z)):
            return np.inf
        if abs(xi) < 1e-6:
            ll = -len(excess) * np.log(scale) - np.sum(excess) / scale
        else:
            ll = -len(excess) * np.log(scale) - (1.0 / xi + 1.0) * np.sum(np.log(z))
        val = -ll
        return val if np.isfinite(val) else np.inf

    best = None
    for xi0 in [-0.10, 0.0, 0.20, 0.50, 1.00]:
        scale0 = max(mean_excess * max(1.0 - xi0, 0.2), EPS)
        try:
            res = minimize(
                nll,
                x0=np.array([xi0, np.log(scale0)]),
                method="L-BFGS-B",
                bounds=[(-0.49, 5.0), (np.log(EPS), np.log(max_excess * 100.0 + mean_excess))],
                options={"maxiter": 300, "ftol": 1e-8},
            )
            if res.success and np.isfinite(res.fun):
                if best is None or res.fun < best.fun:
                    best = res
        except Exception:
            continue

    if best is None:
        return {"shape_xi": 0.0, "loc": 0.0, "scale": mean_excess, "success": False}

    return {
        "shape_xi": float(best.x[0]),
        "loc": 0.0,
        "scale": float(np.exp(best.x[1])),
        "success": True,
    }


def fit_tail_gpd_raw(x_tail, d):
    excess = x_tail - d
    params = fit_gpd_positive_excess(excess)
    params.update({
        "tail_model": "gpd",
        "transform": "raw_x_minus_d",
        "d": float(d),
        "threshold": float(d),
        "lower": 0.0,
    })
    return params


def cdf_tail_gpd_raw(x_value, params):
    x_value = np.asarray(x_value, dtype=float)
    d = params["d"]
    excess = x_value - d
    out = np.zeros_like(x_value, dtype=float)
    mask = excess > 0
    out[mask] = stats.genpareto.cdf(excess[mask], c=params["shape_xi"], loc=0, scale=params["scale"])
    return np.clip(out, 0, 1)


def ppf_tail_gpd_raw(p, params):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    q_excess = stats.genpareto.ppf(p, c=params["shape_xi"], loc=0, scale=params["scale"])
    return params["d"] + q_excess


def fit_tail_gpd_loglog(x_tail, d):
    if d <= 1:
        raise ValueError("loglog GPD 要求 d>1。")
    x_tail = np.asarray(x_tail, dtype=float)
    x_tail = x_tail[np.isfinite(x_tail) & (x_tail > d)]
    y = np.log(np.log(x_tail))
    lower = float(np.log(np.log(d)))
    excess = y - lower
    params = fit_gpd_positive_excess(excess)
    params.update({
        "tail_model": "loglog_gpd",
        "transform": "loglog_x_minus_loglog_d",
        "d": float(d),
        "threshold": float(d),
        "lower": lower,
    })
    return params


def cdf_tail_gpd_loglog(x_value, params):
    x_value = np.asarray(x_value, dtype=float)
    out = np.zeros_like(x_value, dtype=float)
    mask = x_value > params["d"]
    if np.any(mask):
        y = np.log(np.log(x_value[mask]))
        excess = y - params["lower"]
        out[mask] = stats.genpareto.cdf(excess, c=params["shape_xi"], loc=0, scale=params["scale"])
    return np.clip(out, 0, 1)


def ppf_tail_gpd_loglog(p, params):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    q_excess = stats.genpareto.ppf(p, c=params["shape_xi"], loc=0, scale=params["scale"])
    y = params["lower"] + q_excess
    # 防止 exp(exp(y)) 数值溢出。
    y = np.minimum(y, np.log(np.log(np.finfo(float).max)) - 1e-6)
    return np.exp(np.exp(y))


def fit_selected_tail_model(x_tail, d, tail_model):
    if tail_model == "gpd":
        return fit_tail_gpd_raw(x_tail, d)
    if tail_model == "loglog_gpd":
        return fit_tail_gpd_loglog(x_tail, d)
    raise ValueError(f"未知 tail_model: {tail_model}")


def tail_cdf_x(x_value, params):
    if params["tail_model"] == "gpd":
        return cdf_tail_gpd_raw(x_value, params)
    if params["tail_model"] == "loglog_gpd":
        return cdf_tail_gpd_loglog(x_value, params)
    raise ValueError(f"未知 tail_model: {params['tail_model']}")


def tail_ppf_x(p, params):
    if params["tail_model"] == "gpd":
        return ppf_tail_gpd_raw(p, params)
    if params["tail_model"] == "loglog_gpd":
        return ppf_tail_gpd_loglog(p, params)
    raise ValueError(f"未知 tail_model: {params['tail_model']}")


# ============================================================
# 6. 分段整体分布：Beta + selected GPD tail
# ============================================================
def piecewise_cdf_x(x_value, d, p_small, beta_params, tail_params):
    x_value = np.asarray(x_value, dtype=float)
    out = np.zeros_like(x_value, dtype=float)

    mask_left = x_value <= d
    mask_right = x_value > d

    out[mask_left] = p_small * beta_cdf_x(x_value[mask_left], beta_params)
    out[mask_right] = p_small + (1 - p_small) * tail_cdf_x(x_value[mask_right], tail_params)
    return np.clip(out, 0, 1)


def piecewise_ppf_x(p, d, p_small, beta_params, tail_params):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    out = np.zeros_like(p, dtype=float)

    mask_left = p <= p_small
    mask_right = p > p_small

    if np.any(mask_left):
        pp = p[mask_left] / max(p_small, EPS)
        out[mask_left] = beta_ppf_x(pp, beta_params)
    if np.any(mask_right):
        pp = (p[mask_right] - p_small) / max(1 - p_small, EPS)
        out[mask_right] = tail_ppf_x(pp, tail_params)
    return out


# ============================================================
# 7. 作图
# ============================================================
def save_tail_selected_gpd_qq(x_tail, d, tail_params, group_label, save_path):
    x_tail = np.sort(np.asarray(x_tail, dtype=float))
    x_tail = x_tail[np.isfinite(x_tail) & (x_tail > d)]
    if len(x_tail) == 0:
        save_empty_plot(save_path, f"Tail QQ: {group_label}", "No tail data")
        return np.nan

    probs = qq_probs(len(x_tail))
    q = tail_ppf_x(probs, tail_params)
    D_tail = ks_statistic(x_tail, lambda z: tail_cdf_x(z, tail_params))

    if tail_params["tail_model"] == "gpd":
        title_tail = f"QQ: X-d, X>d vs GPD\n{group_label}, d={int(d)}, KS={D_tail:.4f}"
        xlabel = "Theoretical quantiles: d + GPD excess"
    else:
        title_tail = f"QQ: loglog(X)-loglog(d), X>d vs GPD\n{group_label}, d={int(d)}, KS={D_tail:.4f}"
        xlabel = "Theoretical quantiles: inverse loglog GPD excess"

    save_qq_plot(
        sample=x_tail,
        q_theory=q,
        title=title_tail,
        xlabel=xlabel,
        ylabel="Ordered observed payment, X>d",
        save_path=save_path,
        log_axis=True,
    )
    return D_tail


def save_small_beta_qq(x_small, d, beta_params, group_label, save_path):
    x_small = np.sort(np.asarray(x_small, dtype=float))
    x_small = x_small[np.isfinite(x_small) & (x_small > 0) & (x_small <= d)]
    if len(x_small) == 0:
        save_empty_plot(save_path, f"Small QQ: {group_label}", "No small-segment data")
        return np.nan

    probs = qq_probs(len(x_small))
    q = beta_ppf_x(probs, beta_params)
    D_beta = ks_statistic(x_small, lambda z: beta_cdf_x(z, beta_params))
    save_qq_plot(
        sample=x_small,
        q_theory=q,
        title=f"QQ: X<=d vs scaled Beta\n{group_label}, d={int(d)}, KS={D_beta:.4f}",
        xlabel="Theoretical quantiles: d × Beta(alpha, beta)",
        ylabel="Ordered observed payment, X<=d",
        save_path=save_path,
        log_axis=False,
    )
    return D_beta


def save_overall_piecewise_qq(x_all, d, p_small, beta_params, tail_params, group_label, save_path, log_axis=True):
    x_sorted = np.sort(np.asarray(x_all, dtype=float))
    x_sorted = x_sorted[np.isfinite(x_sorted) & (x_sorted > 0)]
    if len(x_sorted) == 0:
        save_empty_plot(save_path, f"Overall QQ: {group_label}", "No positive data")
        return np.nan

    probs = qq_probs(len(x_sorted))
    q = piecewise_ppf_x(probs, d=d, p_small=p_small, beta_params=beta_params, tail_params=tail_params)
    D_overall = ks_statistic(x_sorted, lambda z: piecewise_cdf_x(z, d=d, p_small=p_small, beta_params=beta_params, tail_params=tail_params))

    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    finite = np.isfinite(q) & np.isfinite(x_sorted) & (q > 0) & (x_sorted > 0)
    if finite.sum() == 0:
        plt.close(fig)
        save_empty_plot(save_path, f"Overall QQ: {group_label}", "No valid QQ data")
        return D_overall

    ax.scatter(q[finite], x_sorted[finite], s=8, alpha=0.50, rasterized=True, label="Selected piecewise model")
    low = np.nanmin([np.nanmin(q[finite]), np.nanmin(x_sorted[finite])])
    high = np.nanmax([np.nanmax(q[finite]), np.nanmax(x_sorted[finite])])
    ax.plot([low, high], [low, high], linestyle="--", linewidth=1.2)
    if log_axis:
        ax.set_xscale("log")
        ax.set_yscale("log")
        coord_note = "log-log scale"
    else:
        coord_note = "ordinary scale, no log"
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Ordered observed payment")
    ax.set_title(f"Overall QQ: scaled Beta + selected GPD ({coord_note})\n{group_label}, d={int(d)}, KS={D_overall:.4f}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return D_overall


# ============================================================
# 8. 单组拟合与输出
# ============================================================
def fit_one_selected_group(group_label: str, info: dict, output_dir: Path) -> dict:
    group_dir = output_dir / safe_filename(group_label)
    group_dir.mkdir(parents=True, exist_ok=True)

    x = np.sort(np.asarray(info["x"], dtype=float))
    x = x[np.isfinite(x) & (x > 0)]
    d = float(info["d"])
    tail_model = info["tail_model"]

    hist_path = group_dir / "01_hist_log_payment.png"
    tail_qq_path = group_dir / "02_qq_tail_selected_gpd.png"
    beta_qq_path = group_dir / "03_qq_small_scaled_beta.png"
    overall_qq_path = group_dir / "04_qq_overall_piecewise_selected_model.png"
    # 清理旧版本可能残留的第 5 张普通坐标 QQ 图，保证本版每组只保留 4 张图。
    stale_no_log_path = group_dir / "05_qq_overall_piecewise_selected_model_no_log.png"
    if stale_no_log_path.exists():
        stale_no_log_path.unlink()
    param_path = group_dir / "selected_model_params.csv"

    save_log_payment_hist(x, group_label, hist_path)

    x_small = x[x <= d]
    x_tail = x[x > d]
    p_small = float(len(x_small) / len(x)) if len(x) > 0 else np.nan

    row = {
        "group": group_label,
        "gender": info["gender"],
        "age_group": info["age_group"],
        "deductible_d": d,
        "small_model": "scaled_beta",
        "tail_model": tail_model,
        "n_total": int(len(x)),
        "n_small_X_le_d": int(len(x_small)),
        "n_tail_X_gt_d": int(len(x_tail)),
        "p_small": p_small,
        "status": "ok",
        "reason": "",
        "beta_alpha": np.nan,
        "beta_beta": np.nan,
        "beta_d": d,
        "beta_success": np.nan,
        "beta_ks": np.nan,
        "gpd_shape_xi": np.nan,
        "gpd_loc": 0.0,
        "gpd_scale": np.nan,
        "gpd_transform": np.nan,
        "gpd_threshold": d,
        "gpd_lower": np.nan,
        "gpd_success": np.nan,
        "tail_ks": np.nan,
        "overall_ks": np.nan,
    }

    try:
        if len(x) < MIN_N_SEGMENT:
            raise ValueError(f"总样本量不足，n_total={len(x)}")
        if len(x_small) < MIN_N_SEGMENT:
            raise ValueError(f"小额段样本量不足，n_small={len(x_small)}")
        if len(x_tail) < MIN_N_SEGMENT:
            raise ValueError(f"尾部样本量不足，n_tail={len(x_tail)}")

        beta_params = fit_beta_scaled_0_d(x_small, d)
        tail_params = fit_selected_tail_model(x_tail, d, tail_model)

        beta_ks = save_small_beta_qq(x_small, d, beta_params, group_label, beta_qq_path)
        tail_ks = save_tail_selected_gpd_qq(x_tail, d, tail_params, group_label, tail_qq_path)
        overall_ks = save_overall_piecewise_qq(
            x, d, p_small, beta_params, tail_params, group_label, overall_qq_path, log_axis=True
        )
        row.update({
            "beta_alpha": beta_params["alpha"],
            "beta_beta": beta_params["beta"],
            "beta_d": beta_params["d"],
            "beta_success": beta_params["success"],
            "beta_ks": beta_ks,
            "gpd_shape_xi": tail_params["shape_xi"],
            "gpd_loc": tail_params["loc"],
            "gpd_scale": tail_params["scale"],
            "gpd_transform": tail_params["transform"],
            "gpd_threshold": tail_params["threshold"],
            "gpd_lower": tail_params["lower"],
            "gpd_success": tail_params["success"],
            "tail_ks": tail_ks,
            "overall_ks": overall_ks,
        })
    except Exception as e:
        row["status"] = "skip_or_failed"
        row["reason"] = str(e)
        # 即使失败，也保证 4 张图存在，避免输出结构缺项。
        if not beta_qq_path.exists():
            save_empty_plot(beta_qq_path, f"Small QQ: {group_label}", str(e))
        if not tail_qq_path.exists():
            save_empty_plot(tail_qq_path, f"Tail QQ: {group_label}", str(e))
        if not overall_qq_path.exists():
            save_empty_plot(overall_qq_path, f"Overall QQ: {group_label}", str(e))

    pd.DataFrame([row]).to_csv(param_path, index=False, encoding="utf-8-sig")
    return row


# ============================================================
# 9. 主程序
# ============================================================
def main(input_file=None, output_dir=None):
    input_path = Path(input_file) if input_file is not None else INPUT_FILE
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("===== 读取数据 =====", flush=True)
    print(f"输入文件: {input_path.resolve()}", flush=True)
    print(f"输出目录: {out_dir.resolve()}", flush=True)

    df = read_and_clean_data(input_path)
    groups = build_groups(df)

    print("\n===== 两两 KS 检验 =====", flush=True)
    ks_df = run_pairwise_ks(groups, out_dir)
    print(
        ks_df[["group_1", "group_2", "n_1", "n_2", "ks_statistic", "p_value_raw", "p_value_holm", "reject_5pct_holm"]].to_string(index=False),
        flush=True,
    )

    if ks_df["reject_5pct_holm"].all():
        print("\n结论：15 个两两 KS 检验经 Holm 校正后，均在 5% 水平下拒绝同分布，可作为六组分布互不相同的经验依据。", flush=True)
    else:
        not_reject = ks_df.loc[~ks_df["reject_5pct_holm"], ["group_1", "group_2", "p_value_raw", "p_value_holm"]]
        print("\n注意：并非所有组对在 Holm 校正后都能于 5% 水平下拒绝同分布。未拒绝的组对如下：", flush=True)
        print(not_reject.to_string(index=False), flush=True)

    print("\n===== 按最终选择模型拟合 6 组 =====", flush=True)
    summary_rows = []
    for label, info in groups.items():
        print(
            f"--- {label}: n={len(info['x'])}, d={int(info['d'])}, "
            f"small=scaled_beta, tail={info['tail_model']} ---",
            flush=True,
        )
        row = fit_one_selected_group(label, info, out_dir)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "selected_model_params_summary.csv", index=False, encoding="utf-8-sig")

    print("\n===== 已保存结果 =====", flush=True)
    print(f"总输出目录: {out_dir.resolve()}", flush=True)
    print("1. pairwise_ks_tests_6_groups.csv，含 raw p-value 和 Holm 校正 p-value", flush=True)
    print("2. selected_model_params_summary.csv", flush=True)
    print("3. 6 个组别文件夹，每个文件夹包含 4 张图 + selected_model_params.csv", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="只保留最终人工选择的 6 组 Beta + GPD 分段模型。")
    parser.add_argument("--input-file", default=None, help="输入 Excel 路径。默认使用脚本中的 INPUT_FILE。")
    parser.add_argument("--output-dir", default=None, help="输出目录。默认使用脚本中的 OUTPUT_DIR。")
    return parser.parse_args()


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    args = parse_args()
    main(input_file=args.input_file, output_dir=args.output_dir)
