# -*- coding: utf-8 -*-
"""
06_evaluate_models.py

读取 frequency、Poisson GLM、Poisson NN、Cox、Cox-NN 在测试集上的预测结果，
计算 Markov 转移矩阵场景下的统一评价指标。

保留指标：
    1. Poisson NLL
    2. Poisson deviance
    3. 分组 rate RMSE / MAE
    4. 总体 O/E
    5. 暴露窗口内 Brier / Logloss
    6. sampled weighted Harrell C-index
    7. censoring-naive time-dependent Brier(t)
    8. censoring-naive integrated Brier score, IBS

默认输入：
    predictions_frequency_test.csv
    predictions_glm_test.csv
    predictions_nn_test.csv
    predictions_cox_test.csv
    predictions_cox_nn_test.csv

默认输出：
    model_comparison_metrics.csv
    model_comparison_group_table.csv
    model_comparison_survival_brier_by_time.csv

以及 age30_80 子集对应文件。
"""

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


GROUP_COLS = ["性别", "age_range", "duration_year"]

PRED_FILES = {
    "frequency": "predictions_frequency_test.csv",
    "poisson_glm": "predictions_glm_test.csv",
    "poisson_nn": "predictions_nn_test.csv",
    "cox": "predictions_cox_test.csv",
    "cox_nn": "predictions_cox_nn_test.csv",
}

EPS = 1e-12


def _safe_numeric(s, default=None):
    """Convert a Series-like object to numeric. If s is None, return default."""
    if s is None:
        return default
    return pd.to_numeric(s, errors="coerce")


def _clip_prob(x):
    return np.clip(x, EPS, 1.0 - EPS)


def parse_times(times_str: str) -> List[float]:
    times = []
    for item in times_str.split(","):
        item = item.strip()
        if not item:
            continue
        val = float(item)
        if val <= 0:
            raise ValueError("评价时点必须为正数。")
        times.append(val)

    if not times:
        raise ValueError("至少需要一个评价时点。")

    return sorted(set(times))


def infer_age_left(df: pd.DataFrame) -> pd.Series:
    """
    尽量推断评价子集使用的年龄变量。

    优先级：
        1. age_left
        2. age_mid
        3. age_range 可转为数值时使用 age_range
        4. 否则返回 NaN
    """
    if "age_left" in df.columns:
        return _safe_numeric(df["age_left"])

    if "age_mid" in df.columns:
        return _safe_numeric(df["age_mid"])

    if "age_range" in df.columns:
        return _safe_numeric(df["age_range"])

    return pd.Series(np.nan, index=df.index)


def read_prediction(
    output_dir: Path,
    model_name: str,
    full_year_exposure: float = 1.0,
) -> pd.DataFrame:
    path = output_dir / PRED_FILES[model_name]
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}。请先运行对应模型脚本。")

    df = pd.read_csv(path)

    required = ["lambda_hat", "exposure", "claim_count"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少必要列：{missing}")

    df["lambda_hat"] = _safe_numeric(df["lambda_hat"]).clip(lower=EPS)
    df["exposure"] = _safe_numeric(df["exposure"]).fillna(0.0).clip(lower=0.0)
    df["claim_count"] = _safe_numeric(df["claim_count"]).fillna(0.0).clip(lower=0.0)
    df["event"] = (df["claim_count"] > 0).astype(int)

    if "sample_weight" not in df.columns:
        df["sample_weight"] = 1.0
    df["sample_weight"] = _safe_numeric(df["sample_weight"]).fillna(1.0).clip(lower=0.0)

    if "policy_count" not in df.columns:
        df["policy_count"] = 1.0
    df["policy_count"] = _safe_numeric(df["policy_count"]).fillna(0.0)

    df["age_left"] = infer_age_left(df)

    # 暴露窗口内累计 hazard 与事件概率。
    # 对于 person-period 行，mu_hat 表示该观察片段内的预测事件数。
    df["mu_hat"] = (df["exposure"] * df["lambda_hat"]).clip(lower=EPS)
    df["p_hat"] = _clip_prob(1.0 - np.exp(-df["mu_hat"]))

    # 补齐加权列，避免不同模型脚本输出格式略有不同导致评价脚本报错。
    if "weighted_exposure" not in df.columns:
        df["weighted_exposure"] = df["sample_weight"] * df["exposure"]
    else:
        df["weighted_exposure"] = _safe_numeric(df["weighted_exposure"]).fillna(0.0)

    if "weighted_claim_count" not in df.columns:
        df["weighted_claim_count"] = df["sample_weight"] * df["claim_count"]
    else:
        df["weighted_claim_count"] = _safe_numeric(df["weighted_claim_count"]).fillna(0.0)

    # 为了各模型口径一致，这里统一按照当前 mu_hat 重新计算 weighted_mu_hat。
    df["weighted_mu_hat"] = df["sample_weight"] * df["mu_hat"]

    return df


# ---------------------------------------------------------------------
# 暴露窗口内 likelihood / rate 评价
# ---------------------------------------------------------------------

def poisson_nll(df: pd.DataFrame) -> float:
    y = df["claim_count"].to_numpy(dtype=float)
    mu = df["mu_hat"].to_numpy(dtype=float)
    w = df["sample_weight"].to_numpy(dtype=float)
    return float(np.sum(w * (mu - y * np.log(mu))))


def poisson_deviance(df: pd.DataFrame) -> float:
    y = df["claim_count"].to_numpy(dtype=float)
    mu = df["mu_hat"].to_numpy(dtype=float)
    w = df["sample_weight"].to_numpy(dtype=float)

    term = np.zeros_like(y, dtype=float)
    positive = y > 0
    term[positive] = y[positive] * np.log(y[positive] / mu[positive]) - (
        y[positive] - mu[positive]
    )
    term[~positive] = mu[~positive]

    return float(2.0 * np.sum(w * term))


def brier_score_exposure(df: pd.DataFrame) -> float:
    y = df["event"].to_numpy(dtype=float)
    p = df["p_hat"].to_numpy(dtype=float)
    w = df["sample_weight"].to_numpy(dtype=float)

    denom = np.sum(w)
    if denom <= 0:
        return np.nan

    return float(np.sum(w * (y - p) ** 2) / denom)


def binary_logloss_exposure(df: pd.DataFrame) -> float:
    y = df["event"].to_numpy(dtype=float)
    p = _clip_prob(df["p_hat"].to_numpy(dtype=float))
    w = df["sample_weight"].to_numpy(dtype=float)

    denom = np.sum(w)
    if denom <= 0:
        return np.nan

    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.sum(w * ll) / denom)


def group_table(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    tab = df.groupby(GROUP_COLS, observed=False).agg(
        policy_count=("policy_count", "sum"),
        weighted_exposure=("weighted_exposure", "sum"),
        observed_claim_count=("weighted_claim_count", "sum"),
        pred_claim_count=("weighted_mu_hat", "sum"),
    ).reset_index()

    tab["observed_rate"] = (
        tab["observed_claim_count"] / tab["weighted_exposure"].replace(0, np.nan)
    )
    tab["pred_rate"] = (
        tab["pred_claim_count"] / tab["weighted_exposure"].replace(0, np.nan)
    )
    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab[f"{model_name}_pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab[f"{model_name}_pred_claim_count"] = tab["pred_claim_count"]
    tab[f"{model_name}_OE_ratio"] = (
        tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)
    )

    keep_cols = GROUP_COLS + [
        "policy_count",
        "weighted_exposure",
        "observed_claim_count",
        "observed_rate_per_10000",
        f"{model_name}_pred_claim_count",
        f"{model_name}_pred_rate_per_10000",
        f"{model_name}_OE_ratio",
    ]

    return tab[keep_cols]


def rate_errors_by_group(tab: pd.DataFrame, model_name: str) -> Tuple[float, float]:
    observed = tab["observed_rate_per_10000"].to_numpy(dtype=float)
    pred = tab[f"{model_name}_pred_rate_per_10000"].to_numpy(dtype=float)
    exposure = tab["weighted_exposure"].to_numpy(dtype=float)

    mask = (
        np.isfinite(observed)
        & np.isfinite(pred)
        & np.isfinite(exposure)
        & (exposure > 0)
    )

    if not np.any(mask):
        return np.nan, np.nan

    observed = observed[mask]
    pred = pred[mask]
    exposure = exposure[mask]

    rmse = np.sqrt(np.sum(exposure * (observed - pred) ** 2) / np.sum(exposure))
    mae = np.sum(exposure * np.abs(observed - pred)) / np.sum(exposure)

    return float(rmse), float(mae)


# ---------------------------------------------------------------------
# 生存模型友好指标
# ---------------------------------------------------------------------

def time_dependent_brier_scores(
    df: pd.DataFrame,
    times: Iterable[float],
) -> pd.DataFrame:
    """
    censoring-naive Brier(t)。

    对每个 t，只使用：
        - 已在 t 前发生事件的样本；
        - 或至少被观察到 t 的样本。

    对 t 前无事件但提前删失的样本不纳入该时点评价。
    """
    rows = []

    time = df["exposure"].to_numpy(dtype=float)
    event = df["event"].to_numpy(dtype=int)
    lam = df["lambda_hat"].to_numpy(dtype=float)
    w_all = df["sample_weight"].to_numpy(dtype=float)

    for t in times:
        event_by_t = (event == 1) & (time <= t + 1e-10)
        observed_at_t = time >= t - 1e-10
        evaluable = event_by_t | observed_at_t

        n_evaluable = int(np.sum(evaluable))
        weight_evaluable = float(np.sum(w_all[evaluable])) if n_evaluable > 0 else 0.0

        if n_evaluable == 0 or weight_evaluable <= 0:
            rows.append(
                {
                    "time": t,
                    "brier_t": np.nan,
                    "n_evaluable": n_evaluable,
                    "weight_evaluable": weight_evaluable,
                    "observed_event_prob_t": np.nan,
                    "pred_event_prob_t": np.nan,
                }
            )
            continue

        y_t = event_by_t[evaluable].astype(float)
        p_t = _clip_prob(1.0 - np.exp(-lam[evaluable] * t))
        w = w_all[evaluable]

        brier = np.sum(w * (y_t - p_t) ** 2) / np.sum(w)
        obs = np.sum(w * y_t) / np.sum(w)
        pred = np.sum(w * p_t) / np.sum(w)

        rows.append(
            {
                "time": t,
                "brier_t": float(brier),
                "n_evaluable": n_evaluable,
                "weight_evaluable": weight_evaluable,
                "observed_event_prob_t": float(obs),
                "pred_event_prob_t": float(pred),
            }
        )

    return pd.DataFrame(rows)


def integrated_brier_score(brier_by_time: pd.DataFrame) -> float:
    d = brier_by_time.dropna(subset=["time", "brier_t"]).sort_values("time")

    if d.empty:
        return np.nan

    times = d["time"].to_numpy(dtype=float)
    vals = d["brier_t"].to_numpy(dtype=float)

    if len(times) == 1:
        return float(vals[0])

    # 加入 t=0, Brier(0)=0，避免只从第一个正时点开始积分。
    if times[0] > 0:
        times = np.r_[0.0, times]
        vals = np.r_[0.0, vals]

    horizon = times[-1]
    if horizon <= 0:
        return np.nan

    return float(np.trapezoid(vals, times) / horizon)


def sampled_weighted_harrell_c_index(
    df: pd.DataFrame,
    max_n: int = 5000,
    random_state: int = 2026,
) -> float:
    """
    采样版 weighted Harrell C-index。

    risk score 使用 lambda_hat；lambda_hat 越大，预测越早发生事件。
    可比较 pair：i 发生事件且 time_i < time_j。

    由于测试集可能很大，直接 O(n^2) 会非常慢，因此默认最多抽样 max_n 行。
    """
    cols = ["exposure", "event", "lambda_hat", "sample_weight"]

    d = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    d = d[(d["exposure"] >= 0) & (d["sample_weight"] > 0)]

    if d.empty or d["event"].sum() == 0:
        return np.nan

    if len(d) > max_n:
        prob = d["sample_weight"].to_numpy(dtype=float)
        prob = prob / prob.sum()
        d = d.sample(
            n=max_n,
            replace=False,
            weights=prob,
            random_state=random_state,
        )

    time = d["exposure"].to_numpy(dtype=float)
    event = d["event"].to_numpy(dtype=int)
    risk = d["lambda_hat"].to_numpy(dtype=float)
    weight = d["sample_weight"].to_numpy(dtype=float)

    comparable_weight = 0.0
    concordant_weight = 0.0

    event_indices = np.where(event == 1)[0]

    for i in event_indices:
        mask = time > time[i]
        if not np.any(mask):
            continue

        pair_w = weight[i] * weight[mask]
        comparable_weight += float(np.sum(pair_w))
        concordant_weight += float(np.sum(pair_w * (risk[i] > risk[mask])))
        concordant_weight += 0.5 * float(np.sum(pair_w * (risk[i] == risk[mask])))

    if comparable_weight <= 0:
        return np.nan

    return float(concordant_weight / comparable_weight)


# ---------------------------------------------------------------------
# 汇总与输出
# ---------------------------------------------------------------------

def metrics_for_model(
    df: pd.DataFrame,
    model_name: str,
    times: Iterable[float],
    full_year_exposure: float = 1.0,
    max_cindex_n: int = 5000,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    # rate 层面分组表与误差
    gt = group_table(df, model_name)
    rmse, mae = rate_errors_by_group(gt, model_name)

    observed_total = float(df["weighted_claim_count"].sum())
    pred_total = float(df["weighted_mu_hat"].sum())

    # 生存模型友好指标
    brier_by_time = time_dependent_brier_scores(df, times)
    brier_by_time.insert(0, "model", model_name)

    ibs = integrated_brier_score(brier_by_time)
    cindex = sampled_weighted_harrell_c_index(df, max_n=max_cindex_n)

    metrics = {
        "model": model_name,

        # 暴露窗口内预测
        "poisson_nll": poisson_nll(df),
        "poisson_deviance": poisson_deviance(df),
        "group_rate_rmse_per_10000": rmse,
        "group_rate_mae_per_10000": mae,
        "observed_claim_count": observed_total,
        "pred_claim_count": pred_total,
        "overall_OE_ratio": observed_total / pred_total if pred_total > 0 else np.nan,

        # 暴露窗口内 Brier / Logloss
        "brier_score_exposure": brier_score_exposure(df),
        "binary_logloss_exposure": binary_logloss_exposure(df),

        # 生存分析指标
        "harrell_c_index_sampled": cindex,
        "integrated_brier_score_naive": ibs,
    }

    return metrics, gt, brier_by_time


def merge_group_tables(
    group_tabs: List[pd.DataFrame],
    base_cols: List[str],
    on_cols: List[str],
) -> pd.DataFrame:
    if not group_tabs:
        return pd.DataFrame()

    merged = group_tabs[0]

    for tab in group_tabs[1:]:
        drop_cols = [c for c in base_cols if c in tab.columns and c not in on_cols]
        merged = merged.merge(
            tab.drop(columns=drop_cols),
            on=on_cols,
            how="outer",
        )

    return merged


def evaluate_one_scope(
    output_dir: Path,
    models: List[str],
    suffix: str = "",
    age_min=None,
    age_max=None,
    times: Iterable[float] = (0.25, 0.5, 1.0),
    full_year_exposure: float = 1.0,
    max_cindex_n: int = 5000,
) -> pd.DataFrame:
    metrics = []
    group_tabs = []
    brier_time_tabs = []

    for model_name in models:
        df = read_prediction(
            output_dir,
            model_name,
            full_year_exposure=full_year_exposure,
        )

        if age_min is not None:
            df = df[df["age_left"] >= age_min].copy()

        if age_max is not None:
            df = df[df["age_left"] <= age_max].copy()

        if df.empty:
            print(f"[{model_name}] 当前评价范围内没有样本，跳过。")
            continue

        m, gt, brier_by_time = metrics_for_model(
            df,
            model_name,
            times=times,
            full_year_exposure=full_year_exposure,
            max_cindex_n=max_cindex_n,
        )

        metrics.append(m)
        group_tabs.append(gt)
        brier_time_tabs.append(brier_by_time)

    metrics_df = pd.DataFrame(metrics)

    if not metrics_df.empty:
        sort_col = "poisson_nll"
        metrics_df = metrics_df.sort_values(sort_col).reset_index(drop=True)

    metrics_df.to_csv(
        output_dir / f"model_comparison_metrics{suffix}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if group_tabs:
        base_cols = GROUP_COLS + [
            "policy_count",
            "weighted_exposure",
            "observed_claim_count",
            "observed_rate_per_10000",
        ]

        merged = merge_group_tables(
            group_tabs,
            base_cols=base_cols,
            on_cols=GROUP_COLS,
        )

        merged.to_csv(
            output_dir / f"model_comparison_group_table{suffix}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if brier_time_tabs:
        brier_time_df = pd.concat(brier_time_tabs, ignore_index=True)

        brier_time_df.to_csv(
            output_dir / f"model_comparison_survival_brier_by_time{suffix}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    return metrics_df


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument(
        "--models",
        type=str,
        default="frequency,poisson_glm,poisson_nn,cox,cox_nn",
    )
    parser.add_argument("--subset_min_age", type=int, default=30)
    parser.add_argument("--subset_max_age", type=int, default=80)

    parser.add_argument(
        "--times",
        type=str,
        default="0.25,0.5,1.0",
        help="time-dependent Brier / IBS 的评价时点，例如 '0.25,0.5,1.0'。单位与 exposure 一致。",
    )

    parser.add_argument(
        "--full_year_exposure",
        type=float,
        default=1.0,
        help="保留该参数是为了兼容旧调用；当前脚本不再输出一年转移概率指标。",
    )

    parser.add_argument(
        "--max_cindex_n",
        type=int,
        default=5000,
        help="C-index 最多抽样多少行计算；过大可能很慢。",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    times = parse_times(args.times)

    evaluate_one_scope(
        output_dir,
        models,
        suffix="",
        times=times,
        full_year_exposure=args.full_year_exposure,
        max_cindex_n=args.max_cindex_n,
    )

    evaluate_one_scope(
        output_dir,
        models,
        suffix="_age30_80",
        age_min=args.subset_min_age,
        age_max=args.subset_max_age,
        times=times,
        full_year_exposure=args.full_year_exposure,
        max_cindex_n=args.max_cindex_n,
    )

    print("模型评价完成。")
    print("已输出全集 summary 和 30-80 岁子集 summary。")
    print("输出：")
    print("  - model_comparison_metrics*.csv")
    print("  - model_comparison_group_table*.csv")
    print("  - model_comparison_survival_brier_by_time*.csv")


if __name__ == "__main__":
    main()