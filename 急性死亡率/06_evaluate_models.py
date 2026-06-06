# -*- coding: utf-8 -*-
"""
06_evaluate_models.py

作用：
读取三种模型在测试集上的预测结果，并计算统一的测试指标：

1. Poisson NLL
2. Poisson deviance
3. 分组发生率 RMSE，按测试集暴露时间加权
4. 分组发生率 MAE，按测试集暴露时间加权
5. 总体 O/E ratio
6. Brier score
7. Binary log-loss

默认输入：
    predictions_frequency_test.csv
    predictions_glm_test.csv
    predictions_nn_test.csv

默认输出：
    model_comparison_metrics.csv
    model_comparison_group_table.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_COLS = ["性别", "age_range"]
PRED_FILES = {
    "frequency": "predictions_frequency_test.csv",
    "poisson_glm": "predictions_glm_test.csv",
    "poisson_nn": "predictions_nn_test.csv",
}


def read_prediction(output_dir: Path, model_name: str) -> pd.DataFrame:
    path = output_dir / PRED_FILES[model_name]
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}。\n"
            "请先依次运行：\n"
            "python 02_frequency_rate.py\n"
            "python 03_poisson_glm.py\n"
            "python 05_train_poisson_nn.py"
        )
    df = pd.read_csv(path)
    df["lambda_hat"] = df["lambda_hat"].clip(lower=1e-12)
    df["mu_hat"] = (df["exposure"] * df["lambda_hat"]).clip(lower=1e-12)
    df["p_hat"] = (1.0 - np.exp(-df["mu_hat"])).clip(1e-12, 1 - 1e-12)
    return df


def poisson_nll(df: pd.DataFrame) -> float:
    """
    sum_i w_i [mu_i - y_i log(mu_i)]，省略 log(y_i!)。
    因为 mu_i = exposure_i * lambda_i。
    """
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
    term[positive] = y[positive] * np.log(y[positive] / mu[positive]) - (y[positive] - mu[positive])
    term[~positive] = mu[~positive]

    return float(2.0 * np.sum(w * term))


def brier_score(df: pd.DataFrame) -> float:
    y = df["claim_count"].to_numpy(dtype=float)
    p = df["p_hat"].to_numpy(dtype=float)
    w = df["sample_weight"].to_numpy(dtype=float)
    return float(np.sum(w * (y - p) ** 2) / np.sum(w))


def binary_logloss(df: pd.DataFrame) -> float:
    y = df["claim_count"].to_numpy(dtype=float)
    p = df["p_hat"].to_numpy(dtype=float)
    w = df["sample_weight"].to_numpy(dtype=float)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.sum(w * ll) / np.sum(w))


def group_table(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    tab = (
        df
        .groupby(GROUP_COLS, observed=False)
        .agg(
            policy_count=("policy_count", "sum"),
            weighted_exposure=("weighted_exposure", "sum"),
            observed_claim_count=("weighted_claim_count", "sum"),
            pred_claim_count=("weighted_mu_hat", "sum"),
        )
        .reset_index()
    )
    tab["observed_rate"] = tab["observed_claim_count"] / tab["weighted_exposure"]
    tab["pred_rate"] = tab["pred_claim_count"] / tab["weighted_exposure"]
    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab[f"{model_name}_pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab[f"{model_name}_pred_claim_count"] = tab["pred_claim_count"]
    tab[f"{model_name}_OE_ratio"] = tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)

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


def rate_errors_by_group(tab: pd.DataFrame, model_name: str):
    observed = tab["observed_rate_per_10000"].to_numpy(dtype=float)
    pred = tab[f"{model_name}_pred_rate_per_10000"].to_numpy(dtype=float)
    exposure = tab["weighted_exposure"].to_numpy(dtype=float)

    mask = np.isfinite(observed) & np.isfinite(pred) & np.isfinite(exposure) & (exposure > 0)
    observed = observed[mask]
    pred = pred[mask]
    exposure = exposure[mask]

    rmse = np.sqrt(np.sum(exposure * (observed - pred) ** 2) / np.sum(exposure))
    mae = np.sum(exposure * np.abs(observed - pred)) / np.sum(exposure)
    return float(rmse), float(mae)


def metrics_for_model(df: pd.DataFrame, model_name: str) -> dict:
    gt = group_table(df, model_name)
    rmse, mae = rate_errors_by_group(gt, model_name)

    observed_total = df["weighted_claim_count"].sum()
    pred_total = df["weighted_mu_hat"].sum()

    return {
        "model": model_name,
        "poisson_nll": poisson_nll(df),
        "poisson_deviance": poisson_deviance(df),
        "group_rate_rmse_per_10000": rmse,
        "group_rate_mae_per_10000": mae,
        "observed_claim_count": observed_total,
        "pred_claim_count": pred_total,
        "overall_OE_ratio": observed_total / pred_total if pred_total > 0 else np.nan,
        "brier_score": brier_score(df),
        "binary_logloss": binary_logloss(df),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    metrics = []
    group_tabs = []

    for model_name in ["frequency", "poisson_glm", "poisson_nn"]:
        df = read_prediction(output_dir, model_name)
        metrics.append(metrics_for_model(df, model_name))
        group_tabs.append(group_table(df, model_name))

    metrics_df = pd.DataFrame(metrics)
    metrics_df = metrics_df.sort_values("poisson_nll").reset_index(drop=True)
    metrics_df.to_csv(output_dir / "model_comparison_metrics.csv", index=False, encoding="utf-8-sig")

    # 合并三个模型的分组预测表
    group_compare = group_tabs[0]
    for tab in group_tabs[1:]:
        shared_cols = GROUP_COLS + [
            "policy_count",
            "weighted_exposure",
            "observed_claim_count",
            "observed_rate_per_10000",
        ]
        new_cols = [c for c in tab.columns if c not in shared_cols]
        group_compare = group_compare.merge(tab[GROUP_COLS + new_cols], on=GROUP_COLS, how="outer")

    group_compare.to_csv(output_dir / "model_comparison_group_table.csv", index=False, encoding="utf-8-sig")

    print("模型比较完成。输出文件：")
    print("model_comparison_metrics.csv")
    print("model_comparison_group_table.csv")
    print(metrics_df)


if __name__ == "__main__":
    main()
