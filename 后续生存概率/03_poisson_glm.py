# -*- coding: utf-8 -*-
"""
03_poisson_glm.py

Poisson GLM 估计后遗症状态 -> 死亡 的年度 hazard。
默认模型：
    claim_count ~ C(性别) + age_mid + C(duration_year)

其中：
- age_mid 表示当前年龄；
- duration_year 表示已处后遗症状态的时间，1,2,...,9,10+；
- offset = log(exposure)。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

GROUP_COLS = ["性别", "age_range", "duration_year"]
DURATION_LEVELS = [str(i) for i in range(1, 10)] + ["10+"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["exposure"] > 0].copy()
    df["age_range"] = df["age_range"].astype(str)
    df["duration_year"] = pd.Categorical(df["duration_year"].astype(str), categories=DURATION_LEVELS, ordered=True)
    df["log_exposure"] = np.log(df["exposure"].astype(float).clip(lower=1e-12))
    return df


def read_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    return prepare(pd.read_csv(path))


def fit_glm(train: pd.DataFrame, formula: str, alpha: float = 0.0):
    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Poisson(),
        offset=train["log_exposure"],
        freq_weights=train["sample_weight"],
    )
    if alpha > 0:
        return model.fit_regularized(alpha=alpha, L1_wt=0.0, maxiter=2000)
    return model.fit(maxiter=2000)


def predict_glm(result, df: pd.DataFrame, rate_floor: float = 1e-12) -> pd.DataFrame:
    out = prepare(df)
    mu = result.predict(out, offset=out["log_exposure"])
    out["mu_hat"] = np.asarray(mu).clip(min=rate_floor)
    out["lambda_hat"] = (out["mu_hat"] / out["exposure"]).clip(lower=rate_floor)
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])
    out["weighted_mu_hat"] = out["sample_weight"] * out["mu_hat"]
    out["model"] = "poisson_glm"
    return out


def group_prediction_table(pred: pd.DataFrame) -> pd.DataFrame:
    tab = pred.groupby(GROUP_COLS, observed=False).agg(
        policy_count=("policy_count", "sum"),
        weighted_exposure=("weighted_exposure", "sum"),
        observed_claim_count=("weighted_claim_count", "sum"),
        pred_claim_count=("weighted_mu_hat", "sum"),
    ).reset_index()
    tab["observed_rate"] = tab["observed_claim_count"] / tab["weighted_exposure"]
    tab["pred_rate"] = tab["pred_claim_count"] / tab["weighted_exposure"]
    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab["pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab["OE_ratio"] = tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)
    return tab


def make_result_rate_table(train_pred: pd.DataFrame, test_pred: pd.DataFrame) -> pd.DataFrame:
    train_tab = group_prediction_table(train_pred).rename(columns={
        "policy_count": "train_policy_count",
        "weighted_exposure": "train_weighted_exposure",
        "observed_claim_count": "train_observed_claim_count",
        "pred_claim_count": "train_pred_claim_count",
        "observed_rate_per_10000": "train_observed_rate_per_10000",
        "pred_rate_per_10000": "train_pred_rate_per_10000",
    })
    test_tab = group_prediction_table(test_pred).rename(columns={
        "policy_count": "test_policy_count",
        "weighted_exposure": "test_weighted_exposure",
        "observed_claim_count": "test_observed_claim_count",
        "pred_claim_count": "test_pred_claim_count",
        "observed_rate_per_10000": "test_observed_rate_per_10000",
        "pred_rate_per_10000": "test_pred_rate_per_10000",
    })
    keep_train = GROUP_COLS + ["train_policy_count", "train_weighted_exposure", "train_observed_claim_count", "train_pred_claim_count", "train_observed_rate_per_10000", "train_pred_rate_per_10000"]
    keep_test = GROUP_COLS + ["test_policy_count", "test_weighted_exposure", "test_observed_claim_count", "test_pred_claim_count", "test_observed_rate_per_10000", "test_pred_rate_per_10000", "OE_ratio"]
    return train_tab[keep_train].merge(test_tab[keep_test], on=GROUP_COLS, how="outer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--formula", type=str, default="claim_count ~ C(性别) + age_mid + C(duration_year)")
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--rate_floor", type=float, default=1e-12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    train = read_split(output_dir, "train")
    val = read_split(output_dir, "val")
    test = read_split(output_dir, "test")

    result = fit_glm(train, formula=args.formula, alpha=args.alpha)
    with open(output_dir / "glm_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"formula: {args.formula}\nalpha: {args.alpha}\n\n")
        f.write(str(result.summary()) if hasattr(result, "summary") else str(result.params))

    preds = {}
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        pred = predict_glm(result, df, rate_floor=args.rate_floor)
        preds[split_name] = pred
        pred.to_csv(output_dir / f"predictions_glm_{split_name}.csv", index=False, encoding="utf-8-sig")

    make_result_rate_table(preds["train"], preds["test"]).to_csv(output_dir / "result_glm_rate_table.csv", index=False, encoding="utf-8-sig")
    group_prediction_table(preds["test"]).to_csv(output_dir / "result_glm_test_group_table.csv", index=False, encoding="utf-8-sig")
    print("Poisson GLM 完成。公式：", args.formula)


if __name__ == "__main__":
    main()
