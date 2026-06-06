# -*- coding: utf-8 -*-
"""
03_poisson_glm.py

作用：
1. 基于 person_period_train.csv 拟合 Poisson GLM；
2. 使用 offset = log(exposure)，估计单位暴露时间的首次住院发生率 lambda；
3. 输出 GLM 的年龄-性别预测发生率表和测试集预测。

默认模型：
    claim_count ~ C(性别) + C(age_range)

解释：
    response 使用 claim_count = 0/1；
    offset 使用 log(exposure)；
    freq_weights 使用 sample_weight，从而让“无理赔”sheet 中的保单数权重进入似然。

默认输出：
    glm_summary.txt
    predictions_glm_train.csv
    predictions_glm_val.csv
    predictions_glm_test.csv
    result_glm_rate_table.csv
    result_glm_test_group_table.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

GROUP_COLS = ["性别", "age_range"]



def read_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    df = pd.read_csv(path)
    df = df[df["exposure"] > 0].copy()
    df["log_exposure"] = np.log(df["exposure"])
    return df


def fit_glm(train: pd.DataFrame, formula: str, alpha: float = 0.0):

    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Poisson(),
        offset=train["log_exposure"],
        freq_weights=train["sample_weight"],
    )

    if alpha > 0:
        result = model.fit_regularized(alpha=alpha, L1_wt=0.0, maxiter=2000)
    else:
        result = model.fit(maxiter=2000)

    return result


def predict_glm(result, df: pd.DataFrame, rate_floor: float = 1e-12) -> pd.DataFrame:
    out = df.copy()
    mu = result.predict(out, offset=out["log_exposure"])
    out["mu_hat"] = np.asarray(mu).clip(min=rate_floor)
    out["lambda_hat"] = (out["mu_hat"] / out["exposure"]).clip(lower=rate_floor)
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])
    out["weighted_mu_hat"] = out["sample_weight"] * out["mu_hat"]
    out["model"] = "poisson_glm"
    return out


def group_prediction_table(pred: pd.DataFrame) -> pd.DataFrame:
    tab = (
        pred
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
    tab["pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab["OE_ratio"] = tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)
    return tab


def make_result_rate_table(train_pred: pd.DataFrame, test_pred: pd.DataFrame) -> pd.DataFrame:
    """
    输出一个年龄-性别发生率表：
    - train 部分展示训练集上的观察发生率和 GLM 拟合发生率；
    - test 部分展示测试集上的观察发生率和 GLM 预测发生率。
    """
    train_tab = group_prediction_table(train_pred)
    test_tab = group_prediction_table(test_pred)

    train_tab = train_tab.rename(columns={
        "policy_count": "train_policy_count",
        "weighted_exposure": "train_weighted_exposure",
        "observed_claim_count": "train_observed_claim_count",
        "pred_claim_count": "train_pred_claim_count",
        "observed_rate_per_10000": "train_observed_rate_per_10000",
        "pred_rate_per_10000": "train_pred_rate_per_10000",
    })
    test_tab = test_tab.rename(columns={
        "policy_count": "test_policy_count",
        "weighted_exposure": "test_weighted_exposure",
        "observed_claim_count": "test_observed_claim_count",
        "pred_claim_count": "test_pred_claim_count",
        "observed_rate_per_10000": "test_observed_rate_per_10000",
        "pred_rate_per_10000": "test_pred_rate_per_10000",
    })

    keep_train = GROUP_COLS + [
        "train_policy_count", "train_weighted_exposure",
        "train_observed_claim_count", "train_pred_claim_count",
        "train_observed_rate_per_10000", "train_pred_rate_per_10000",
    ]
    keep_test = GROUP_COLS + [
        "test_policy_count", "test_weighted_exposure",
        "test_observed_claim_count", "test_pred_claim_count",
        "test_observed_rate_per_10000", "test_pred_rate_per_10000",
        "OE_ratio",
    ]

    return train_tab[keep_train].merge(test_tab[keep_test], on=GROUP_COLS, how="outer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--formula", type=str, default="claim_count ~ C(性别) + age_mid")
    parser.add_argument("--alpha", type=float, default=0.0, help="L2 regularization strength. 0 means ordinary GLM.")
    parser.add_argument("--rate_floor", type=float, default=1e-12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    train = read_split(output_dir, "train")
    val = read_split(output_dir, "val")
    test = read_split(output_dir, "test")

    result = fit_glm(train, formula=args.formula, alpha=args.alpha)

    # 保存 summary
    with open(output_dir / "glm_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"formula: {args.formula}\n")
        f.write(f"alpha: {args.alpha}\n\n")
        if hasattr(result, "summary"):
            f.write(str(result.summary()))
        else:
            f.write(str(result.params))

    preds = {}
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        pred = predict_glm(result, df, rate_floor=args.rate_floor)
        pred.to_csv(output_dir / f"predictions_glm_{split_name}.csv", index=False, encoding="utf-8-sig")
        preds[split_name] = pred

    test_group = group_prediction_table(preds["test"])
    test_group.to_csv(output_dir / "result_glm_test_group_table.csv", index=False, encoding="utf-8-sig")

    result_table = make_result_rate_table(preds["train"], preds["test"])
    result_table.to_csv(output_dir / "result_glm_rate_table.csv", index=False, encoding="utf-8-sig")

    print("Poisson GLM 完成。输出文件：")
    print("glm_summary.txt")
    print("predictions_glm_train.csv / val.csv / test.csv")
    print("result_glm_rate_table.csv")
    print("result_glm_test_group_table.csv")


if __name__ == "__main__":
    main()
