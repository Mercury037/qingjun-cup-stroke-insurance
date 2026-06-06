# -*- coding: utf-8 -*-
"""
02_frequency_rate.py

作用：
1. 基于 person_period_train.csv 计算频率估计：
       lambda_hat(age, sex) = sum(weighted_claim_count) / sum(weighted_exposure)
2. 把训练集估计出的 lambda_hat 应用到 train / val / test；
3. 输出频率法的年龄-性别发生率表和测试集预测。

默认输入：
    person_period_train.csv
    person_period_val.csv
    person_period_test.csv

默认输出：
    result_frequency_rate_table.csv
    predictions_frequency_train.csv
    predictions_frequency_val.csv
    predictions_frequency_test.csv
    result_frequency_test_group_table.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_COLS = ["性别", "age_range"]


def read_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    return pd.read_csv(path)


def calc_frequency_table(train: pd.DataFrame) -> pd.DataFrame:
    table = (
        train
        .groupby(GROUP_COLS, observed=False)
        .agg(
            train_policy_count=("policy_count", "sum"),
            train_weighted_exposure=("weighted_exposure", "sum"),
            train_weighted_claim_count=("weighted_claim_count", "sum"),
            train_n_segments=("person_id", "count"),
            train_n_persons=("person_id", "nunique"),
        )
        .reset_index()
    )

    table["lambda_hat"] = np.where(
        table["train_weighted_exposure"] > 0,
        table["train_weighted_claim_count"] / table["train_weighted_exposure"],
        np.nan,
    )
    table["rate_per_10000"] = table["lambda_hat"] * 10000
    return table


def add_frequency_predictions(df: pd.DataFrame, freq_table: pd.DataFrame, rate_floor: float = 1e-12) -> pd.DataFrame:
    out = df.copy()
    pred_map = freq_table[GROUP_COLS + ["lambda_hat"]].copy()

    global_rate = (
        freq_table["train_weighted_claim_count"].sum()
        / freq_table["train_weighted_exposure"].sum()
    )

    out = out.merge(pred_map, on=GROUP_COLS, how="left")
    out["lambda_hat"] = out["lambda_hat"].fillna(global_rate)
    out["lambda_hat"] = out["lambda_hat"].clip(lower=rate_floor)

    out["mu_hat"] = out["exposure"] * out["lambda_hat"]
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])
    out["weighted_mu_hat"] = out["sample_weight"] * out["mu_hat"]
    out["model"] = "frequency"

    return out


def group_prediction_table(pred: pd.DataFrame) -> pd.DataFrame:
    tab = (
        pred
        .groupby(GROUP_COLS, observed=False)
        .agg(
            test_policy_count=("policy_count", "sum"),
            test_weighted_exposure=("weighted_exposure", "sum"),
            test_weighted_claim_count=("weighted_claim_count", "sum"),
            pred_weighted_claim_count=("weighted_mu_hat", "sum"),
        )
        .reset_index()
    )
    tab["observed_rate"] = tab["test_weighted_claim_count"] / tab["test_weighted_exposure"]
    tab["pred_rate"] = tab["pred_weighted_claim_count"] / tab["test_weighted_exposure"]
    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab["pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab["OE_ratio"] = tab["test_weighted_claim_count"] / tab["pred_weighted_claim_count"].replace(0, np.nan)
    return tab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--rate_floor", type=float, default=1e-12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    train = read_split(output_dir, "train")
    val = read_split(output_dir, "val")
    test = read_split(output_dir, "test")

    freq_table = calc_frequency_table(train)

    # 频率法的主结果表：训练集年龄-性别发生率
    freq_table.to_csv(output_dir / "result_frequency_rate_table.csv", index=False, encoding="utf-8-sig")

    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        pred = add_frequency_predictions(df, freq_table, rate_floor=args.rate_floor)
        pred.to_csv(output_dir / f"predictions_frequency_{split_name}.csv", index=False, encoding="utf-8-sig")

    test_pred = pd.read_csv(output_dir / "predictions_frequency_test.csv")
    test_group = group_prediction_table(test_pred)
    test_group.to_csv(output_dir / "result_frequency_test_group_table.csv", index=False, encoding="utf-8-sig")

    print("频率估计完成。输出文件：")
    print("result_frequency_rate_table.csv")
    print("predictions_frequency_train.csv / val.csv / test.csv")
    print("result_frequency_test_group_table.csv")


if __name__ == "__main__":
    main()
