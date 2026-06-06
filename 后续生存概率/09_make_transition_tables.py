# -*- coding: utf-8 -*-
"""
09_make_transition_tables.py

把 frequency / GLM / NN / Cox / Cox-NN 的 person-period 预测结果整理成表格形式：
    性别 × 进入后遗症年龄组 × 累计1年 ... 累计10年

计算逻辑：
1. 先从 predictions_model_train/val/test.csv 聚合出
       lambda_hat(sex, current_age, duration_year)
   其中 current_age 是当前年龄，duration_year 是已处后遗症状态的时间；
2. 对某个进入后遗症年龄 a，向后递推：
       第 1 年用 lambda(a, 1, sex)
       第 2 年用 lambda(a+1, 2, sex)
       ...
       第 10 年用 lambda(a+9, 10+, sex)
3. 累计 k 年死亡概率：
       F(k) = 1 - exp(- sum_{j=1}^k lambda_j)
4. 5 岁年龄组的结果用组内单岁进入年龄的简单平均。
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ["frequency", "glm", "nn", "cox", "cox_nn"]
DURATION_LABELS = [str(i) for i in range(1, 10)] + ["10+"]


def pred_path(output_dir: Path, model: str, split: str) -> Path:
    name = model
    if model == "glm":
        name = "glm"
    return output_dir / f"predictions_{name}_{split}.csv"


def read_predictions(output_dir: Path, model: str) -> pd.DataFrame:
    dfs = []
    for split in ["train", "val", "test"]:
        path = pred_path(output_dir, model, split)
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}。请先运行对应模型。")
        dfs.append(pd.read_csv(path))
    df = pd.concat(dfs, ignore_index=True)
    df["age_left"] = pd.to_numeric(df["age_left"], errors="coerce")
    df["duration_year"] = df["duration_year"].astype(str)
    df["weighted_mu_hat"] = pd.to_numeric(df["weighted_mu_hat"], errors="coerce")
    df["weighted_exposure"] = pd.to_numeric(df["weighted_exposure"], errors="coerce")
    return df


def make_rate_lattice(pred: pd.DataFrame) -> pd.DataFrame:
    tab = pred.groupby(["性别", "age_left", "duration_year"], observed=False).agg(
        pred_death=("weighted_mu_hat", "sum"),
        exposure=("weighted_exposure", "sum"),
    ).reset_index()
    tab["lambda_hat"] = tab["pred_death"] / tab["exposure"].replace(0, np.nan)
    return tab


def lookup_lambda(tab: pd.DataFrame, sex, age_left: int, duration_label: str, global_rate: float) -> float:
    sub = tab[(tab["性别"].astype(str) == str(sex)) & (tab["age_left"].astype(float) == float(age_left)) & (tab["duration_year"].astype(str) == str(duration_label))]
    if not sub.empty and np.isfinite(sub["lambda_hat"].iloc[0]):
        return float(sub["lambda_hat"].iloc[0])

    sub = tab[(tab["性别"].astype(str) == str(sex)) & (tab["duration_year"].astype(str) == str(duration_label))]
    if not sub.empty:
        val = sub["pred_death"].sum() / max(sub["exposure"].sum(), 1e-12)
        if np.isfinite(val) and val > 0:
            return float(val)

    sub = tab[tab["duration_year"].astype(str) == str(duration_label)]
    if not sub.empty:
        val = sub["pred_death"].sum() / max(sub["exposure"].sum(), 1e-12)
        if np.isfinite(val) and val > 0:
            return float(val)

    return float(global_rate)


def cumulative_for_start_age(tab: pd.DataFrame, sex, start_age: int, max_years: int, global_rate: float):
    lambdas = []
    cum = []
    total_hazard = 0.0
    for j in range(1, max_years + 1):
        dur_lab = str(j) if j <= 9 else "10+"
        current_age = start_age + j - 1
        lam = lookup_lambda(tab, sex, current_age, dur_lab, global_rate)
        lambdas.append(lam)
        total_hazard += lam
        cum.append(1.0 - np.exp(-total_hazard))
    return lambdas, cum


def make_transition_table(output_dir: Path, model: str, min_entry_age: int, max_entry_age: int, age_group_width: int, max_years: int) -> pd.DataFrame:
    pred = read_predictions(output_dir, model)
    tab = make_rate_lattice(pred)
    global_rate = tab["pred_death"].sum() / max(tab["exposure"].sum(), 1e-12)
    sexes = sorted(pred["性别"].astype(str).dropna().unique())

    rows = []
    for sex in sexes:
        for left in range(min_entry_age, max_entry_age + 1, age_group_width):
            right = min(left + age_group_width - 1, max_entry_age)
            starts = list(range(left, right + 1))
            cum_all = []
            annual_all = []
            for a in starts:
                lambdas, cum = cumulative_for_start_age(tab, sex, a, max_years=max_years, global_rate=global_rate)
                annual_all.append([1.0 - np.exp(-x) for x in lambdas])
                cum_all.append(cum)
            cum_arr = np.asarray(cum_all, dtype=float)
            annual_arr = np.asarray(annual_all, dtype=float)
            rec = {"model": model, "性别": sex, "entry_age_group": f"{left}-{right}岁"}
            for k in range(1, max_years + 1):
                rec[f"annual_{k}_year_prob"] = float(np.nanmean(annual_arr[:, k - 1]))
                rec[f"cumulative_{k}_year_prob"] = float(np.nanmean(cum_arr[:, k - 1]))
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--models", type=str, default="frequency,glm,nn,cox,cox_nn")
    parser.add_argument("--min_entry_age", type=int, default=30)
    parser.add_argument("--max_entry_age", type=int, default=79)
    parser.add_argument("--age_group_width", type=int, default=5)
    parser.add_argument("--max_years", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_tabs = []
    for model in models:
        tab = make_transition_table(output_dir, model, args.min_entry_age, args.max_entry_age, args.age_group_width, args.max_years)
        out_path = output_dir / f"transition_table_{model}.csv"
        tab.to_csv(out_path, index=False, encoding="utf-8-sig")
        all_tabs.append(tab)
        print("已输出：", out_path)
    pd.concat(all_tabs, ignore_index=True).to_csv(output_dir / "transition_table_all_models.csv", index=False, encoding="utf-8-sig")
    print("已输出：", output_dir / "transition_table_all_models.csv")


if __name__ == "__main__":
    main()
