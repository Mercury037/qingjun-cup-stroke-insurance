# -*- coding: utf-8 -*-
"""
08_cox_model.py

Cox 比例风险模型，用于估计后遗症状态 -> 死亡 的生存曲线。

Cox 时间起点：后遗症鉴定日期。
事件：死亡。
协变量默认使用：
    duration_years ~ C(性别) + entry_age_mid

核心输出：
    cox_summary.txt
    cox_baseline_cumulative_hazard.csv

    predictions_cox_train.csv
    predictions_cox_val.csv
    predictions_cox_test.csv

    result_cox_test_group_table.csv

额外输出：
    predictions_cox_transition_grid.csv

这个 transition grid 用 Cox 模型公式生成 P_30, ..., P_89 所需的全部
S_k -> D 风险，不依赖 person-period 原始表中是否真的有 80 岁以后样本。

对矩阵 P_t 的 S_k 行：
    当前年龄 age_t = t
    后遗症第 k 年 duration_year = k
    进入后遗症年龄 entry_age_mid = t - k + 1

例如：
    P_80 的 S_2 行对应 entry_age_mid = 80 - 2 + 1 = 79。
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg


GROUP_COLS = ["性别", "age_range", "duration_year"]
DURATION_LEVELS = [str(i) for i in range(1, 10)] + ["10+"]


def prepare_period(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "exposure" not in df.columns:
        raise ValueError("period 数据缺少 exposure 列。")

    df["exposure"] = pd.to_numeric(df["exposure"], errors="coerce")
    df = df[df["exposure"].notna() & (df["exposure"] > 0)].copy()

    if "性别" not in df.columns:
        raise ValueError("period 数据缺少 性别 列。")
    df["性别"] = df["性别"].astype(str)

    if "age_range" not in df.columns:
        if "age_left" in df.columns:
            df["age_range"] = df["age_left"].astype(str)
        else:
            df["age_range"] = "unknown"
    df["age_range"] = df["age_range"].astype(str)

    if "duration_year" not in df.columns:
        raise ValueError("period 数据缺少 duration_year 列。")

    df["duration_year"] = pd.Categorical(
        df["duration_year"].astype(str),
        categories=DURATION_LEVELS,
        ordered=True,
    )

    if "sample_weight" not in df.columns:
        df["sample_weight"] = 1.0
    df["sample_weight"] = pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0)

    if "policy_count" not in df.columns:
        df["policy_count"] = df["sample_weight"]

    if "claim_count" not in df.columns:
        df["claim_count"] = 0.0
    df["claim_count"] = pd.to_numeric(df["claim_count"], errors="coerce").fillna(0.0)

    if "weighted_claim_count" not in df.columns:
        df["weighted_claim_count"] = df["sample_weight"] * df["claim_count"]
    df["weighted_claim_count"] = pd.to_numeric(
        df["weighted_claim_count"],
        errors="coerce",
    ).fillna(0.0)

    df["weighted_exposure"] = df["sample_weight"] * df["exposure"]

    return df


def read_period_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")

    return prepare_period(pd.read_csv(path))


def read_survival_split(output_dir: Path, split: str, period: pd.DataFrame) -> pd.DataFrame:
    path = output_dir / f"survival_{split}.csv"

    if path.exists():
        surv = pd.read_csv(path)
        surv = surv.copy()
        surv.columns = [str(c).strip() for c in surv.columns]

        required = ["duration_years", "event", "sample_weight", "entry_age_mid", "性别"]
        missing = [c for c in required if c not in surv.columns]
        if missing:
            raise ValueError(f"{path} 缺少必要列：{missing}")

        surv["duration_years"] = pd.to_numeric(surv["duration_years"], errors="coerce")
        surv["event"] = pd.to_numeric(surv["event"], errors="coerce").fillna(0).astype(int)
        surv["sample_weight"] = pd.to_numeric(surv["sample_weight"], errors="coerce").fillna(1.0)
        surv["entry_age_mid"] = pd.to_numeric(surv["entry_age_mid"], errors="coerce")
        surv["性别"] = surv["性别"].astype(str)

        surv = surv[
            surv["duration_years"].notna()
            & (surv["duration_years"] > 0)
            & surv["entry_age_mid"].notna()
        ].copy()

        return surv

    # fallback：如果没有 survival_split 文件，则从 person-period 聚合。
    surv = period.groupby("person_id", as_index=False).agg(
        性别=("性别", "first"),
        entry_age_mid=("entry_age_mid", "first"),
        duration_years=("exposure", "sum"),
        event=("claim_count", "max"),
        sample_weight=("sample_weight", "first"),
    )

    surv["duration_years"] = pd.to_numeric(surv["duration_years"], errors="coerce")
    surv["event"] = pd.to_numeric(surv["event"], errors="coerce").fillna(0).astype(int)
    surv["sample_weight"] = pd.to_numeric(surv["sample_weight"], errors="coerce").fillna(1.0)
    surv["entry_age_mid"] = pd.to_numeric(surv["entry_age_mid"], errors="coerce")
    surv["性别"] = surv["性别"].astype(str)

    surv.loc[surv["duration_years"] <= 0, "duration_years"] = 0.5 / 365.25
    surv = surv[
        surv["duration_years"].notna()
        & (surv["duration_years"] > 0)
        & surv["entry_age_mid"].notna()
    ].copy()

    return surv


def expand_by_weight(train: pd.DataFrame, max_expanded_rows: int = 500_000) -> pd.DataFrame:
    """
    statsmodels PHReg 不支持 freq_weights；
    在总量可控时按整数保单数展开。
    """
    w = (
        pd.to_numeric(train["sample_weight"], errors="coerce")
        .fillna(1.0)
        .round()
        .astype(int)
        .clip(lower=1)
    )

    total = int(w.sum())

    if total <= max_expanded_rows:
        return train.loc[train.index.repeat(w)].reset_index(drop=True)

    print(
        f"警告：权重展开后约 {total:,} 行，超过 {max_expanded_rows:,}，"
        "Cox 将退化为不展开权重的估计。"
    )

    return train.copy().reset_index(drop=True)


def fit_cox(train_surv: pd.DataFrame, formula: str, max_expanded_rows: int = 500_000):
    dat = train_surv[
        ["duration_years", "event", "性别", "entry_age_mid", "sample_weight"]
    ].dropna().copy()

    dat = dat[dat["duration_years"] > 0].copy()
    dat["性别"] = dat["性别"].astype(str)

    dat = expand_by_weight(dat, max_expanded_rows=max_expanded_rows)

    model = PHReg.from_formula(
        formula,
        data=dat,
        status=dat["event"],
        ties="breslow",
    )

    result = model.fit(disp=0)
    return result


def _baseline_arrays(result) -> Tuple[np.ndarray, np.ndarray]:
    base = result.baseline_cumulative_hazard[0]
    times = np.asarray(base[0], dtype=float)
    cumhaz = np.asarray(base[1], dtype=float)

    order = np.argsort(times)
    return times[order], cumhaz[order]


def _step_cumhaz(times: np.ndarray, cumhaz: np.ndarray, t) -> np.ndarray:
    arr = np.asarray(t, dtype=float)
    idx = np.searchsorted(times, arr, side="right") - 1

    out = np.zeros_like(arr, dtype=float)
    mask = idx >= 0
    out[mask] = cumhaz[idx[mask]]

    return out


def _linear_predictor(result, df: pd.DataFrame) -> np.ndarray:
    pred = result.predict(exog=df)
    lp = np.asarray(pred.predicted_values, dtype=float)
    return lp


def add_cox_predictions(result, period: pd.DataFrame, rate_floor: float = 1e-12) -> pd.DataFrame:
    """
    对 person-period 或 transition-grid 计算 Cox 预测。

    对每一行区间 [duration_start, duration_end]：
        mu_hat = exp(beta'X) * [Lambda_0(duration_end) - Lambda_0(duration_start)]

    因为这里每个区间通常是一年，所以：
        lambda_hat = mu_hat / exposure
        p_hat = 1 - exp(-mu_hat)
    """
    out = prepare_period(period)

    times, cumhaz = _baseline_arrays(result)

    lp = _linear_predictor(result, out)
    risk_score = np.exp(lp)

    t0 = pd.to_numeric(out["duration_start"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    t1 = pd.to_numeric(out["duration_end"], errors="coerce").to_numpy(dtype=float)
    exposure = pd.to_numeric(out["exposure"], errors="coerce").to_numpy(dtype=float)

    t1 = np.maximum(t1, t0 + np.maximum(exposure, 1e-12))

    h0_0 = _step_cumhaz(times, cumhaz, t0)
    h0_1 = _step_cumhaz(times, cumhaz, t1)

    delta_h0 = np.maximum(h0_1 - h0_0, 0.0)
    mu = np.maximum(delta_h0 * risk_score, rate_floor)

    out["cox_lp"] = lp
    out["cox_risk_score"] = risk_score
    out["delta_h0"] = delta_h0

    out["mu_hat"] = mu
    out["lambda_hat"] = (out["mu_hat"] / out["exposure"].astype(float)).clip(lower=rate_floor)
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])

    out["weighted_exposure"] = out["sample_weight"].astype(float) * out["exposure"].astype(float)
    out["weighted_mu_hat"] = out["sample_weight"].astype(float) * out["mu_hat"]

    out["model"] = "cox"

    return out


def group_prediction_table(pred: pd.DataFrame) -> pd.DataFrame:
    tab = pred.groupby(GROUP_COLS, observed=False).agg(
        policy_count=("policy_count", "sum"),
        weighted_exposure=("weighted_exposure", "sum"),
        observed_claim_count=("weighted_claim_count", "sum"),
        pred_claim_count=("weighted_mu_hat", "sum"),
    ).reset_index()

    tab["observed_rate"] = tab["observed_claim_count"] / tab["weighted_exposure"].replace(0, np.nan)
    tab["pred_rate"] = tab["pred_claim_count"] / tab["weighted_exposure"].replace(0, np.nan)

    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab["pred_rate_per_10000"] = tab["pred_rate"] * 10000

    tab["OE_ratio"] = tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)

    return tab


def make_transition_grid_period(
    sexes,
    min_matrix_age: int = 30,
    max_matrix_age: int = 89,
    max_duration_year: int = 10,
) -> pd.DataFrame:
    """
    构造用于 Cox 模型外推的转移矩阵预测网格。

    对矩阵 P_t 的 S_k 行：
        当前年龄 age_t = t
        后遗症第 k 年 duration_year = k
        进入后遗症年龄 entry_age_mid = t - k + 1

    其中：
        k = 1,...,9 对应 S1,...,S9；
        k = 10 对应 S10，即 duration_year = "10+"。

    对 S10 行，这里用 [9,10] 这一年的基准累计风险增量，
    相当于把 10+ 状态之后的年风险固定为第 10 年风险。
    """
    rows = []

    for sex in sexes:
        sex = str(sex)

        for age_t in range(min_matrix_age, max_matrix_age + 1):
            for k in range(1, max_duration_year + 1):
                duration_label = str(k) if k <= 9 else "10+"

                duration_start = float(k - 1)
                duration_end = float(k)
                exposure = duration_end - duration_start

                implied_entry_age = age_t - k + 1

                rows.append(
                    {
                        "person_id": f"grid_{sex}_{age_t}_{duration_label}",
                        "性别": sex,
                        "age_left": age_t,
                        "age_range": str(age_t),
                        "duration_year": duration_label,
                        "duration_start": duration_start,
                        "duration_end": duration_end,
                        "duration_years": duration_end,
                        "exposure": exposure,
                        "sample_weight": 1.0,
                        "policy_count": 1.0,
                        "claim_count": 0.0,
                        "weighted_claim_count": 0.0,
                        "entry_age_mid": float(implied_entry_age),
                        "implied_entry_age": float(implied_entry_age),
                    }
                )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument(
        "--formula",
        type=str,
        default="duration_years ~ C(性别) + entry_age_mid",
    )
    parser.add_argument("--rate_floor", type=float, default=1e-12)
    parser.add_argument("--max_expanded_rows", type=int, default=500_000)

    parser.add_argument("--transition_grid_min_age", type=int, default=30)
    parser.add_argument("--transition_grid_max_age", type=int, default=89)
    parser.add_argument("--transition_grid_max_duration_year", type=int, default=10)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    train_period = read_period_split(output_dir, "train")
    val_period = read_period_split(output_dir, "val")
    test_period = read_period_split(output_dir, "test")

    train_surv = read_survival_split(output_dir, "train", train_period)

    result = fit_cox(
        train_surv,
        formula=args.formula,
        max_expanded_rows=args.max_expanded_rows,
    )

    with open(output_dir / "cox_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"formula: {args.formula}\n")
        f.write("说明：Cox 使用 survival_train.csv；若 sample_weight 可控，会按整数权重展开。\n\n")
        f.write(str(result.summary()))

    times, cumhaz = _baseline_arrays(result)
    pd.DataFrame(
        {
            "duration_years": times,
            "baseline_cumhaz": cumhaz,
        }
    ).to_csv(
        output_dir / "cox_baseline_cumulative_hazard.csv",
        index=False,
        encoding="utf-8-sig",
    )

    preds = {}

    for split_name, df in [
        ("train", train_period),
        ("val", val_period),
        ("test", test_period),
    ]:
        pred = add_cox_predictions(
            result,
            df,
            rate_floor=args.rate_floor,
        )
        preds[split_name] = pred

        pred.to_csv(
            output_dir / f"predictions_cox_{split_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    group_prediction_table(preds["test"]).to_csv(
        output_dir / "result_cox_test_group_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 额外输出：Cox 模型公式生成的转移矩阵预测网格。
    # 这个文件用于生成 P_30, ..., P_89。
    # 80 岁以后不是从原始 person-period 中查出来的，而是由 Cox 模型外推得到。
    sexes = sorted(train_period["性别"].astype(str).dropna().unique())

    transition_grid = make_transition_grid_period(
        sexes=sexes,
        min_matrix_age=args.transition_grid_min_age,
        max_matrix_age=args.transition_grid_max_age,
        max_duration_year=args.transition_grid_max_duration_year,
    )

    transition_grid_pred = add_cox_predictions(
        result,
        transition_grid,
        rate_floor=args.rate_floor,
    )

    transition_grid_pred["source"] = "cox_model_transition_grid"

    transition_grid_pred.to_csv(
        output_dir / "predictions_cox_transition_grid.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Cox 模型完成。公式：", args.formula)
    print("已输出：", output_dir / "cox_summary.txt")
    print("已输出：", output_dir / "cox_baseline_cumulative_hazard.csv")
    print("已输出：", output_dir / "predictions_cox_train.csv")
    print("已输出：", output_dir / "predictions_cox_val.csv")
    print("已输出：", output_dir / "predictions_cox_test.csv")
    print("已输出：", output_dir / "result_cox_test_group_table.csv")
    print("已输出：", output_dir / "predictions_cox_transition_grid.csv")


if __name__ == "__main__":
    main()