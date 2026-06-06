# -*- coding: utf-8 -*-
"""
08_predict_nn_age_grid_with_policy_and_5yr.py

作用：
1. 加载已经训练好的 Poisson-NN：
       poisson_nn.pt
       nn_config.json
       04_poisson_nn_model.py
2. 人为构造年龄 0--79、分性别 F/M 的预测网格；
3. 输出 NN 对 0--79 的 lambda 外推结果；
4. 在 age_0_79 页增加一列“保单数”；
5. 在同一个 Excel 中另起一页，合并为 5 岁年龄组：
       30-34, 35-39, ..., 75-79
6. 合并规则：
       - 30-34 到 65-69：如果有保单数，用保单数加权平均；
       - 70-74、75-79：由于 70 岁以后没有保单数，直接等权平均。

默认输入：
    person_period_train.csv
    poisson_nn.pt
    nn_config.json
    04_poisson_nn_model.py

默认输出：
    nn_age_grid_0_79_prediction.csv
    nn_age_grid_0_79_prediction.xlsx
    nn_age_grid_0_79_curve.png
    nn_age_grid_60_79_curve.png
"""

import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# =========================
# 路径设置
# =========================

OUTPUT_DIR = Path(".")

TRAIN_CSV = OUTPUT_DIR / "person_period_train.csv"
MODEL_PATH = OUTPUT_DIR / "poisson_nn.pt"
CONFIG_PATH = OUTPUT_DIR / "nn_config.json"
MODEL_FILE = OUTPUT_DIR / "04_poisson_nn_model.py"

OUTPUT_CSV = OUTPUT_DIR / "nn_age_grid_0_79_prediction.csv"
OUTPUT_XLSX = OUTPUT_DIR / "nn_age_grid_0_79_prediction.xlsx"
OUTPUT_FIG_FULL = OUTPUT_DIR / "nn_age_grid_0_79_curve.png"
OUTPUT_FIG_ZOOM = OUTPUT_DIR / "nn_age_grid_60_79_curve.png"


# =========================
# 年龄组合并设置
# =========================

AGE_COL = "age_range"
SEX_COL = "性别"
POLICY_COL_OUT = "保单数"

MERGE_AGE_MIN = 30
MERGE_AGE_MAX = 79
GROUP_WIDTH = 5

# 71--79 是外推年龄，没有训练集保单数。
# 如果你想让 70 岁也不参与保单数加权，可以把这里改成 70。
NO_POLICY_AGE_MIN = 71

# 这些年龄组直接等权平均。
# 这样 70-74 不会因为只有 70 岁有保单数而被 70 岁权重主导。
UNWEIGHTED_GROUP_LEFT_MIN = 70


# =========================
# 导入模型文件
# =========================

def load_model_module(model_file: Path):
    if not model_file.exists():
        raise FileNotFoundError(f"找不到 {model_file}")

    spec = importlib.util.spec_from_file_location("poisson_nn_model", model_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["poisson_nn_model"] = module
    spec.loader.exec_module(module)
    return module


# =========================
# 构造预测网格
# =========================

def set_age_columns(row: pd.Series, age: int, age_mid_value: float | None = None) -> pd.Series:
    """
    设置预测网格中的年龄列。

    关键点：训练时模型真正使用的是 age_mid，而不是 age_range。
    因此 age_range 用来输出/合并，age_mid 必须尽量沿用训练集中的定义。
    """

    if age_mid_value is None:
        age_mid_value = float(age)

    # 输出和分组用的单岁年龄。
    for col in ["age_range", "age", "年龄", "entry_age", "entry_age_mid", "attained_age"]:
        if col in row.index:
            row[col] = age

    # 模型输入真正用到的年龄特征。
    if "age_mid" in row.index:
        row["age_mid"] = age_mid_value

    return row


def set_zero_event_columns(row: pd.Series) -> pd.Series:
    """
    人为预测时，不需要真实事件数。
    这里把常见事件列设为 0。
    """

    zero_cols = [
        "claim_count",
        "weighted_claim_count",
        "y",
        "event",
        "急性死亡数",
        "后遗症数",
        "死亡数",
    ]

    for col in zero_cols:
        if col in row.index:
            row[col] = 0.0

    return row


def set_exposure_columns(row: pd.Series) -> pd.Series:
    """
    为了让 pred_claim_count / exposure = lambda，
    人为设 exposure = 1。
    """

    one_cols = [
        "exposure",
        "weighted_exposure",
        "policy_count",
        "sample_weight",
        "weight",
    ]

    for col in one_cols:
        if col in row.index:
            row[col] = 1.0

    return row


def build_age_mid_lookup(reference_df: pd.DataFrame):
    """
    从训练集恢复 age_range -> age_mid 的对应关系。

    如果训练集中 age_range=30 对应的 age_mid 不是 30，而是 30.5 或其他定义，
    那么 0--70 的网格必须使用同一套 age_mid，才能和训练输出对齐。
    70 岁以后的外推年龄用训练集中 age_mid - age_range 的中位偏移继续外推。
    """

    tmp = reference_df[[SEX_COL, AGE_COL, "age_mid"]].copy()
    tmp[AGE_COL] = pd.to_numeric(tmp[AGE_COL], errors="coerce")
    tmp["age_mid"] = pd.to_numeric(tmp["age_mid"], errors="coerce")
    tmp = tmp.dropna(subset=[SEX_COL, AGE_COL, "age_mid"]).copy()
    tmp[AGE_COL] = tmp[AGE_COL].astype(int)

    by_sex_age = (
        tmp.groupby([SEX_COL, AGE_COL], observed=False)["age_mid"]
           .median()
           .to_dict()
    )
    by_age = (
        tmp.groupby(AGE_COL, observed=False)["age_mid"]
           .median()
           .to_dict()
    )

    offset = float((tmp["age_mid"] - tmp[AGE_COL]).median())
    if not np.isfinite(offset):
        offset = 0.0

    return by_sex_age, by_age, offset


def build_age_grid(reference_df: pd.DataFrame, ages=range(0, 80)) -> pd.DataFrame:
    """
    基于训练集的一行模板，构造 F/M × age 的预测网格。
    """

    if SEX_COL not in reference_df.columns:
        raise ValueError(f"训练集中找不到列：{SEX_COL}")
    if "age_mid" not in reference_df.columns:
        raise ValueError("训练集中找不到列：age_mid。模型训练和预测必须有 age_mid。")

    sexes = list(reference_df[SEX_COL].dropna().unique())
    age_mid_by_sex_age, age_mid_by_age, age_mid_offset = build_age_mid_lookup(reference_df)

    # 尽量固定顺序
    sex_order = []
    for s in ["F", "M", "女", "男"]:
        if s in sexes:
            sex_order.append(s)
    for s in sexes:
        if s not in sex_order:
            sex_order.append(s)

    rows = []

    for sex in sex_order:
        # 找该性别的一行作为模板
        base = reference_df[reference_df[SEX_COL] == sex].iloc[0].copy()

        for age in ages:
            age_mid_value = age_mid_by_sex_age.get(
                (sex, age),
                age_mid_by_age.get(age, float(age) + age_mid_offset),
            )

            r = base.copy()
            r[SEX_COL] = sex
            r = set_age_columns(r, age, age_mid_value=age_mid_value)
            r = set_zero_event_columns(r)
            r = set_exposure_columns(r)
            rows.append(r)

    grid = pd.DataFrame(rows)
    return grid


# =========================
# 保单数统计
# =========================

def detect_policy_count_column(df: pd.DataFrame) -> str | None:
    """
    优先识别训练集里已经聚合好的保单数列。
    """

    candidates = [
        "保单数",
        "policy_count",
        "n_policy",
        "policy_n",
        "num_policy",
        "policy_num",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def detect_policy_id_column(df: pd.DataFrame) -> str | None:
    """
    如果训练集没有现成保单数列，尝试用保单 ID 去重计数。
    """

    candidates = [
        "保单号",
        "保单ID",
        "policy_id",
        "policy_no",
        "policy_number",
        "contract_id",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def build_policy_count_table(train: pd.DataFrame) -> pd.DataFrame:
    """
    从训练集里统计每个 性别 × age_range 的保单数。

    优先级：
    1. 如果已有“保单数 / policy_count”等列：按组求和；
    2. 如果有保单号 / policy_id：按组去重计数；
    3. 否则退化为按组行数计数。

    注意：
    - 71--79 是外推年龄，强制设为缺失；
    - 这样后续合并 70 以上年龄组时会按等权平均。
    """

    if SEX_COL not in train.columns:
        raise ValueError(f"训练集中找不到列：{SEX_COL}")
    if AGE_COL not in train.columns:
        raise ValueError(f"训练集中找不到列：{AGE_COL}")

    tmp = train.copy()
    tmp[AGE_COL] = pd.to_numeric(tmp[AGE_COL], errors="coerce")
    tmp = tmp.dropna(subset=[AGE_COL]).copy()
    tmp[AGE_COL] = tmp[AGE_COL].astype(int)

    policy_count_col = detect_policy_count_column(tmp)
    policy_id_col = detect_policy_id_column(tmp)

    if policy_count_col is not None:
        count_table = (
            tmp.groupby([SEX_COL, AGE_COL], as_index=False)[policy_count_col]
               .sum()
               .rename(columns={policy_count_col: POLICY_COL_OUT})
        )
        source = f"sum({policy_count_col})"

    elif policy_id_col is not None:
        count_table = (
            tmp.groupby([SEX_COL, AGE_COL], as_index=False)[policy_id_col]
               .nunique()
               .rename(columns={policy_id_col: POLICY_COL_OUT})
        )
        source = f"nunique({policy_id_col})"

    else:
        count_table = (
            tmp.groupby([SEX_COL, AGE_COL], as_index=False)
               .size()
               .rename(columns={"size": POLICY_COL_OUT})
        )
        source = "row_count"

    count_table[POLICY_COL_OUT] = pd.to_numeric(
        count_table[POLICY_COL_OUT],
        errors="coerce",
    )

    # 外推年龄没有训练集保单数，强制置空。
    count_table.loc[count_table[AGE_COL] >= NO_POLICY_AGE_MIN, POLICY_COL_OUT] = np.nan

    print(f"保单数统计方式：{source}")

    return count_table


def attach_policy_count(out: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """
    给 0--79 预测表补充“保单数”列。
    """

    count_table = build_policy_count_table(train)

    out2 = out.merge(
        count_table,
        on=[SEX_COL, AGE_COL],
        how="left",
    )

    # 71--79 没有保单数，保留为空。
    out2.loc[out2[AGE_COL] >= NO_POLICY_AGE_MIN, POLICY_COL_OUT] = np.nan

    # 列顺序：性别、年龄、保单数、预测结果
    preferred_cols = [
        SEX_COL,
        AGE_COL,
        POLICY_COL_OUT,
        "pred_lambda",
        "pred_lambda_per_10000",
        "one_year_prob",
        "one_year_prob_per_10000",
    ]

    keep = [c for c in preferred_cols if c in out2.columns]
    other = [c for c in out2.columns if c not in keep]

    return out2[keep + other]


# =========================
# 预测与整理
# =========================

def get_pred_rate(pred: pd.DataFrame) -> pd.Series:
    """
    尽量从 predict_dataframe 的输出中识别 lambda。
    """

    if "lambda_hat" in pred.columns:
        return pred["lambda_hat"]

    if "rate_hat" in pred.columns:
        return pred["rate_hat"]

    if "hazard_hat" in pred.columns:
        return pred["hazard_hat"]

    if "weighted_mu_hat" in pred.columns and "weighted_exposure" in pred.columns:
        return pred["weighted_mu_hat"] / pred["weighted_exposure"].replace(0, np.nan)

    if "mu_hat" in pred.columns and "exposure" in pred.columns:
        return pred["mu_hat"] / pred["exposure"].replace(0, np.nan)

    raise ValueError(
        "无法识别预测 rate。请检查 predict_dataframe 输出列名：\n"
        + ", ".join(pred.columns)
    )


def weighted_mean(x: pd.Series, w: pd.Series | None = None) -> float:
    """
    加权平均。
    如果没有权重，或有效权重为空，则退化为等权平均。
    """

    x = pd.to_numeric(x, errors="coerce")
    valid = x.notna()

    if w is None:
        if valid.sum() == 0:
            return np.nan
        return float(x[valid].mean())

    w = pd.to_numeric(w, errors="coerce")
    valid_w = valid & w.notna() & (w > 0)

    if valid_w.sum() == 0:
        if valid.sum() == 0:
            return np.nan
        return float(x[valid].mean())

    return float(np.average(x[valid_w], weights=w[valid_w]))


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    增加 5 岁组标签。
    """

    df = df.copy()
    df[AGE_COL] = pd.to_numeric(df[AGE_COL], errors="coerce")
    df = df.dropna(subset=[AGE_COL]).copy()
    df[AGE_COL] = df[AGE_COL].astype(int)

    df = df[(df[AGE_COL] >= MERGE_AGE_MIN) & (df[AGE_COL] <= MERGE_AGE_MAX)].copy()

    group_left = (df[AGE_COL] // GROUP_WIDTH) * GROUP_WIDTH
    group_right = group_left + GROUP_WIDTH - 1

    df["age_group_left"] = group_left.astype(int)
    df["age_group_right"] = group_right.astype(int)
    df["age_group"] = (
        df["age_group_left"].astype(str)
        + "-"
        + df["age_group_right"].astype(str)
    )

    valid_lefts = list(range(MERGE_AGE_MIN, MERGE_AGE_MAX + 1, GROUP_WIDTH))
    df = df[df["age_group_left"].isin(valid_lefts)].copy()

    return df


def aggregate_one_5yr_group(g: pd.DataFrame) -> pd.Series:
    """
    单个 性别 × 年龄组 的合并逻辑。

    30-69 组：
        如果有保单数，用保单数加权平均 pred_lambda；
    70-74、75-79：
        直接等权平均 pred_lambda。
    """

    group_left = int(g["age_group_left"].iloc[0])
    group_right = int(g["age_group_right"].iloc[0])

    use_unweighted = group_left >= UNWEIGHTED_GROUP_LEFT_MIN

    if (not use_unweighted) and (POLICY_COL_OUT in g.columns):
        w = g[POLICY_COL_OUT]
        weight_type = "policy_count_weighted"
    else:
        w = None
        weight_type = "equal_weight"

    pred_lambda = weighted_mean(g["pred_lambda"], w)
    one_year_prob = -np.expm1(-pred_lambda)

    out = {
        "age_group": g["age_group"].iloc[0],
        "age_group_left": group_left,
        "age_group_right": group_right,
        "n_single_ages": int(g[AGE_COL].nunique()),
        "weight_type": weight_type,
        "policy_count_sum": (
            float(pd.to_numeric(g[POLICY_COL_OUT], errors="coerce").sum())
            if POLICY_COL_OUT in g.columns
            else np.nan
        ),
        "pred_lambda": pred_lambda,
        "pred_lambda_per_10000": pred_lambda * 10000,
        "one_year_prob": one_year_prob,
        "one_year_prob_per_10000": one_year_prob * 10000,
    }

    # 核对用：保留原单岁 one_year_prob 的平均。
    if "one_year_prob" in g.columns:
        out["mean_original_one_year_prob"] = weighted_mean(g["one_year_prob"], w)
        out["mean_original_one_year_prob_per_10000"] = (
            out["mean_original_one_year_prob"] * 10000
        )

    return pd.Series(out)


def aggregate_5yr_by_sex(out: pd.DataFrame) -> pd.DataFrame:
    """
    分性别做 5 岁组合并。
    """

    df = add_age_group(out)

    merged = (
        df.groupby([SEX_COL, "age_group"], as_index=False, sort=False)
          .apply(aggregate_one_5yr_group)
          .reset_index(drop=True)
    )

    merged = merged.sort_values([SEX_COL, "age_group_left"]).reset_index(drop=True)

    cols = [SEX_COL] + [c for c in merged.columns if c != SEX_COL]
    return merged[cols]


def aggregate_5yr_sex_combined(out: pd.DataFrame) -> pd.DataFrame:
    """
    男女合并做 5 岁组合并。

    注意：
    - 30-69 组：用保单数作为 F/M 与单岁年龄的综合权重；
    - 70-74、75-79：直接把 F/M 与各单岁年龄等权平均。
    """

    df = add_age_group(out)

    merged = (
        df.groupby(["age_group"], as_index=False, sort=False)
          .apply(aggregate_one_5yr_group)
          .reset_index(drop=True)
    )

    merged = merged.sort_values("age_group_left").reset_index(drop=True)

    return merged


def plot_curve(pred: pd.DataFrame, output_path: Path, age_min=None, age_max=None, title=None):
    df = pred.copy()

    if age_min is not None:
        df = df[df[AGE_COL] >= age_min].copy()
    if age_max is not None:
        df = df[df[AGE_COL] <= age_max].copy()

    plt.figure(figsize=(10, 6))

    for sex in sorted(df[SEX_COL].dropna().unique()):
        sub = df[df[SEX_COL] == sex].sort_values(AGE_COL)

        plt.plot(
            sub[AGE_COL],
            sub["pred_lambda_per_10000"],
            marker="o",
            linewidth=1.8,
            label=f"{sex} NN pred",
        )

    plt.axvline(70, linestyle=":", linewidth=1.5)
    ymax = plt.ylim()[1]
    plt.text(70, ymax * 0.95, "train max age = 70", rotation=90, va="top")

    plt.xlabel("Age")
    plt.ylabel("Predicted lambda per 10,000")
    if title is not None:
        plt.title(title)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# =========================
# 主程序
# =========================

def main():
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"找不到 {TRAIN_CSV}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到 {MODEL_PATH}")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"找不到 {CONFIG_PATH}")

    module = load_model_module(MODEL_FILE)

    PoissonHazardMLP = module.PoissonHazardMLP
    FeatureConfig = module.FeatureConfig
    predict_dataframe = module.predict_dataframe

    train = pd.read_csv(TRAIN_CSV)
    train = train[train["exposure"] > 0].copy()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        saved_config = json.load(f)

    # 直接使用训练时保存的 feature_config。
    # 不建议重新 build_feature_config(train)，否则如果当前 train 文件不是当时训练用的原文件，
    # 或者性别 dummy 列顺序发生变化，预测特征就可能和训练时不完全一致。
    config = FeatureConfig(
        sex_columns=list(saved_config["sex_columns"]),
        age_mean=float(saved_config["age_mean"]),
        age_std=float(saved_config["age_std"]),
        input_dim=int(saved_config["input_dim"]),
    )

    hidden_dims = tuple(saved_config.get("hidden_dims", [64, 64]))
    dropout = float(saved_config.get("dropout", 0.0))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = PoissonHazardMLP(
        input_dim=config.input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 构造 0--79 的预测网格
    grid = build_age_grid(train, ages=range(0, 80))

    pred = predict_dataframe(model, grid, config, device=device)

    pred["pred_lambda"] = get_pred_rate(pred)
    pred["pred_lambda_per_10000"] = pred["pred_lambda"] * 10000
    pred["one_year_prob"] = 1.0 - np.exp(-pred["pred_lambda"])
    pred["one_year_prob_per_10000"] = pred["one_year_prob"] * 10000

    keep_cols = [
        SEX_COL,
        AGE_COL,
        "pred_lambda",
        "pred_lambda_per_10000",
        "one_year_prob",
        "one_year_prob_per_10000",
    ]

    out = pred[keep_cols].copy()
    out = out.sort_values([SEX_COL, AGE_COL]).reset_index(drop=True)

    # 新增：匹配训练集保单数
    out = attach_policy_count(out, train)

    # 输出 CSV：也保留“保单数”
    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    # 新增：5 岁组合并
    merged_5yr_by_sex = aggregate_5yr_by_sex(out)
    merged_5yr_sex_combined = aggregate_5yr_sex_combined(out)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        # 0--79 全表，新增“保单数”列
        out.to_excel(writer, sheet_name="age_0_79", index=False)

        # 71--79 外推结果，也保留“保单数”列，但一般为空
        out[(out[AGE_COL] >= 71) & (out[AGE_COL] <= 79)].to_excel(
            writer,
            sheet_name="age_71_79",
            index=False,
        )

        # 另起一页：分性别 5 岁组合并
        merged_5yr_by_sex.to_excel(
            writer,
            sheet_name="age_30_79_5yr",
            index=False,
        )

        # 再给一个男女合并版本，方便你直接拿总表
        merged_5yr_sex_combined.to_excel(
            writer,
            sheet_name="age_30_79_5yr_total",
            index=False,
        )

    plot_curve(
        out,
        OUTPUT_FIG_FULL,
        title="Poisson-NN predicted lambda, age 0--79",
    )

    plot_curve(
        out,
        OUTPUT_FIG_ZOOM,
        age_min=60,
        age_max=79,
        title="Poisson-NN predicted lambda, age 60--79",
    )

    print("NN 年龄网格预测完成，输出文件：")
    print(OUTPUT_CSV)
    print(OUTPUT_XLSX)
    print(OUTPUT_FIG_FULL)
    print(OUTPUT_FIG_ZOOM)

    print()
    print("0--79 输出表预览：")
    print(out.head(12).to_string(index=False))

    print()
    print("分性别 5 岁组合并结果预览：")
    print(merged_5yr_by_sex.to_string(index=False))

    print()
    print("男女合并 5 岁组合并结果预览：")
    print(merged_5yr_sex_combined.to_string(index=False))


if __name__ == "__main__":
    main()
