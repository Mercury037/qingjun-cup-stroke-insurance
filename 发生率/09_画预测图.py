# -*- coding: utf-8 -*-
"""
plot_nn_compare_before70_forecast_after70.py

功能：
1. 读取 result_nn_rate_table.csv：
   - 使用 0--70 岁的 NN 预测；
   - 使用 0--70 岁的测试集观测 lambda 作对比。

2. 读取 nn_age_grid_0_79_prediction.csv：
   - 使用 71--79 岁的 NN 外推预测。

3. 画成一张图：
   - 实线：NN 预测 / 外推；
   - 虚线：测试集观测，仅画 0--70；
   - 同一性别使用同一种颜色；
   - 70 岁处画竖线，提示 70 岁后为外推预测。

默认输入：
    result_nn_rate_table.csv
    nn_age_grid_0_79_prediction.csv

默认输出：
    nn_compare_before70_forecast_after70.png
    nn_compare_before70_forecast_after70.xlsx
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================
# 1. 路径设置
# ======================

RATE_TABLE_CSV = Path("result_nn_rate_table.csv")
AGE_GRID_PRED_CSV = Path("nn_age_grid_0_79_prediction.csv")

OUT_FIG = Path("nn_compare_before70_forecast_after70.png")
OUT_XLSX = Path("nn_compare_before70_forecast_after70.xlsx")


# ======================
# 2. 图形控制参数
# ======================

# 0--70 岁：预测 vs 测试集观测
COMPARE_AGE_MIN = 0
COMPARE_AGE_MAX = 70

# 71--79 岁：外推预测
FORECAST_AGE_MIN = 71
FORECAST_AGE_MAX = 79

# 是否画测试集观测虚线
PLOT_TEST_OBS = True

# 测试集观测点过滤：保单数太少则不画
MIN_TEST_POLICY_COUNT_FOR_OBS = 50

# 测试集观测点过滤：加权暴露太少则不画
# 如果不想启用，设为 None 或 0
MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS = None

# 是否画 70 岁分界线
DRAW_AGE_70_LINE = True

# 是否显示标题
SHOW_TITLE = False


# ======================
# 3. 工具函数
# ======================

def read_csv_smart(path: Path) -> pd.DataFrame:
    """
    自动尝试常见编码，并自动识别分隔符。
    兼容 csv / tsv。
    """
    if not path.exists():
        raise FileNotFoundError(f"找不到文件：{path}")

    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            df = pd.read_csv(path, encoding=enc, sep=None, engine="python")
            df.columns = df.columns.astype(str).str.strip()
            df = df.loc[:, ~df.columns.duplicated()].copy()
            return df
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "read_csv_smart",
        b"",
        0,
        1,
        f"无法识别文件编码：{path}",
    )


def first_existing(candidates, columns, name):
    for col in candidates:
        if col in columns:
            return col
    raise ValueError(f"找不到{name}列，候选列名为：{candidates}")


def optional_existing(candidates, columns):
    for col in candidates:
        if col in columns:
            return col
    return None


def to_numeric_safely(df: pd.DataFrame, cols):
    for col in cols:
        if col is not None and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def calc_prob_from_rate_per_10000(rate_per_10000: pd.Series) -> pd.Series:
    """
    rate_per_10000 是每10000人年发生率。
    lambda = rate_per_10000 / 10000。
    p = 1 - exp(-lambda)。
    """
    lam = rate_per_10000 / 10000.0
    return 1.0 - np.exp(-lam)


# ======================
# 4. 读取 0--70 岁原始 rate 表
# ======================

rate_df = read_csv_smart(RATE_TABLE_CSV)

sex_col = first_existing(
    ["性别", "sex"],
    rate_df.columns,
    "性别",
)

age_col = first_existing(
    ["age_range", "年龄", "age"],
    rate_df.columns,
    "年龄",
)

policy_col = first_existing(
    ["test_policy_count", "policy_count", "train_policy_count"],
    rate_df.columns,
    "保单数",
)

pred_rate_col = first_existing(
    [
        "test_pred_rate_per_10000",
        "pred_rate_per_10000",
        "rate_per_10000",
        "train_pred_rate_per_10000",
    ],
    rate_df.columns,
    "预测发生率",
)

obs_rate_col = optional_existing(
    [
        "test_observed_rate_per_10000",
        "observed_rate_per_10000",
        "train_observed_rate_per_10000",
    ],
    rate_df.columns,
)

exposure_col = optional_existing(
    [
        "test_weighted_exposure",
        "weighted_exposure",
        "train_weighted_exposure",
    ],
    rate_df.columns,
)

obs_claim_col = optional_existing(
    [
        "test_observed_claim_count",
        "observed_claim_count",
        "train_observed_claim_count",
    ],
    rate_df.columns,
)

test_policy_filter_col = optional_existing(
    [
        "test_policy_count",
        "policy_count",
        policy_col,
    ],
    rate_df.columns,
)

numeric_cols = [
    age_col,
    policy_col,
    pred_rate_col,
    obs_rate_col,
    exposure_col,
    obs_claim_col,
    test_policy_filter_col,
]

rate_df = to_numeric_safely(rate_df, numeric_cols)

rate_df = rate_df.dropna(subset=[sex_col, age_col, pred_rate_col]).copy()
rate_df[age_col] = rate_df[age_col].astype(int)

# 只保留 0--70 岁作为“预测 vs 测试集观测”的部分
before70 = rate_df[
    (rate_df[age_col] >= COMPARE_AGE_MIN)
    & (rate_df[age_col] <= COMPARE_AGE_MAX)
].copy()

before70["pred_rate_per_10000_combined"] = before70[pred_rate_col]
before70["pred_lambda"] = before70["pred_rate_per_10000_combined"] / 10000.0
before70["pred_p"] = calc_prob_from_rate_per_10000(
    before70["pred_rate_per_10000_combined"]
)

if obs_rate_col is not None:
    before70["observed_rate_per_10000"] = before70[obs_rate_col]
    before70["observed_lambda"] = before70["observed_rate_per_10000"] / 10000.0
    before70["observed_p"] = calc_prob_from_rate_per_10000(
        before70["observed_rate_per_10000"]
    )
else:
    before70["observed_rate_per_10000"] = np.nan
    before70["observed_lambda"] = np.nan
    before70["observed_p"] = np.nan

before70["prediction_source"] = "0-70_result_nn_rate_table"


# ======================
# 5. 测试集观测点过滤
# ======================

def filter_test_observed_points(sub: pd.DataFrame) -> pd.DataFrame:
    """
    只保留适合画测试集观测虚线的点。
    """
    if obs_rate_col is None:
        return sub.iloc[0:0].copy()

    obs_sub = sub[
        sub["observed_rate_per_10000"].notna()
    ].copy()

    if (
        MIN_TEST_POLICY_COUNT_FOR_OBS is not None
        and MIN_TEST_POLICY_COUNT_FOR_OBS > 0
        and test_policy_filter_col is not None
    ):
        obs_sub = obs_sub[
            obs_sub[test_policy_filter_col].fillna(-np.inf)
            >= MIN_TEST_POLICY_COUNT_FOR_OBS
        ].copy()

    if (
        MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS is not None
        and MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS > 0
        and exposure_col is not None
    ):
        obs_sub = obs_sub[
            obs_sub[exposure_col].fillna(-np.inf)
            >= MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS
        ].copy()

    return obs_sub


before70["plot_test_observed"] = False

if obs_rate_col is not None and PLOT_TEST_OBS:
    keep_indices = []

    for _, sub in before70.groupby(sex_col):
        obs_sub = filter_test_observed_points(sub)
        keep_indices.extend(obs_sub.index.tolist())

    before70.loc[keep_indices, "plot_test_observed"] = True


# ======================
# 6. 读取 71--79 岁外推预测
# ======================

grid_df = read_csv_smart(AGE_GRID_PRED_CSV)

grid_sex_col = first_existing(
    ["性别", "sex"],
    grid_df.columns,
    "外推预测表中的性别",
)

grid_age_col = first_existing(
    ["age_range", "年龄", "age"],
    grid_df.columns,
    "外推预测表中的年龄",
)

grid_pred_rate_col = first_existing(
    [
        "pred_lambda_per_10000",
        "pred_rate_per_10000",
        "rate_per_10000",
        "one_year_prob_per_10000",
    ],
    grid_df.columns,
    "外推预测发生率",
)

grid_df = to_numeric_safely(
    grid_df,
    [grid_age_col, grid_pred_rate_col],
)

grid_df = grid_df.dropna(
    subset=[grid_sex_col, grid_age_col, grid_pred_rate_col]
).copy()

grid_df[grid_age_col] = grid_df[grid_age_col].astype(int)

after70 = grid_df[
    (grid_df[grid_age_col] >= FORECAST_AGE_MIN)
    & (grid_df[grid_age_col] <= FORECAST_AGE_MAX)
].copy()

after70 = after70.rename(
    columns={
        grid_sex_col: sex_col,
        grid_age_col: age_col,
        grid_pred_rate_col: "pred_rate_per_10000_combined",
    }
)

after70["pred_lambda"] = after70["pred_rate_per_10000_combined"] / 10000.0
after70["pred_p"] = calc_prob_from_rate_per_10000(
    after70["pred_rate_per_10000_combined"]
)

after70["observed_rate_per_10000"] = np.nan
after70["observed_lambda"] = np.nan
after70["observed_p"] = np.nan
after70["plot_test_observed"] = False
after70["prediction_source"] = "71-79_nn_age_grid_extrapolation"

# 补齐输出中可能需要的列
if policy_col not in after70.columns:
    after70[policy_col] = np.nan

if test_policy_filter_col is not None and test_policy_filter_col not in after70.columns:
    after70[test_policy_filter_col] = np.nan

if exposure_col is not None and exposure_col not in after70.columns:
    after70[exposure_col] = np.nan

if obs_claim_col is not None and obs_claim_col not in after70.columns:
    after70[obs_claim_col] = np.nan


# ======================
# 7. 合并 0--70 和 71--79
# ======================

common_cols = [
    sex_col,
    age_col,
    policy_col,
    "pred_rate_per_10000_combined",
    "pred_lambda",
    "pred_p",
    "observed_rate_per_10000",
    "observed_lambda",
    "observed_p",
    "plot_test_observed",
    "prediction_source",
]

if test_policy_filter_col is not None and test_policy_filter_col not in common_cols:
    common_cols.append(test_policy_filter_col)

if exposure_col is not None and exposure_col not in common_cols:
    common_cols.append(exposure_col)

if obs_claim_col is not None and obs_claim_col not in common_cols:
    common_cols.append(obs_claim_col)

before70_out = before70[common_cols].copy()
after70_out = after70[common_cols].copy()

combined = pd.concat(
    [before70_out, after70_out],
    ignore_index=True,
)

combined = combined.sort_values([sex_col, age_col]).reset_index(drop=True)


# ======================
# 8. 画图
# ======================

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang SC",
    "SimHei",
    "Microsoft YaHei",
]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(9, 5))

sex_values = list(
    combined[sex_col].dropna().astype(str).sort_values().unique()
)

color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
sex_color_map = {
    sex: color_cycle[i % len(color_cycle)]
    for i, sex in enumerate(sex_values)
}

for sex, sub in combined.groupby(sex_col):
    sub = sub.sort_values(age_col)
    sex_key = str(sex)
    color = sex_color_map.get(sex_key, None)

    # 1. NN 预测 / 外推：0--70 来自 result_nn_rate_table，71--79 来自 age_grid
    plt.plot(
        sub[age_col],
        sub["pred_rate_per_10000_combined"],
        marker="o",
        linestyle="-",
        linewidth=1.8,
        markersize=3,
        color=color,
        label=f"{sex}：NN预测",
    )

    # 2. 测试集观测：仅 0--70，虚线
    if PLOT_TEST_OBS and obs_rate_col is not None:
        obs_sub = sub[sub["plot_test_observed"]].copy()

        if len(obs_sub) > 0:
            plt.plot(
                obs_sub[age_col],
                obs_sub["observed_rate_per_10000"],
                marker="s",
                linestyle="--",
                linewidth=1.6,
                markersize=3,
                color=color,
                label=f"{sex}：测试集观测",
            )

# 70 岁分界线
if DRAW_AGE_70_LINE:
    plt.axvline(COMPARE_AGE_MAX, linestyle=":", linewidth=1.2)

    ymax = plt.ylim()[1]
    # plt.text(
    #     COMPARE_AGE_MAX,
    #     ymax * 0.95,
    #     "70岁后为外推预测",
    #     rotation=90,
    #     va="top",
    #     ha="right",
    # )

plt.xlabel("年龄")
plt.ylabel("发生率 / 每10000人年")

if SHOW_TITLE:
    plt.title("NN预测与测试集观测对比：70岁后为外推预测")

plt.legend(title="性别")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_FIG, dpi=300)
plt.close()


# ======================
# 9. 输出 Excel
# ======================

combined_renamed = combined.rename(
    columns={
        sex_col: "性别",
        age_col: "年龄",
        policy_col: "保单数",
        "pred_rate_per_10000_combined": "预测发生率_per_10000",
        "pred_lambda": "lambda_pred",
        "pred_p": "p_pred",
        "observed_rate_per_10000": "测试集观测发生率_per_10000",
        "observed_lambda": "lambda_observed_test",
        "observed_p": "p_observed_test",
        "plot_test_observed": "是否画测试集观测点",
        "prediction_source": "预测来源",
    }
)

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
    combined_renamed.to_excel(
        writer,
        sheet_name="combined_single_age",
        index=False,
    )

    combined_renamed[
        combined_renamed["年龄"] <= COMPARE_AGE_MAX
    ].to_excel(
        writer,
        sheet_name="compare_0_70",
        index=False,
    )

    combined_renamed[
        combined_renamed["年龄"] >= FORECAST_AGE_MIN
    ].to_excel(
        writer,
        sheet_name="forecast_71_79",
        index=False,
    )


# ======================
# 10. 控制台输出
# ======================

print(f"已输出图片：{OUT_FIG.resolve()}")
print(f"已输出Excel：{OUT_XLSX.resolve()}")

print("\n图形含义：")
print(f"  0--{COMPARE_AGE_MAX}岁：使用 {RATE_TABLE_CSV} 中的 NN预测，并与测试集观测对比")
print(f"  {FORECAST_AGE_MIN}--{FORECAST_AGE_MAX}岁：使用 {AGE_GRID_PRED_CSV} 中的 NN外推预测")
print(f"  测试集观测虚线只画到 {COMPARE_AGE_MAX} 岁")

print("\n使用的列：")
print(f"  性别列：{sex_col}")
print(f"  年龄列：{age_col}")
print(f"  0--70预测发生率列：{pred_rate_col}")

if obs_rate_col is not None:
    print(f"  测试集观测发生率列：{obs_rate_col}")
else:
    print("  警告：没有找到测试集观测发生率列，因此不会画测试集观测虚线。")

print(f"  71--79外推发生率列：{grid_pred_rate_col}")

if obs_rate_col is not None:
    total_obs_points = before70[
        before70["observed_rate_per_10000"].notna()
    ].shape[0]

    plotted_obs_points = before70["plot_test_observed"].sum()

    print("\n测试集观测虚线绘图检查：")
    print(f"  0--70 岁可用测试集观测点数：{total_obs_points}")
    print(f"  最终实际画出的测试集观测点数：{plotted_obs_points}")

    if total_obs_points > plotted_obs_points:
        print(f"  因样本数/暴露数不足被过滤的点数：{total_obs_points - plotted_obs_points}")