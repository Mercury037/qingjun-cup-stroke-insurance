# -*- coding: utf-8 -*-
"""
process_frequency_test_group_table.py

功能：
1. 读取 result_frequency_test_group_table.csv
2. 画测试集上分性别的后遗症率-age 曲线：
   - 实线：Frequency 预测后遗症率 pred_rate_per_10000
   - 虚线：测试集实际观测后遗症率 observed_rate_per_10000
3. 计算单岁年龄下的 lambda 和年发生概率 p = 1 - exp(-lambda)
4. 输出 xlsx：
   - single_age：单岁年龄结果
   - five_year：5岁年龄组结果

输入：
    result_frequency_test_group_table.csv

输出：
    sequela_frequency_test_rate_by_sex_age.png
    sequela_frequency_test_rate_summary.xlsx
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================
# 1. 路径设置
# ======================

INPUT_CSV = Path("result_frequency_test_group_table.csv")
OUT_FIG = Path("sequela_frequency_test_rate_by_sex_age.png")
OUT_XLSX = Path("sequela_frequency_test_rate_summary.xlsx")


# ======================
# 2. 作图年龄范围设置
# ======================

AGE_MIN = 30
AGE_MAX = 80

X_AXIS_MIN = 30
X_AXIS_MAX = 82


# ======================
# 3. 读取数据
# ======================

def read_csv_smart(path: Path) -> pd.DataFrame:
    """
    自动尝试常见编码，并自动识别分隔符。
    兼容 csv / tsv。
    """
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "read_csv_smart",
        b"",
        0,
        1,
        "无法识别文件编码，请手动指定 encoding。",
    )


df = read_csv_smart(INPUT_CSV)

# 去掉 BOM 和多余空格，防止第一列变成 "\ufeff性别"
df.columns = (
    df.columns
    .astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)


# ======================
# 4. 检查必要列
# ======================

required_cols = [
    "性别",
    "age_range",
    "test_policy_count",
    "test_weighted_exposure",
    "test_weighted_claim_count",
    "pred_weighted_claim_count",
    "observed_rate_per_10000",
    "pred_rate_per_10000",
]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(
        "result_frequency_test_group_table.csv 中缺少以下列：\n"
        + "\n".join(missing_cols)
        + "\n\n当前文件实际列名为：\n"
        + "\n".join(df.columns.astype(str))
    )


# ======================
# 5. 清洗与计算
# ======================

work = df.copy()

num_cols = [
    "age_range",
    "test_policy_count",
    "test_weighted_exposure",
    "test_weighted_claim_count",
    "pred_weighted_claim_count",
    "observed_rate_per_10000",
    "pred_rate_per_10000",
]

if "observed_rate" in work.columns:
    num_cols.append("observed_rate")

if "pred_rate" in work.columns:
    num_cols.append("pred_rate")

if "OE_ratio" in work.columns:
    num_cols.append("OE_ratio")

for col in num_cols:
    work[col] = pd.to_numeric(work[col], errors="coerce")

work = work.dropna(subset=["性别", "age_range"]).copy()
work["age_range"] = work["age_range"].astype(int)

# 只保留需要展示的年龄范围
work = work[
    (work["age_range"] >= AGE_MIN)
    & (work["age_range"] <= AGE_MAX)
].copy()

# lambda = rate / 10000
work["test_observed_lambda"] = work["observed_rate_per_10000"] / 10000.0
work["test_pred_lambda"] = work["pred_rate_per_10000"] / 10000.0

# p = 1 - exp(-lambda)
work["test_observed_p"] = 1.0 - np.exp(-work["test_observed_lambda"])
work["test_pred_p"] = 1.0 - np.exp(-work["test_pred_lambda"])

work = work.sort_values(["性别", "age_range"]).copy()


# ======================
# 6. 画图：预测实线，观测虚线
# ======================

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang SC",
    "SimHei",
    "Microsoft YaHei",
]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(9, 5))

for sex in sorted(work["性别"].dropna().unique()):
    sub = work[work["性别"] == sex].sort_values("age_range")

    # 实线：Frequency 预测后遗症率
    line, = plt.plot(
        sub["age_range"],
        sub["pred_rate_per_10000"],
        marker="o",
        linestyle="-",
        linewidth=1.8,
        markersize=3,
        label=f"{sex}：Freq 预测",
    )

    # 虚线：测试集实际观测后遗症率
    plt.plot(
        sub["age_range"],
        sub["observed_rate_per_10000"],
        marker="o",
        linestyle="--",
        linewidth=1.6,
        markersize=3,
        color=line.get_color(),
        label=f"{sex}：测试集观测",
    )

plt.xlabel("年龄")
plt.ylabel("后遗症率 / 每10000人年")

plt.legend(title="性别")
plt.grid(alpha=0.3)

plt.xlim(X_AXIS_MIN, X_AXIS_MAX)
plt.xticks(range(X_AXIS_MIN, X_AXIS_MAX + 1, 5))

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=300)
plt.close()


# ======================
# 7. 单岁年龄结果
# ======================

single_age = work[
    [
        "性别",
        "age_range",
        "test_policy_count",
        "test_weighted_exposure",
        "test_weighted_claim_count",
        "pred_weighted_claim_count",
        "observed_rate_per_10000",
        "pred_rate_per_10000",
        "test_observed_lambda",
        "test_pred_lambda",
        "test_observed_p",
        "test_pred_p",
    ]
].copy()

single_age = single_age.rename(
    columns={
        "age_range": "年龄",
        "test_policy_count": "测试集保单数",
        "test_weighted_exposure": "测试集加权暴露",
        "test_weighted_claim_count": "测试集实际后遗症人数",
        "pred_weighted_claim_count": "测试集Frequency预测后遗症人数",
        "observed_rate_per_10000": "测试集实际后遗症率_每10000人年",
        "pred_rate_per_10000": "测试集Frequency预测后遗症率_每10000人年",
        "test_observed_lambda": "测试集实际lambda",
        "test_pred_lambda": "测试集Frequency预测lambda",
        "test_observed_p": "测试集实际p",
        "test_pred_p": "测试集Frequency预测p",
    }
)


# ======================
# 8. 5岁年龄组结果：30-34, ..., 75-79
# ======================

age_bins = list(range(30, 85, 5))
age_labels = [f"{a}-{a + 4}" for a in range(30, 80, 5)]

work_5 = work[
    (work["age_range"] >= 30)
    & (work["age_range"] <= 79)
].copy()

work_5["年龄段"] = pd.cut(
    work_5["age_range"],
    bins=age_bins,
    right=False,
    labels=age_labels,
)

work_5 = work_5.dropna(subset=["年龄段"]).copy()


def aggregate_5_year(g: pd.DataFrame) -> pd.Series:
    test_policy_sum = g["test_policy_count"].sum()
    test_exposure_sum = g["test_weighted_exposure"].sum()

    observed_claim_sum = g["test_weighted_claim_count"].sum()
    pred_claim_sum = g["pred_weighted_claim_count"].sum()

    observed_rate = (
        observed_claim_sum / test_exposure_sum * 10000.0
        if test_exposure_sum > 0
        else np.nan
    )

    pred_rate = (
        pred_claim_sum / test_exposure_sum * 10000.0
        if test_exposure_sum > 0
        else np.nan
    )

    observed_lambda = observed_rate / 10000.0
    pred_lambda = pred_rate / 10000.0

    observed_p = 1.0 - np.exp(-observed_lambda)
    pred_p = 1.0 - np.exp(-pred_lambda)

    oe_ratio = (
        observed_claim_sum / pred_claim_sum
        if pred_claim_sum > 0
        else np.nan
    )

    return pd.Series(
        {
            "测试集保单数": test_policy_sum,
            "测试集加权暴露": test_exposure_sum,
            "测试集实际后遗症人数": observed_claim_sum,
            "测试集Frequency预测后遗症人数": pred_claim_sum,
            "测试集实际后遗症率_每10000人年": observed_rate,
            "测试集Frequency预测后遗症率_每10000人年": pred_rate,
            "测试集实际lambda": observed_lambda,
            "测试集Frequency预测lambda": pred_lambda,
            "测试集实际p": observed_p,
            "测试集Frequency预测p": pred_p,
            "OE_ratio": oe_ratio,
        }
    )


five_year = (
    work_5
    .groupby(["性别", "年龄段"], observed=False)
    .apply(aggregate_5_year)
    .reset_index()
)


# ======================
# 9. 输出 Excel
# ======================

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
    single_age.to_excel(writer, sheet_name="single_age", index=False)
    five_year.to_excel(writer, sheet_name="five_year", index=False)


# ======================
# 10. 打印信息
# ======================

print(f"已输出图片：{OUT_FIG.resolve()}")
print(f"已输出Excel：{OUT_XLSX.resolve()}")

print("作图说明：")
print(
    f"  实线：测试集 Frequency 预测后遗症率 pred_rate_per_10000，"
    f"年龄范围 {AGE_MIN}-{AGE_MAX}"
)
print(
    f"  虚线：测试集实际观测后遗症率 observed_rate_per_10000，"
    f"年龄范围 {AGE_MIN}-{AGE_MAX}"
)
print(f"  横轴显示范围：{X_AXIS_MIN}-{X_AXIS_MAX}")