# -*- coding: utf-8 -*-
"""
process_frequency_sequela_rate_train_lambda_all_exposure.py

后遗症率 Frequency 结果整理脚本。

当前口径：
1. 单岁表 single_age：
   - 直接从训练集 Frequency 结果表 result_frequency_rate_table.csv 提取；
   - 保单数 = train_policy_count；
   - lambda 优先使用 lambda_hat；
   - 若没有 lambda_hat，则使用 rate_per_10000 / 10000；
   - p = 1 - exp(-lambda)。

2. 5 岁年龄组表 five_year：
   - 单岁 lambda 仍来自训练集 Frequency 结果表；
   - 用 person_period_all.csv 按“性别 + 单岁年龄”汇总出的全样本加权暴露人年作为权重；
   - 对单岁 lambda 做全样本暴露加权：

       lambda_{g,A}
       =
       sum_{a in A} E^{all}_{g,a} * lambda_{g,a}^{train}
       /
       sum_{a in A} E^{all}_{g,a}

       p_{g,A} = 1 - exp(-lambda_{g,A})

3. 输出：
   - sequela_frequency_rate_by_sex_age.png
   - sequela_frequency_rate_summary.xlsx
     * single_age
     * five_year
     * all_exposure_by_age
     * five_year_missing_check
     * source_info
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================
# 1. 路径设置
# ======================

# 第一个文件：Frequency 后遗症率训练集结果表
INPUT_RATE_TABLE = Path("result_frequency_rate_table.csv")

# 第二个文件：全集 person-period 明细表，用于 5 岁年龄组合并权重
INPUT_PERSON_PERIOD_ALL = Path("person_period_all.csv")

OUT_FIG = Path("sequela_frequency_rate_by_sex_age.png")
OUT_XLSX = Path("sequela_frequency_rate_summary.xlsx")


# ======================
# 2. 列名设置
# ======================

SEX_CANDIDATES = ["性别", "sex", "gender"]
AGE_CANDIDATES = ["age_range", "年龄", "age", "age_left"]

TRAIN_POLICY_COL = "train_policy_count"
TRAIN_EXPOSURE_COL = "train_weighted_exposure"
TRAIN_CLAIM_COL = "train_weighted_claim_count"

# 单岁 lambda 优先使用 lambda_hat；如果没有，就使用 rate_per_10000 / 10000
LAMBDA_COL_CANDIDATES = ["lambda_hat", "lambda", "train_lambda"]
RATE_PER_10000_COL_CANDIDATES = [
    "rate_per_10000",
    "train_pred_rate_per_10000",
    "train_observed_rate_per_10000",
]

# person_period_all.csv 里的全样本暴露列
ALL_EXPOSURE_COL = "weighted_exposure"


# ======================
# 3. 图形参数
# ======================

PLOT_AGE_MIN = 30
PLOT_AGE_MAX = 79

X_AXIS_MIN = 30
X_AXIS_MAX = 82
X_TICK_STEP = 5

DRAW_AGE_70_LINE = True


# ======================
# 4. 5 岁年龄组参数
# ======================

FIVE_YEAR_AGE_MIN = 30
FIVE_YEAR_AGE_MAX = 79
FIVE_YEAR_STEP = 5

KEEP_EMPTY_FIVE_YEAR_GROUPS = True


# ======================
# 5. 通用工具函数
# ======================

def read_table_smart(path: Path) -> pd.DataFrame:
    """兼容 csv / xlsx，并自动尝试常见 csv 编码。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到文件：{path.resolve()}")

    suffix = path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "read_table_smart",
        b"",
        0,
        1,
        f"无法识别文件编码：{path}",
    )


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return df


def first_existing(candidates: list[str], columns, name: str) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise ValueError(
        f"找不到{name}列。\n"
        f"候选列名为：{candidates}\n"
        f"当前文件实际列名为：{list(columns)}"
    )


def optional_existing(candidates: list[str], columns) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    return None


def to_numeric_safe(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_age_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def make_age_groups(age_min: int, age_max: int, step: int) -> tuple[list[int], list[str]]:
    edges = list(range(age_min, age_max + 2, step))
    if edges[-1] <= age_max:
        edges.append(edges[-1] + step)
    labels = [f"{a}-{a + step - 1}" for a in edges[:-1]]
    return edges, labels


def ages_in_group(label: str) -> list[int]:
    left, right = label.split("-")
    return list(range(int(left), int(right) + 1))


# ======================
# 6. 从训练集 Frequency 表构造单岁结果
# ======================

def build_single_age_from_frequency_table(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    df = read_table_smart(path)
    df = clean_columns(df)

    sex_col = first_existing(SEX_CANDIDATES, df.columns, "性别")
    age_col = first_existing(AGE_CANDIDATES, df.columns, "年龄")

    required_cols = [TRAIN_POLICY_COL]
    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(
            "Frequency 结果表缺少必要列："
            + ", ".join(missing_required)
            + f"\n当前列名为：{list(df.columns)}"
        )

    lambda_col = optional_existing(LAMBDA_COL_CANDIDATES, df.columns)
    rate_col = optional_existing(RATE_PER_10000_COL_CANDIDATES, df.columns)

    if lambda_col is None and rate_col is None:
        raise ValueError(
            "Frequency 结果表中既找不到 lambda 列，也找不到 rate_per_10000 列。\n"
            f"lambda 候选列：{LAMBDA_COL_CANDIDATES}\n"
            f"rate 候选列：{RATE_PER_10000_COL_CANDIDATES}\n"
            f"当前列名为：{list(df.columns)}"
        )

    work = df.copy()
    work[age_col] = clean_age_series(work[age_col])
    work[TRAIN_POLICY_COL] = to_numeric_safe(work[TRAIN_POLICY_COL])

    if lambda_col is not None:
        work[lambda_col] = to_numeric_safe(work[lambda_col])
        work["__lambda__"] = work[lambda_col]
        lambda_source = lambda_col
    else:
        work[rate_col] = to_numeric_safe(work[rate_col])
        work["__lambda__"] = work[rate_col] / 10000.0
        lambda_source = f"{rate_col} / 10000"

    work = work.dropna(subset=[sex_col, age_col, TRAIN_POLICY_COL, "__lambda__"]).copy()
    work[age_col] = work[age_col].astype(int)

    single = pd.DataFrame({
        "性别": work[sex_col].astype(str),
        "年龄": work[age_col],
        "保单数": work[TRAIN_POLICY_COL],
        "lambda": work["__lambda__"],
    })

    single["p"] = 1.0 - np.exp(-single["lambda"])
    single["rate_per_10000"] = single["lambda"] * 10000.0

    if TRAIN_EXPOSURE_COL in work.columns:
        single["训练集加权暴露人年"] = to_numeric_safe(work[TRAIN_EXPOSURE_COL]).to_numpy()
    else:
        single["训练集加权暴露人年"] = np.nan

    if TRAIN_CLAIM_COL in work.columns:
        single["训练集后遗症人数"] = to_numeric_safe(work[TRAIN_CLAIM_COL]).to_numpy()
    else:
        single["训练集后遗症人数"] = np.nan

    if "train_n_segments" in work.columns:
        single["训练集分段数"] = to_numeric_safe(work["train_n_segments"]).to_numpy()
    else:
        single["训练集分段数"] = np.nan

    if "train_n_persons" in work.columns:
        single["训练集人数"] = to_numeric_safe(work["train_n_persons"]).to_numpy()
    else:
        single["训练集人数"] = np.nan

    single = single.sort_values(["性别", "年龄"]).reset_index(drop=True)

    used_cols = {
        "sex_col": sex_col,
        "age_col": age_col,
        "policy_col": TRAIN_POLICY_COL,
        "lambda_source": lambda_source,
        "train_exposure_col": TRAIN_EXPOSURE_COL if TRAIN_EXPOSURE_COL in work.columns else "",
        "train_claim_col": TRAIN_CLAIM_COL if TRAIN_CLAIM_COL in work.columns else "",
    }

    return single, used_cols


# ======================
# 7. 从 person_period_all 汇总全样本暴露人年
# ======================

def build_all_exposure_by_age(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    df = read_table_smart(path)
    df = clean_columns(df)

    sex_col = first_existing(SEX_CANDIDATES, df.columns, "性别")
    age_col = first_existing(AGE_CANDIDATES, df.columns, "年龄")

    if ALL_EXPOSURE_COL not in df.columns:
        raise ValueError(
            f"person_period_all.csv 缺少全样本暴露列 {ALL_EXPOSURE_COL}。\n"
            f"当前列名为：{list(df.columns)}"
        )

    work = df[[sex_col, age_col, ALL_EXPOSURE_COL]].copy()
    work[age_col] = clean_age_series(work[age_col])
    work[ALL_EXPOSURE_COL] = to_numeric_safe(work[ALL_EXPOSURE_COL])
    work = work.dropna(subset=[sex_col, age_col, ALL_EXPOSURE_COL]).copy()
    work[age_col] = work[age_col].astype(int)

    all_exposure_by_age = (
        work
        .groupby([sex_col, age_col], observed=False)
        .agg(全样本加权暴露人年=(ALL_EXPOSURE_COL, "sum"))
        .reset_index()
        .rename(columns={sex_col: "性别", age_col: "年龄"})
        .sort_values(["性别", "年龄"])
        .reset_index(drop=True)
    )

    used_cols = {
        "sex_col": sex_col,
        "age_col": age_col,
        "all_exposure_col": ALL_EXPOSURE_COL,
    }

    return all_exposure_by_age, used_cols


# ======================
# 8. 5 岁年龄组合并
# ======================

def make_five_year_table(work: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges, labels = make_age_groups(
        FIVE_YEAR_AGE_MIN,
        FIVE_YEAR_AGE_MAX,
        FIVE_YEAR_STEP,
    )

    w = work[
        (work["年龄"] >= FIVE_YEAR_AGE_MIN)
        & (work["年龄"] <= FIVE_YEAR_AGE_MAX)
    ].copy()

    w["年龄段"] = pd.cut(
        w["年龄"],
        bins=edges,
        right=False,
        labels=labels,
    )
    w = w.dropna(subset=["年龄段"]).copy()
    w["年龄段"] = w["年龄段"].astype(str)

    sex_values = sorted(work["性别"].dropna().astype(str).unique())

    if KEEP_EMPTY_FIVE_YEAR_GROUPS:
        iterator = [(sex, label) for sex in sex_values for label in labels]
    else:
        iterator = list(
            w[["性别", "年龄段"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

    rows = []
    missing_rows = []

    for sex_value, age_group in iterator:
        g = w[
            (w["性别"].astype(str) == str(sex_value))
            & (w["年龄段"] == str(age_group))
        ].copy()

        g_valid = g.dropna(subset=["lambda", "全样本加权暴露人年"]).copy()
        g_valid = g_valid[g_valid["全样本加权暴露人年"] > 0].copy()

        policy_sum = g["保单数"].sum(min_count=1) if len(g) > 0 else np.nan
        train_exposure_sum = (
            g["训练集加权暴露人年"].sum(min_count=1)
            if "训练集加权暴露人年" in g.columns and len(g) > 0
            else np.nan
        )
        train_claim_sum = (
            g["训练集后遗症人数"].sum(min_count=1)
            if "训练集后遗症人数" in g.columns and len(g) > 0
            else np.nan
        )

        all_exposure_sum = (
            g_valid["全样本加权暴露人年"].sum()
            if len(g_valid) > 0
            else 0.0
        )

        if all_exposure_sum > 0:
            lambda_group = (
                g_valid["lambda"] * g_valid["全样本加权暴露人年"]
            ).sum() / all_exposure_sum
            p_group = 1.0 - np.exp(-lambda_group)
        else:
            lambda_group = np.nan
            p_group = np.nan

        expected_ages = ages_in_group(str(age_group))
        used_ages = sorted(g_valid["年龄"].astype(int).unique().tolist())
        missing_ages = [a for a in expected_ages if a not in used_ages]

        rows.append({
            "性别": sex_value,
            "年龄段": age_group,
            "保单数": policy_sum,
            "训练集加权暴露人年": train_exposure_sum,
            "训练集后遗症人数": train_claim_sum,
            "全样本加权暴露人年": all_exposure_sum if all_exposure_sum > 0 else np.nan,
            "lambda": lambda_group,
            "p": p_group,
            "rate_per_10000": lambda_group * 10000.0 if pd.notna(lambda_group) else np.nan,
            "实际参与年龄": ",".join(map(str, used_ages)),
            "缺失年龄": ",".join(map(str, missing_ages)),
        })

        missing_rows.append({
            "性别": sex_value,
            "年龄段": age_group,
            "应有年龄": ",".join(map(str, expected_ages)),
            "实际参与年龄": ",".join(map(str, used_ages)),
            "缺失年龄": ",".join(map(str, missing_ages)),
            "是否完整": len(missing_ages) == 0,
        })

    five_year = pd.DataFrame(rows)
    missing_check = pd.DataFrame(missing_rows)

    return five_year, missing_check


# ======================
# 9. 作图
# ======================

def plot_rate_by_sex_age(work: pd.DataFrame) -> None:
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang SC",
        "SimHei",
        "Microsoft YaHei",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    plot_df = work[
        (work["年龄"] >= PLOT_AGE_MIN)
        & (work["年龄"] <= PLOT_AGE_MAX)
    ].copy()

    plt.figure(figsize=(9, 5))

    sex_values = list(plot_df["性别"].dropna().astype(str).sort_values().unique())
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [None])
    sex_color_map = {
        sex: color_cycle[i % len(color_cycle)]
        for i, sex in enumerate(sex_values)
    }

    for sex, sub in plot_df.groupby("性别", observed=False):
        sub = sub.sort_values("年龄")
        color = sex_color_map.get(str(sex), None)

        plt.plot(
            sub["年龄"],
            sub["rate_per_10000"],
            marker="o",
            linestyle="-",
            linewidth=1.8,
            markersize=3,
            color=color,
            label=f"{sex} Freq预测",
        )

    if DRAW_AGE_70_LINE:
        plt.axvline(70, linestyle=":", linewidth=1.2)
        ymax = plt.ylim()[1]
        plt.text(70, ymax * 0.95, "70岁", rotation=90, va="top", ha="right")

    plt.xlabel("年龄")
    plt.ylabel("后遗症率 / 每10000人年")
    plt.legend(title="性别")
    plt.grid(alpha=0.3)

    plt.xlim(X_AXIS_MIN, X_AXIS_MAX)
    plt.xticks(range(X_AXIS_MIN, X_AXIS_MAX + 1, X_TICK_STEP))

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300)
    plt.close()


# ======================
# 10. 主流程
# ======================

def main() -> None:
    # 1. 单岁表：直接从训练集 Frequency 表提取
    single_age_base, used_rate_cols = build_single_age_from_frequency_table(INPUT_RATE_TABLE)

    # 2. 全样本暴露权重：从 person_period_all 汇总
    all_exposure_by_age, used_exposure_cols = build_all_exposure_by_age(INPUT_PERSON_PERIOD_ALL)

    # 3. 合并：全样本暴露只作为 5 岁组合并权重
    work = single_age_base.merge(
        all_exposure_by_age,
        on=["性别", "年龄"],
        how="left",
    )
    work = work.sort_values(["性别", "年龄"]).reset_index(drop=True)

    # 4. 5 岁组合并
    five_year, missing_check = make_five_year_table(work)

    # 5. 作图
    plot_rate_by_sex_age(work)

    # 6. 口径说明
    source_info = pd.DataFrame({
        "项目": [
            "单岁保单数来源",
            "单岁lambda来源",
            "单岁rate_per_10000计算",
            "单岁p计算",
            "5岁权重来源",
            "5岁lambda计算",
            "5岁p计算",
            "Frequency训练集结果表",
            "全集person-period表",
            "Frequency表实际性别列",
            "Frequency表实际年龄列",
            "Frequency表实际保单数列",
            "Frequency表实际lambda来源",
            "person_period_all实际性别列",
            "person_period_all实际年龄列",
            "person_period_all实际暴露列",
            "5岁年龄组范围",
        ],
        "说明": [
            f"{INPUT_RATE_TABLE.name} 的 {used_rate_cols['policy_col']}",
            f"{INPUT_RATE_TABLE.name} 的 {used_rate_cols['lambda_source']}",
            "rate_per_10000 = lambda * 10000",
            "p = 1 - exp(-lambda)",
            f"{INPUT_PERSON_PERIOD_ALL.name} 按 性别+年龄 汇总 {used_exposure_cols['all_exposure_col']}",
            "sum(全样本加权暴露人年 * 单岁训练集lambda) / sum(全样本加权暴露人年)",
            "p = 1 - exp(-lambda_5岁组)",
            str(INPUT_RATE_TABLE.resolve()),
            str(INPUT_PERSON_PERIOD_ALL.resolve()),
            used_rate_cols["sex_col"],
            used_rate_cols["age_col"],
            used_rate_cols["policy_col"],
            used_rate_cols["lambda_source"],
            used_exposure_cols["sex_col"],
            used_exposure_cols["age_col"],
            used_exposure_cols["all_exposure_col"],
            f"{FIVE_YEAR_AGE_MIN}-{FIVE_YEAR_AGE_MAX}，每 {FIVE_YEAR_STEP} 岁一组",
        ],
    })

    # 7. 输出 Excel
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        work.to_excel(writer, sheet_name="single_age", index=False)
        five_year.to_excel(writer, sheet_name="five_year", index=False)
        all_exposure_by_age.to_excel(writer, sheet_name="all_exposure_by_age", index=False)
        missing_check.to_excel(writer, sheet_name="five_year_missing_check", index=False)
        source_info.to_excel(writer, sheet_name="source_info", index=False)

    # 8. 打印信息
    print(f"已输出图片：{OUT_FIG.resolve()}")
    print(f"已输出Excel：{OUT_XLSX.resolve()}")

    print("\n当前最终口径：")
    print(f"  单岁保单数 = {used_rate_cols['policy_col']}，来自 {INPUT_RATE_TABLE.name}。")
    print(f"  单岁 lambda = {used_rate_cols['lambda_source']}，来自训练集 Frequency 结果。")
    print("  单岁 p = 1 - exp(-lambda)。")
    print(f"  5岁合并权重 = {INPUT_PERSON_PERIOD_ALL.name} 按性别和单岁年龄汇总的 {used_exposure_cols['all_exposure_col']}。")
    print("  5岁 lambda = sum(全样本暴露人年 * 单岁训练集lambda) / sum(全样本暴露人年)。")

    incomplete = missing_check[~missing_check["是否完整"]]
    if len(incomplete) > 0:
        print("\n注意：以下 5 岁年龄组存在缺失单岁年龄，已在 five_year_missing_check 中列出：")
        print(incomplete[["性别", "年龄段", "缺失年龄"]].to_string(index=False))


if __name__ == "__main__":
    main()
