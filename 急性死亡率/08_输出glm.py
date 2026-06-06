# -*- coding: utf-8 -*-
"""
process_glm_rate_table_train_val_test_exposure.py

当前口径：
1. 单岁表 single_age：直接从 GLM 结果表 result_glm_rate_table.csv 提取训练集结果：
   - 保单数 = train_policy_count
   - lambda = train_pred_rate_per_10000 / 10000
   - p = 1 - exp(-lambda)

2. 5 岁年龄组表 five_year：
   - 仍使用单岁表中的训练集 lambda；
   - 不读取单独的全量 person-period 文件；
   - 改为从三个切分后的 person-period 文件逐块汇总全样本加权暴露人年：

       person_period_train.csv
       person_period_val.csv
       person_period_test.csv

   - 按“性别 + 单岁年龄”把三个文件的 weighted_exposure 加总，拼出全样本暴露权重；
   - 用全样本加权暴露人年对单岁 lambda 加权平均：

       lambda_{g,A} = sum_{a in A} E^{train+val+test}_{g,a} * lambda^{train}_{g,a}
                      / sum_{a in A} E^{train+val+test}_{g,a}

       p_{g,A} = 1 - exp(-lambda_{g,A})

3. 保单数口径：
   - 单岁表：训练集保单数 train_policy_count；
   - 5 岁表：组内训练集保单数求和。

4. train/val/test 文件中的暴露人年：
   - 默认使用 weighted_exposure；
   - 若你的文件列名不同，可修改 EXPOSURE_COL 或 EXPOSURE_CANDIDATES。

注意：
   - GLM 表文件名写作 result_glm_rate_table.csv，不带 “(1)”。
   - train 文件较大，因此 person-period 文件采用 chunksize 分块读取，不会一次性拼接全量明细。

输出：
   - glm_rate_by_sex_age.png
   - glm_rate_summary.xlsx
     * single_age：单岁训练集保单数、训练集 lambda、p、全样本暴露权重
     * five_year：5 岁年龄组，全样本暴露加权后的 lambda、p
     * exposure_by_age：train/val/test 三个文件汇总出的单岁全样本暴露人年
     * exposure_source_check：三个来源文件的读取与暴露汇总检查
     * obs_plot_check：测试集观测点绘图检查
     * source_info：口径说明
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================
# 1. 路径设置
# ======================

# GLM 单岁结果表：注意这里文件名不带 “(1)”
INPUT_RATE_TABLE = Path("result_glm_rate_table.csv")

# 三个切分后的 person-period 明细表，用于拼出全样本暴露人年
# 注意：train 文件很大，下面会按 chunksize 分块读取，不会一次性读入内存。
INPUT_PERSON_PERIOD_FILES = [
    Path("person_period_train.csv"),
    Path("person_period_val.csv"),
    Path("person_period_test.csv"),
]

OUT_FIG = Path("glm_rate_by_sex_age.png")
OUT_XLSX = Path("glm_rate_summary.xlsx")


# ======================
# 2. 列名设置
# ======================

SEX_CANDIDATES = ["性别", "sex"]
AGE_CANDIDATES = ["age_range", "年龄", "age", "age_left"]

# GLM 表中的训练集保单数和训练集预测发生率
TRAIN_POLICY_COL = "train_policy_count"
TRAIN_RATE_PER_10000_COL = "train_pred_rate_per_10000"

# train/val/test 文件中用来作为 5 岁合并权重的暴露人年列
# 一般就是 weighted_exposure
EXPOSURE_COL = "weighted_exposure"

# 如果列名有细微变化，会按这个顺序自动寻找。
EXPOSURE_CANDIDATES = [
    EXPOSURE_COL,
    "weighted_exposure",
    "weighted_exp",
    "exposure",
]

# train 文件较大，分块汇总；如内存充足可适当调大。
PERSON_PERIOD_CHUNKSIZE = 500_000


# ======================
# 3. 图形控制参数
# ======================

PLOT_TEST_OBS = True
TEST_OBS_AGE_MIN = 0
TEST_OBS_AGE_MAX = 72
MIN_TEST_POLICY_COUNT_FOR_OBS = 50
MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS = None
DRAW_AGE_70_LINE = True


# ======================
# 4. 5 岁年龄组控制参数
# ======================

FIVE_YEAR_AGE_MIN = 30
FIVE_YEAR_AGE_MAX = 79
FIVE_YEAR_STEP = 5

# 是否强制输出完整年龄段。True 时即使 75-79 没有单岁数据，也会输出空行并在缺失年龄中标记。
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


def first_existing(candidates: list[str], columns, name: str) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise ValueError(f"找不到{name}列，候选列名为：{candidates}；当前列名为：{list(columns)}")


def to_numeric_safe(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_age_series(s: pd.Series) -> pd.Series:
    """将 30、'30'、'30.0' 这类单岁年龄统一转成数值。"""
    return pd.to_numeric(s, errors="coerce")


def make_age_groups(age_min: int, age_max: int, step: int) -> tuple[list[int], list[str]]:
    """生成 [30,35,...,80] 和 ['30-34',...,'75-79']。"""
    edges = list(range(age_min, age_max + 2, step))
    if edges[-1] <= age_max:
        edges.append(edges[-1] + step)
    labels = [f"{a}-{a + step - 1}" for a in edges[:-1]]
    return edges, labels


def ages_in_group(label: str) -> list[int]:
    left, right = label.split("-")
    return list(range(int(left), int(right) + 1))


# ======================
# 6. GLM 表：构造单岁训练集 lambda / p
# ======================

def build_single_age_from_rate_table(path: Path) -> pd.DataFrame:
    """
    从 result_glm_rate_table.csv 提取单岁表。

    这里不再用其他样本重新计算 lambda，直接使用训练集给出的：
        lambda = train_pred_rate_per_10000 / 10000
        p      = 1 - exp(-lambda)
    """
    df = read_table_smart(path)
    df.columns = df.columns.astype(str).str.strip()

    sex_col = first_existing(SEX_CANDIDATES, df.columns, "性别")
    age_col = first_existing(AGE_CANDIDATES, df.columns, "年龄")

    required_cols = [TRAIN_POLICY_COL, TRAIN_RATE_PER_10000_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "GLM 表缺少必要列：" + ", ".join(missing)
            + f"；当前列名为：{list(df.columns)}"
        )

    out = df.copy()
    out[age_col] = clean_age_series(out[age_col])
    out[TRAIN_POLICY_COL] = to_numeric_safe(out[TRAIN_POLICY_COL])
    out[TRAIN_RATE_PER_10000_COL] = to_numeric_safe(out[TRAIN_RATE_PER_10000_COL])

    out = out.dropna(subset=[sex_col, age_col, TRAIN_RATE_PER_10000_COL]).copy()
    out[age_col] = out[age_col].astype(int)

    single = pd.DataFrame({
        "性别": out[sex_col].astype(str),
        "年龄": out[age_col],
        "保单数": out[TRAIN_POLICY_COL],
        "lambda": out[TRAIN_RATE_PER_10000_COL] / 10000.0,
    })
    single["p"] = 1.0 - np.exp(-single["lambda"])
    single["rate_per_10000"] = single["lambda"] * 10000.0

    # 保留一些训练集 / 测试集检查列，方便回看；没有则填空
    optional_map = {
        "train_weighted_exposure": "训练集加权暴露人年",
        "train_observed_claim_count": "训练集观测发生数",
        "train_pred_claim_count": "训练集预测发生数",
        "train_observed_rate_per_10000": "训练集观测发生率_per_10000",
        "train_pred_rate_per_10000": "训练集预测发生率_per_10000",
        "test_policy_count": "测试集保单数",
        "test_weighted_exposure": "测试集加权暴露人年",
        "test_observed_claim_count": "测试集观测发生数",
        "test_pred_claim_count": "测试集预测发生数",
        "test_observed_rate_per_10000": "测试集观测发生率_per_10000",
        "test_pred_rate_per_10000": "测试集预测发生率_per_10000",
        "OE_ratio": "测试集OE_ratio",
    }
    for old_col, new_col in optional_map.items():
        if old_col in out.columns:
            single[new_col] = to_numeric_safe(out[old_col]).to_numpy()
        else:
            single[new_col] = np.nan

    single = single.sort_values(["性别", "年龄"]).reset_index(drop=True)
    return single


# ======================
# 7. 三个 person-period 文件：逐块汇总每岁全样本暴露人年
# ======================

def _detect_csv_encoding(path: Path) -> str:
    """为 csv 文件自动选择一个可读编码。"""
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            pd.read_csv(path, encoding=enc, nrows=5)
            return enc
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "_detect_csv_encoding",
        b"",
        0,
        1,
        f"无法识别文件编码：{path}",
    )


def _pick_columns_from_probe(probe: pd.DataFrame, path: Path) -> tuple[str, str, str]:
    """
    根据文件前几行探测性别、年龄和暴露人年列。
    返回原始列名，便于 read_csv(usecols=...) 只读取必要列。
    """
    raw_columns = list(probe.columns)
    stripped_to_raw = {str(c).strip(): c for c in raw_columns}
    stripped_columns = list(stripped_to_raw.keys())

    sex_key = first_existing(SEX_CANDIDATES, stripped_columns, "性别")
    age_key = first_existing(AGE_CANDIDATES, stripped_columns, "年龄")
    exposure_key = first_existing(EXPOSURE_CANDIDATES, stripped_columns, "暴露人年")

    if exposure_key != EXPOSURE_COL:
        print(f"注意：{path.name} 中未优先使用 {EXPOSURE_COL}，实际使用列：{exposure_key}")

    return stripped_to_raw[sex_key], stripped_to_raw[age_key], stripped_to_raw[exposure_key]


def _aggregate_one_person_period_file(path: Path) -> tuple[pd.DataFrame, dict]:
    """
    对单个 person-period 文件按 性别 + 单岁年龄 汇总暴露人年。
    csv 文件使用 chunksize 分块处理，适合较大的 train 文件。
    """
    if not path.exists():
        raise FileNotFoundError(f"找不到 person-period 文件：{path.resolve()}")

    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        probe = pd.read_excel(path, nrows=5)
        sex_col, age_col, exposure_col = _pick_columns_from_probe(probe, path)

        df = pd.read_excel(path, usecols=[sex_col, age_col, exposure_col])
        df = df.rename(columns={sex_col: "性别", age_col: "年龄", exposure_col: "__exposure__"})
        df["年龄"] = clean_age_series(df["年龄"])
        df["__exposure__"] = to_numeric_safe(df["__exposure__"])
        df = df.dropna(subset=["性别", "年龄", "__exposure__"]).copy()
        df["年龄"] = df["年龄"].astype(int)

        agg = (
            df.groupby(["性别", "年龄"], observed=False)["__exposure__"]
            .sum()
            .reset_index()
            .rename(columns={"__exposure__": "全样本加权暴露人年"})
        )

        info = {
            "来源文件": path.name,
            "读取方式": "excel一次读取",
            "使用性别列": str(sex_col),
            "使用年龄列": str(age_col),
            "使用暴露列": str(exposure_col),
            "有效行数": int(len(df)),
            "年龄最小值": int(df["年龄"].min()) if len(df) else np.nan,
            "年龄最大值": int(df["年龄"].max()) if len(df) else np.nan,
            "暴露人年合计": float(df["__exposure__"].sum()) if len(df) else 0.0,
        }
        return agg, info

    enc = _detect_csv_encoding(path)
    probe = pd.read_csv(path, encoding=enc, nrows=5)
    sex_col, age_col, exposure_col = _pick_columns_from_probe(probe, path)

    parts = []
    n_valid_total = 0
    exposure_total = 0.0
    age_min = None
    age_max = None

    reader = pd.read_csv(
        path,
        encoding=enc,
        usecols=[sex_col, age_col, exposure_col],
        chunksize=PERSON_PERIOD_CHUNKSIZE,
    )

    for chunk in reader:
        chunk = chunk.rename(columns={sex_col: "性别", age_col: "年龄", exposure_col: "__exposure__"})
        chunk["年龄"] = clean_age_series(chunk["年龄"])
        chunk["__exposure__"] = to_numeric_safe(chunk["__exposure__"])
        chunk = chunk.dropna(subset=["性别", "年龄", "__exposure__"]).copy()
        if len(chunk) == 0:
            continue

        chunk["年龄"] = chunk["年龄"].astype(int)
        n_valid_total += int(len(chunk))
        exposure_total += float(chunk["__exposure__"].sum())
        cur_min = int(chunk["年龄"].min())
        cur_max = int(chunk["年龄"].max())
        age_min = cur_min if age_min is None else min(age_min, cur_min)
        age_max = cur_max if age_max is None else max(age_max, cur_max)

        part = (
            chunk.groupby(["性别", "年龄"], observed=False)["__exposure__"]
            .sum()
            .reset_index()
            .rename(columns={"__exposure__": "全样本加权暴露人年"})
        )
        parts.append(part)

    if len(parts) == 0:
        agg = pd.DataFrame(columns=["性别", "年龄", "全样本加权暴露人年"])
    else:
        agg = (
            pd.concat(parts, ignore_index=True)
            .groupby(["性别", "年龄"], observed=False)["全样本加权暴露人年"]
            .sum()
            .reset_index()
        )

    info = {
        "来源文件": path.name,
        "读取方式": f"csv分块读取，chunksize={PERSON_PERIOD_CHUNKSIZE}",
        "使用性别列": str(sex_col),
        "使用年龄列": str(age_col),
        "使用暴露列": str(exposure_col),
        "有效行数": n_valid_total,
        "年龄最小值": age_min if age_min is not None else np.nan,
        "年龄最大值": age_max if age_max is not None else np.nan,
        "暴露人年合计": exposure_total,
    }
    return agg, info


def build_merged_exposure_by_age(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    从 train / val / test 三个切分后的 person-period 文件拼出全样本暴露人年。
    返回：
      1. merged_exposure_by_age：按 性别 + 年龄 汇总后的全样本暴露人年；
      2. source_check：每个来源文件的读取检查信息。
    """
    if len(paths) == 0:
        raise ValueError("INPUT_PERSON_PERIOD_FILES 不能为空。")

    parts = []
    info_rows = []

    for path in paths:
        agg, info = _aggregate_one_person_period_file(path)
        parts.append(agg)
        info_rows.append(info)
        print(
            f"已汇总 {path.name}：有效行数={info['有效行数']}，"
            f"暴露人年合计={info['暴露人年合计']:.6f}"
        )

    exposure = (
        pd.concat(parts, ignore_index=True)
        .groupby(["性别", "年龄"], observed=False)["全样本加权暴露人年"]
        .sum()
        .reset_index()
        .sort_values(["性别", "年龄"])
        .reset_index(drop=True)
    )

    source_check = pd.DataFrame(info_rows)
    total_row = {
        "来源文件": "合计",
        "读取方式": "train + val + test",
        "使用性别列": "",
        "使用年龄列": "",
        "使用暴露列": EXPOSURE_COL,
        "有效行数": int(source_check["有效行数"].sum()) if len(source_check) else 0,
        "年龄最小值": int(source_check["年龄最小值"].min()) if len(source_check) else np.nan,
        "年龄最大值": int(source_check["年龄最大值"].max()) if len(source_check) else np.nan,
        "暴露人年合计": float(source_check["暴露人年合计"].sum()) if len(source_check) else 0.0,
    }
    source_check = pd.concat([source_check, pd.DataFrame([total_row])], ignore_index=True)

    return exposure, source_check


# ======================
# 8. 5 岁年龄组合并
# ======================

def make_five_year_table(work: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    用全样本暴露人年对训练集单岁 lambda 加权，得到 5 岁年龄组 lambda / p。
    同时返回 missing_check，检查每个年龄组实际用了哪些单岁年龄。
    """
    edges, labels = make_age_groups(FIVE_YEAR_AGE_MIN, FIVE_YEAR_AGE_MAX, FIVE_YEAR_STEP)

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

    rows = []
    missing_rows = []

    sex_values = sorted(work["性别"].dropna().astype(str).unique())

    if KEEP_EMPTY_FIVE_YEAR_GROUPS:
        iterator = [(sex, label) for sex in sex_values for label in labels]
    else:
        iterator = list(w[["性别", "年龄段"]].drop_duplicates().itertuples(index=False, name=None))

    for sex_value, age_group in iterator:
        g = w[(w["性别"].astype(str) == str(sex_value)) & (w["年龄段"] == str(age_group))].copy()

        # 只有 lambda 和全样本暴露都非缺失，才参与加权
        g_valid = g.dropna(subset=["lambda", "全样本加权暴露人年"]).copy()
        g_valid = g_valid[g_valid["全样本加权暴露人年"] > 0].copy()

        policy_sum = g["保单数"].sum(min_count=1) if len(g) > 0 else np.nan
        exposure_sum = g_valid["全样本加权暴露人年"].sum() if len(g_valid) > 0 else 0.0

        if exposure_sum > 0:
            lambda_group = (
                g_valid["lambda"] * g_valid["全样本加权暴露人年"]
            ).sum() / exposure_sum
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
            "全样本加权暴露人年": exposure_sum if exposure_sum > 0 else np.nan,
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
# 9. 测试集观测点过滤和画图
# ======================

def mark_test_observed_points(work: pd.DataFrame) -> pd.DataFrame:
    work = work.copy()
    work["是否画测试集观测点"] = False

    obs_col = "测试集观测发生率_per_10000"
    if not PLOT_TEST_OBS or obs_col not in work.columns:
        return work

    keep_index = []
    for _, sub in work.groupby("性别", observed=False):
        obs_sub = sub[
            (sub["年龄"] >= TEST_OBS_AGE_MIN)
            & (sub["年龄"] <= TEST_OBS_AGE_MAX)
            & sub[obs_col].notna()
        ].copy()

        if (
            MIN_TEST_POLICY_COUNT_FOR_OBS is not None
            and MIN_TEST_POLICY_COUNT_FOR_OBS > 0
            and "测试集保单数" in obs_sub.columns
        ):
            obs_sub = obs_sub[
                obs_sub["测试集保单数"].fillna(-np.inf) >= MIN_TEST_POLICY_COUNT_FOR_OBS
            ].copy()

        if (
            MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS is not None
            and MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS > 0
            and "测试集加权暴露人年" in obs_sub.columns
        ):
            obs_sub = obs_sub[
                obs_sub["测试集加权暴露人年"].fillna(-np.inf)
                >= MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS
            ].copy()

        keep_index.extend(obs_sub.index.tolist())

    work.loc[keep_index, "是否画测试集观测点"] = True
    return work


def plot_rate_by_sex_age(work: pd.DataFrame) -> None:
    """
    实线：GLM 表训练集给出的单岁 lambda；
    虚线：测试集观测发生率，仅用于对比。
    """
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang SC",
        "SimHei",
        "Microsoft YaHei",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(9, 5))

    sex_values = list(work["性别"].dropna().astype(str).sort_values().unique())
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [None])
    sex_color_map = {
        sex: color_cycle[i % len(color_cycle)]
        for i, sex in enumerate(sex_values)
    }

    for sex, sub in work.groupby("性别", observed=False):
        sub = sub.sort_values("年龄")
        sex_key = str(sex)
        color = sex_color_map.get(sex_key, None)

        plt.plot(
            sub["年龄"],
            sub["rate_per_10000"],
            marker="o",
            linestyle="-",
            linewidth=1.8,
            markersize=3,
            color=color,
            label=f"{sex} GLM预测",
        )

        obs_col = "测试集观测发生率_per_10000"
        if PLOT_TEST_OBS and obs_col in sub.columns:
            obs_sub = sub[sub["是否画测试集观测点"]].copy()
            if len(obs_sub) > 0:
                plt.plot(
                    obs_sub["年龄"],
                    obs_sub[obs_col],
                    marker="s",
                    linestyle="--",
                    linewidth=1.6,
                    markersize=3,
                    color=color,
                    label=f"{sex} 测试集观测",
                )

    if DRAW_AGE_70_LINE:
        plt.axvline(70, linestyle=":", linewidth=1.2)
        ymax = plt.ylim()[1]
        plt.text(70, ymax * 0.95, "70岁", rotation=90, va="top", ha="right")

    plt.xlabel("年龄")
    plt.ylabel("发生率 / 每10000人年")
    plt.legend(title="性别")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300)
    plt.close()


# ======================
# 10. 主流程
# ======================

def main() -> None:
    # 1. 单岁表：GLM 表中的训练集保单数、训练集 lambda、p
    single_age_base = build_single_age_from_rate_table(INPUT_RATE_TABLE)

    # 2. 每岁全样本暴露人年：由 train / val / test 三个 person-period 文件逐块汇总
    merged_exposure_by_age, exposure_source_check = build_merged_exposure_by_age(INPUT_PERSON_PERIOD_FILES)

    # 3. 合并：单岁 lambda 仍来自 GLM 表；全样本暴露只作为 5 岁合并权重
    work = single_age_base.merge(
        merged_exposure_by_age,
        on=["性别", "年龄"],
        how="left",
    )
    work = work.sort_values(["性别", "年龄"]).reset_index(drop=True)

    # 4. 测试集观测点仅用于画图检查
    work = mark_test_observed_points(work)

    # 5. 5 岁年龄组：全样本暴露加权训练集单岁 lambda
    five_year, missing_check = make_five_year_table(work)

    # 6. 画图
    plot_rate_by_sex_age(work)

    # 7. 输出 Excel
    single_age_cols = [
        "性别",
        "年龄",
        "保单数",
        "全样本加权暴露人年",
        "lambda",
        "p",
        "rate_per_10000",
        "训练集加权暴露人年",
        "训练集观测发生数",
        "训练集预测发生数",
        "训练集观测发生率_per_10000",
        "训练集预测发生率_per_10000",
        "测试集保单数",
        "测试集加权暴露人年",
        "测试集观测发生数",
        "测试集预测发生数",
        "测试集观测发生率_per_10000",
        "测试集预测发生率_per_10000",
        "测试集OE_ratio",
        "是否画测试集观测点",
    ]
    single_age = work[single_age_cols].copy()

    obs_plot_check = work[[
        "性别",
        "年龄",
        "测试集观测发生率_per_10000",
        "测试集预测发生率_per_10000",
        "测试集保单数",
        "测试集加权暴露人年",
        "测试集观测发生数",
        "测试集预测发生数",
        "是否画测试集观测点",
    ]].copy()

    person_period_files_text = ", ".join(p.name for p in INPUT_PERSON_PERIOD_FILES)
    source_info = pd.DataFrame({
        "项目": [
            "单岁保单数来源",
            "单岁lambda来源",
            "单岁p计算",
            "5岁权重来源",
            "5岁lambda计算",
            "5岁p计算",
            "GLM表",
            "person-period表",
            "5岁年龄组范围",
            "测试集观测用途",
        ],
        "说明": [
            f"GLM表 {INPUT_RATE_TABLE.name} 的 {TRAIN_POLICY_COL}",
            f"GLM表 {INPUT_RATE_TABLE.name} 的 {TRAIN_RATE_PER_10000_COL} / 10000",
            "p = 1 - exp(-lambda)",
            f"三个 person-period 文件按 性别+年龄 汇总 {EXPOSURE_COL}：{person_period_files_text}",
            "sum(全样本加权暴露人年 * 单岁训练集lambda) / sum(全样本加权暴露人年)",
            "p = 1 - exp(-lambda_5年组)",
            str(INPUT_RATE_TABLE.resolve()),
            "; ".join(str(p.resolve()) for p in INPUT_PERSON_PERIOD_FILES),
            f"{FIVE_YEAR_AGE_MIN}-{FIVE_YEAR_AGE_MAX}，每 {FIVE_YEAR_STEP} 岁一组",
            "仅用于图中虚线和 obs_plot_check，不参与 single_age/five_year 的最终 lambda/p 计算",
        ],
    })

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        single_age.to_excel(writer, sheet_name="single_age", index=False)
        five_year.to_excel(writer, sheet_name="five_year", index=False)
        merged_exposure_by_age.to_excel(writer, sheet_name="exposure_by_age", index=False)
        exposure_source_check.to_excel(writer, sheet_name="exposure_source_check", index=False)
        missing_check.to_excel(writer, sheet_name="five_year_missing_check", index=False)
        obs_plot_check.to_excel(writer, sheet_name="obs_plot_check", index=False)
        source_info.to_excel(writer, sheet_name="source_info", index=False)

    # 8. 控制台输出
    print(f"已输出图片：{OUT_FIG.resolve()}")
    print(f"已输出Excel：{OUT_XLSX.resolve()}")
    print("\n当前最终口径：")
    print(f"  单岁保单数 = {TRAIN_POLICY_COL}，来自 GLM 表。")
    print(f"  单岁 lambda = {TRAIN_RATE_PER_10000_COL} / 10000，来自 GLM 训练集结果。")
    print("  单岁 p = 1 - exp(-lambda)。")
    print(f"  5岁合并权重 = train / val / test 三个 person-period 文件按性别和单岁年龄汇总的 {EXPOSURE_COL}。")
    print("  5岁 lambda = sum(全样本暴露人年 * 单岁训练集lambda) / sum(全样本暴露人年)。")

    if len(missing_check) > 0:
        incomplete = missing_check[~missing_check["是否完整"]]
        if len(incomplete) > 0:
            print("\n注意：以下 5 岁年龄组存在缺失单岁年龄，已在 five_year_missing_check 中列出：")
            print(incomplete[["性别", "年龄段", "缺失年龄"]].to_string(index=False))

    total_obs_points = work[
        (work["年龄"] >= TEST_OBS_AGE_MIN)
        & (work["年龄"] <= TEST_OBS_AGE_MAX)
        & work["测试集观测发生率_per_10000"].notna()
    ].shape[0]
    plotted_obs_points = int(work["是否画测试集观测点"].sum())
    print("\n测试集观测虚线绘图设置：")
    print(f"  是否画测试集观测虚线：{PLOT_TEST_OBS}")
    print(f"  测试集观测年龄范围：{TEST_OBS_AGE_MIN}--{TEST_OBS_AGE_MAX}")
    print(f"  最小测试集保单数：{MIN_TEST_POLICY_COUNT_FOR_OBS}")
    print(f"  最小测试集加权暴露：{MIN_TEST_WEIGHTED_EXPOSURE_FOR_OBS}")
    print(f"  年龄范围内可用测试集观测点数：{total_obs_points}")
    print(f"  最终实际画出的测试集观测点数：{plotted_obs_points}")


if __name__ == "__main__":
    main()
