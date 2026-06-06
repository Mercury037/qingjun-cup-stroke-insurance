# -*- coding: utf-8 -*-
"""
13_survival_table_excel.py

作用：
    基于 12_matrix.py 已经输出的 Cox 后遗症死亡转移 kernel，
    计算“首次达到严重后遗症状态后”的累计生存概率表。

本版权重逻辑：
    1. Sheet1 单岁表：
       累计生存概率仍然由 Cox kernel 逐年递推得到；
       单岁“进入后遗症人数/权重”使用 person_period_train.csv 统计。

    2. Sheet2 五岁年龄组表：
       先得到每个单岁进入后遗症年龄的累计生存概率；
       再使用 person_period_all.csv 中每个单岁进入后遗症年龄的总 sample_weight 加权聚合。

注意：
    person_period 文件是一人多行的 period 表，因此统计人数权重时会先按 person_id 去重，
    避免把活得更久、period 行更多的人重复计数。

输入：
    1. cox_transition_kernel_by_age_duration.csv
       来自 12_matrix.py，包含每个 性别 × age_t × duration_year 的 annual_survival_prob。

    2. person_period_train.csv
       用于 Sheet1 单岁表的 train 进入后遗症人数/权重。

    3. person_period_all.csv
       用于 Sheet2 五岁年龄组聚合的 all 单岁人数/权重。

输出：
    cox_post_sequelae_survival_tables.xlsx

    Sheet1:
        单岁进入后遗症年龄的累计生存概率；人数权重来自 train。

    Sheet2:
        五岁年龄组聚合后的累计生存概率；聚合权重来自 all。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def survival_columns(max_years: int) -> list[str]:
    return [f"累计{j}年" for j in range(1, max_years + 1)]


def read_kernel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}。\n"
            "请先运行 12_matrix.py，确保已经输出 cox_transition_kernel_by_age_duration.csv。"
        )

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["性别", "age_t", "duration_year", "from_state"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} 缺少必要列：{missing}")

    df["性别"] = df["性别"].astype(str)
    df["age_t"] = pd.to_numeric(df["age_t"], errors="coerce").astype("Int64")
    df["duration_year"] = df["duration_year"].astype(str)
    df["from_state"] = df["from_state"].astype(str)

    if "annual_survival_prob" in df.columns:
        df["annual_survival_prob"] = pd.to_numeric(
            df["annual_survival_prob"], errors="coerce"
        )
    elif "lambda_hat" in df.columns:
        df["lambda_hat"] = pd.to_numeric(df["lambda_hat"], errors="coerce")
        df["annual_survival_prob"] = np.exp(-df["lambda_hat"])
    else:
        raise ValueError(
            f"{path} 中既没有 annual_survival_prob，也没有 lambda_hat，无法计算生存概率。"
        )

    df = df.dropna(subset=["age_t", "annual_survival_prob"]).copy()
    df["age_t"] = df["age_t"].astype(int)
    df["annual_survival_prob"] = df["annual_survival_prob"].clip(lower=0.0, upper=1.0)

    return df


def make_survival_lookup(kernel: pd.DataFrame) -> dict[tuple[str, int, str, str], float]:
    """
    构造查找表：
        key = (性别, 当前年龄 age_t, duration_year, from_state)
        value = annual_survival_prob
    """
    tab = (
        kernel.groupby(["性别", "age_t", "duration_year", "from_state"], observed=False)
        .agg(annual_survival_prob=("annual_survival_prob", "mean"))
        .reset_index()
    )

    lookup = {}
    for _, r in tab.iterrows():
        key = (
            str(r["性别"]),
            int(r["age_t"]),
            str(r["duration_year"]),
            str(r["from_state"]),
        )
        lookup[key] = float(r["annual_survival_prob"])

    return lookup


def get_one_year_survival(
    lookup: dict[tuple[str, int, str, str], float],
    sex: str,
    age_t: int,
    year_index: int,
) -> float:
    """
    year_index = 1:  用 age_t 的 S1 -> S2。
    year_index = 2:  用 age_t 的 S2 -> S3。
    ...
    year_index = 9:  用 age_t 的 S9 -> S10。
    year_index >= 10: 用 age_t 的 S10 -> S10。
    """
    if year_index <= 9:
        duration_year = str(year_index)
        from_state = f"S{year_index}"
    else:
        duration_year = "10+"
        from_state = "S10"

    key = (str(sex), int(age_t), duration_year, from_state)

    if key not in lookup:
        raise KeyError(
            "缺少转移概率："
            f"性别={sex}, age_t={age_t}, duration_year={duration_year}, from_state={from_state}。\n"
            "如果你要计算 79 岁进入后遗症后的 10 年生存概率，"
            "至少需要 79,80,...,88 岁这些矩阵。请确认 12_matrix.py 内部已经计算到 88 或 89。"
        )

    return lookup[key]


def make_single_age_table(
    kernel: pd.DataFrame,
    min_entry_age: int,
    max_entry_age: int,
    max_years: int,
) -> pd.DataFrame:
    lookup = make_survival_lookup(kernel)
    sexes = sorted(kernel["性别"].astype(str).dropna().unique())

    rows = []

    for sex in sexes:
        for entry_age in range(min_entry_age, max_entry_age + 1):
            rec = {
                "性别": sex,
                "进入后遗症年龄": entry_age,
            }

            cumulative_survival = 1.0

            for j in range(1, max_years + 1):
                age_t = entry_age + j - 1

                one_year_survival = get_one_year_survival(
                    lookup=lookup,
                    sex=sex,
                    age_t=age_t,
                    year_index=j,
                )

                cumulative_survival *= one_year_survival

                rec[f"使用矩阵年龄_{j}年"] = age_t
                rec[f"第{j}年条件生存概率"] = one_year_survival
                rec[f"累计{j}年"] = cumulative_survival

            rows.append(rec)

    return pd.DataFrame(rows)


def _resolve_weight_path(output_dir: Path, filename: str, fallback_file: str | None = None) -> Path:
    path = output_dir / filename
    if path.exists():
        return path

    if fallback_file is not None:
        fallback_path = output_dir / fallback_file
        if fallback_path.exists():
            print(f"警告：找不到 {path}，改用 {fallback_path}。")
            return fallback_path

    raise FileNotFoundError(f"找不到权重文件：{path}")


def read_entry_age_weights_from_person_period(
    path: Path,
    min_entry_age: int,
    max_entry_age: int,
    weight_col: str = "sample_weight",
    out_weight_col: str = "entry_weight",
    out_count_col: str = "raw_person_count",
) -> pd.DataFrame:
    """
    从 person_period 文件中统计每个 性别 × 进入后遗症年龄 的人数权重。

    重要：
        person_period 是一人多行，所以这里会先按 person_id 去重，
        每个人只贡献一次 sample_weight。

    默认：
        entry_age = entry_age_left；若不存在，则 floor(entry_age)。
        weight = sample_weight；若不存在，则每人权重为 1。
    """
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}")

    base = pd.read_csv(path)
    base.columns = [str(c).strip() for c in base.columns]

    if "性别" not in base.columns:
        raise ValueError(f"{path} 缺少列：性别")

    if "entry_age_left" in base.columns:
        base["进入后遗症年龄"] = pd.to_numeric(base["entry_age_left"], errors="coerce")
    elif "entry_age" in base.columns:
        base["进入后遗症年龄"] = np.floor(
            pd.to_numeric(base["entry_age"], errors="coerce")
        )
    else:
        raise ValueError(f"{path} 缺少 entry_age_left 或 entry_age，无法统计进入后遗症年龄权重。")

    if weight_col in base.columns:
        base["_weight_"] = pd.to_numeric(base[weight_col], errors="coerce").fillna(0.0)
    else:
        print(f"警告：{path} 中没有 {weight_col}，改用每人权重 1。")
        base["_weight_"] = 1.0

    base["性别"] = base["性别"].astype(str)
    base["进入后遗症年龄"] = base["进入后遗症年龄"].astype("Int64")

    base = base[
        base["进入后遗症年龄"].notna()
        & (base["进入后遗症年龄"] >= min_entry_age)
        & (base["进入后遗症年龄"] <= max_entry_age)
    ].copy()

    base["进入后遗症年龄"] = base["进入后遗症年龄"].astype(int)

    # person_period 是一人多行；若存在 person_id，必须先去重。
    if "person_id" in base.columns:
        persons = (
            base.sort_values(["person_id"])
            .groupby("person_id", as_index=False, observed=False)
            .agg(
                性别=("性别", "first"),
                进入后遗症年龄=("进入后遗症年龄", "first"),
                _weight_=("_weight_", "first"),
            )
        )
    else:
        print(f"警告：{path} 中没有 person_id，无法按人去重，将按行统计。")
        persons = base[["性别", "进入后遗症年龄", "_weight_"]].copy()
        persons["_row_id_"] = np.arange(len(persons))

    weights = (
        persons.groupby(["性别", "进入后遗症年龄"], observed=False)
        .agg(
            **{
                out_weight_col: ("_weight_", "sum"),
                out_count_col: ("_weight_", "size"),
            }
        )
        .reset_index()
    )

    return weights


def attach_weights(single: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    out = single.merge(
        weights,
        on=["性别", "进入后遗症年龄"],
        how="left",
    )

    for c in weights.columns:
        if c not in ["性别", "进入后遗症年龄"]:
            out[c] = out[c].fillna(0.0)
            if c.endswith("count") or c.endswith("人数"):
                out[c] = out[c].astype(int)

    return out


def make_5year_group_table(
    single: pd.DataFrame,
    min_entry_age: int,
    max_entry_age: int,
    width: int,
    max_years: int,
    group_weight_col: str = "all_entry_weight",
) -> pd.DataFrame:
    prob_cols = survival_columns(max_years)

    rows = []

    for sex in sorted(single["性别"].astype(str).dropna().unique()):
        sub_sex = single[single["性别"].astype(str) == str(sex)].copy()

        for left in range(min_entry_age, max_entry_age + 1, width):
            right = min(left + width - 1, max_entry_age)

            sub = sub_sex[
                (sub_sex["进入后遗症年龄"] >= left)
                & (sub_sex["进入后遗症年龄"] <= right)
            ].copy()

            if sub.empty:
                continue

            if group_weight_col not in sub.columns:
                raise ValueError(f"五岁聚合缺少权重列：{group_weight_col}")

            weight_sum = float(sub[group_weight_col].sum())

            rec = {
                "性别": sex,
                "年龄段": f"{left}-{right}岁",
                "年龄段左端": left,
                "年龄段右端": right,
                "组内单岁数": int(sub["进入后遗症年龄"].nunique()),
                "组内all人数权重合计": weight_sum,
            }

            if weight_sum > 0:
                w = sub[group_weight_col].to_numpy(dtype=float) / weight_sum
                rec["聚合方式"] = "按all样本单岁进入后遗症人数权重加权"
                for c in prob_cols:
                    rec[c] = float(np.sum(w * sub[c].to_numpy(dtype=float)))
            else:
                rec["聚合方式"] = "该年龄段all权重为0，退化为单岁简单平均"
                for c in prob_cols:
                    rec[c] = float(sub[c].mean())

            rows.append(rec)

    return pd.DataFrame(rows)


def reorder_single_columns(df: pd.DataFrame, max_years: int) -> pd.DataFrame:
    prob_cols = survival_columns(max_years)

    base_cols = [
        "性别",
        "进入后遗症年龄",
        "train_entry_weight",
        "train_entry_count",
    ]

    cond_cols = [f"第{j}年条件生存概率" for j in range(1, max_years + 1)]
    age_cols = [f"使用矩阵年龄_{j}年" for j in range(1, max_years + 1)]

    cols = base_cols + prob_cols + cond_cols + age_cols
    cols = [c for c in cols if c in df.columns]

    return df[cols].copy()


def reorder_group_columns(df: pd.DataFrame, max_years: int) -> pd.DataFrame:
    prob_cols = survival_columns(max_years)

    base_cols = [
        "性别",
        "年龄段",
        "年龄段左端",
        "年龄段右端",
        "组内单岁数",
        "组内all人数权重合计",
        "聚合方式",
    ]

    cols = base_cols + prob_cols
    cols = [c for c in cols if c in df.columns]

    return df[cols].copy()


def write_excel(
    single: pd.DataFrame,
    group: pd.DataFrame,
    output_path: Path,
    max_years: int,
):
    prob_cols = survival_columns(max_years)
    cond_cols = [f"第{j}年条件生存概率" for j in range(1, max_years + 1)]

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        single.to_excel(writer, sheet_name="Sheet1", index=False)
        group.to_excel(writer, sheet_name="Sheet2", index=False)

        wb = writer.book

        for sheet_name, df in [("Sheet1", single), ("Sheet2", group)]:
            ws = wb[sheet_name]

            ws.freeze_panes = "A2"

            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
                cell.alignment = cell.alignment.copy(horizontal="center", vertical="center")

            for col_idx, col_name in enumerate(df.columns, start=1):
                max_len = max(
                    len(str(col_name)),
                    int(df[col_name].astype(str).str.len().quantile(0.95)) if len(df) > 0 else 0,
                )
                ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(
                    max(max_len + 2, 10),
                    28,
                )

                if col_name in prob_cols or col_name in cond_cols:
                    for row_idx in range(2, len(df) + 2):
                        ws.cell(row=row_idx, column=col_idx).number_format = "0.00%"

                if col_name in [
                    "train_entry_weight",
                    "train_entry_count",
                    "组内all人数权重合计",
                ]:
                    for row_idx in range(2, len(df) + 2):
                        ws.cell(row=row_idx, column=col_idx).number_format = "0.00"

    print(f"已输出：{output_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--kernel_file", type=str, default="cox_transition_kernel_by_age_duration.csv")
    parser.add_argument("--output_file", type=str, default="cox_post_sequelae_survival_tables.xlsx")

    parser.add_argument(
        "--single_weight_file",
        type=str,
        default="person_period_train.csv",
        help="Sheet1 单岁进入人数权重文件，默认 person_period_train.csv。",
    )
    parser.add_argument(
        "--group_weight_file",
        type=str,
        default="person_period_all.csv",
        help="Sheet2 五岁聚合权重文件，默认 person_period_all.csv。",
    )
    parser.add_argument(
        "--base_file",
        type=str,
        default="base_population_post_sequelae_death.csv",
        help="兼容旧版。如果找不到 person_period_train/all，则可回退到该文件。",
    )

    parser.add_argument("--min_entry_age", type=int, default=30)
    parser.add_argument("--max_entry_age", type=int, default=79)
    parser.add_argument("--max_years", type=int, default=10)
    parser.add_argument("--age_group_width", type=int, default=5)

    parser.add_argument(
        "--weight_col",
        type=str,
        default="sample_weight",
        help="人数权重列，默认 sample_weight。",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    kernel_path = output_dir / args.kernel_file
    output_path = output_dir / args.output_file

    single_weight_path = _resolve_weight_path(
        output_dir=output_dir,
        filename=args.single_weight_file,
        fallback_file=args.base_file,
    )
    group_weight_path = _resolve_weight_path(
        output_dir=output_dir,
        filename=args.group_weight_file,
        fallback_file=args.base_file,
    )

    kernel = read_kernel(kernel_path)

    single = make_single_age_table(
        kernel=kernel,
        min_entry_age=args.min_entry_age,
        max_entry_age=args.max_entry_age,
        max_years=args.max_years,
    )

    # Sheet1：单岁进入人数/权重用 train。
    train_weights = read_entry_age_weights_from_person_period(
        path=single_weight_path,
        min_entry_age=args.min_entry_age,
        max_entry_age=args.max_entry_age,
        weight_col=args.weight_col,
        out_weight_col="train_entry_weight",
        out_count_col="train_entry_count",
    )

    # Sheet2：五岁组聚合权重用 all。
    all_weights = read_entry_age_weights_from_person_period(
        path=group_weight_path,
        min_entry_age=args.min_entry_age,
        max_entry_age=args.max_entry_age,
        weight_col=args.weight_col,
        out_weight_col="all_entry_weight",
        out_count_col="all_entry_count",
    )

    single = attach_weights(single, train_weights)
    single = attach_weights(single, all_weights)

    group = make_5year_group_table(
        single=single,
        min_entry_age=args.min_entry_age,
        max_entry_age=args.max_entry_age,
        width=args.age_group_width,
        max_years=args.max_years,
        group_weight_col="all_entry_weight",
    )

    single = reorder_single_columns(single, max_years=args.max_years)
    group = reorder_group_columns(group, max_years=args.max_years)

    write_excel(
        single=single,
        group=group,
        output_path=output_path,
        max_years=args.max_years,
    )


if __name__ == "__main__":
    main()
