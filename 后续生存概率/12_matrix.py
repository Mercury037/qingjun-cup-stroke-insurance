# -*- coding: utf-8 -*-
"""
12_matrix.py

作用：
    基于 Cox 的预测输出生成：

    1. cox_rate_lattice_by_age_duration.csv
       单岁风险格点：
           性别 × 当前年龄 age_left × duration_year
           -> lambda_hat, annual_death_prob

    2. cox_transition_kernel_by_age_duration.csv
       每个年龄 t、每个 duration_year 对应的：
           S_k -> D
           S_k -> S_{k+1}

    3. cox_markov_matrices_long.csv
       每个年龄 t 的 Markov 转移矩阵 P_t，长表形式。

    4. cox_markov_matrices_blocks.csv
       每个年龄 t 的 Markov 转移矩阵 P_t，分块矩阵形式。

    5. cox_markov_matrices.xlsx
       每个 性别 × age_t 一个 sheet。

    6. cox_survival_table_single_age.csv
       单岁进入后遗症年龄下，活 1 年、活 2 年、...、活 10 年的概率。

    7. cox_survival_table_5year.csv
       5 岁年龄组聚合后的活 1 年、活 2 年、...、活 10 年的概率。

重要：
    本脚本优先读取：
        predictions_cox_transition_grid.csv

    这个文件由 08_cox_model.py 额外输出，
    其中 80,81,...,89 岁的转移风险是由 Cox 模型公式计算出来的，
    不是 fallback 平均值。

状态顺序：
    H, S1, S2, ..., S10, D

转移结构：
    H    -> H      设为 1，因为本脚本只处理后遗症后的生存部分；
    S1   -> S2/D
    S2   -> S3/D
    ...
    S9   -> S10/D
    S10  -> S10/D
    D    -> D      设为 1。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STATES = ["H"] + [f"S{k}" for k in range(1, 11)] + ["D"]
DURATION_LABELS = [str(k) for k in range(1, 10)] + ["10+"]


def pred_path(output_dir: Path, model: str, split: str) -> Path:
    return output_dir / f"predictions_{model}_{split}.csv"


def read_predictions(output_dir: Path, model: str, splits: list[str]) -> pd.DataFrame:
    """
    优先读取 Cox 模型公式生成的 transition grid。

    如果存在：
        predictions_cox_transition_grid.csv

    则使用这个文件生成 P_30,...,P_89。

    否则才退回到：
        predictions_cox_train.csv
        predictions_cox_val.csv
        predictions_cox_test.csv
    """
    if model == "cox":
        grid_path = output_dir / "predictions_cox_transition_grid.csv"

        if grid_path.exists():
            print(f"使用 Cox 模型公式生成的转移网格：{grid_path}")

            df = pd.read_csv(grid_path)
            df.columns = [str(c).strip() for c in df.columns]

            required = [
                "性别",
                "age_left",
                "duration_year",
                "weighted_mu_hat",
                "weighted_exposure",
            ]
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(f"{grid_path} 缺少必要列：{missing}")

            df["性别"] = df["性别"].astype(str)
            df["age_left"] = pd.to_numeric(df["age_left"], errors="coerce")
            df["duration_year"] = df["duration_year"].astype(str)
            df["weighted_mu_hat"] = pd.to_numeric(df["weighted_mu_hat"], errors="coerce")
            df["weighted_exposure"] = pd.to_numeric(df["weighted_exposure"], errors="coerce")

            return df

    dfs = []

    for split in splits:
        path = pred_path(output_dir, model, split)

        if not path.exists():
            print(f"跳过：{path} 不存在")
            continue

        tmp = pd.read_csv(path)
        tmp["split"] = split
        dfs.append(tmp)

    if not dfs:
        raise FileNotFoundError(
            f"没有找到 predictions_{model}_train/val/test.csv，"
            "也没有找到 predictions_cox_transition_grid.csv。"
        )

    df = pd.concat(dfs, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["性别", "age_left", "duration_year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"预测文件缺少必要列：{missing}")

    df["性别"] = df["性别"].astype(str)
    df["age_left"] = pd.to_numeric(df["age_left"], errors="coerce")
    df["duration_year"] = df["duration_year"].astype(str)

    return df


def make_rate_lattice(pred: pd.DataFrame) -> pd.DataFrame:
    """
    从 Cox 预测文件得到：
        lambda_hat(sex, current_age, duration_year)

    优先使用：
        weighted_mu_hat / weighted_exposure

    对 transition grid 来说，exposure = 1，
    因此 lambda_hat 就等于该年度区间上的累计风险 mu_hat。
    """
    df = pred.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if {"weighted_mu_hat", "weighted_exposure"}.issubset(df.columns):
        df["weighted_mu_hat"] = pd.to_numeric(df["weighted_mu_hat"], errors="coerce")
        df["weighted_exposure"] = pd.to_numeric(df["weighted_exposure"], errors="coerce")

        tab = (
            df.groupby(["性别", "age_left", "duration_year"], observed=False)
            .agg(
                pred_death=("weighted_mu_hat", "sum"),
                exposure=("weighted_exposure", "sum"),
                n_rows=("weighted_mu_hat", "size"),
            )
            .reset_index()
        )

        tab["lambda_hat"] = tab["pred_death"] / tab["exposure"].replace(0, np.nan)

    elif "lambda_hat" in df.columns:
        df["lambda_hat"] = pd.to_numeric(df["lambda_hat"], errors="coerce")

        if "weighted_exposure" in df.columns:
            df["weighted_exposure"] = pd.to_numeric(df["weighted_exposure"], errors="coerce")
            df["lambda_weight"] = df["weighted_exposure"].fillna(0.0).clip(lower=0.0)
        elif "sample_weight" in df.columns:
            df["sample_weight"] = pd.to_numeric(df["sample_weight"], errors="coerce")
            df["lambda_weight"] = df["sample_weight"].fillna(1.0).clip(lower=0.0)
        else:
            df["lambda_weight"] = 1.0

        df["weighted_lambda"] = df["lambda_hat"] * df["lambda_weight"]

        tab = (
            df.groupby(["性别", "age_left", "duration_year"], observed=False)
            .agg(
                weighted_lambda=("weighted_lambda", "sum"),
                lambda_weight=("lambda_weight", "sum"),
                n_rows=("lambda_hat", "size"),
            )
            .reset_index()
        )

        tab["lambda_hat"] = tab["weighted_lambda"] / tab["lambda_weight"].replace(0, np.nan)
        tab["pred_death"] = np.nan
        tab["exposure"] = tab["lambda_weight"]

    else:
        raise ValueError(
            "预测文件里既没有 weighted_mu_hat / weighted_exposure，"
            "也没有 lambda_hat，无法构造 Cox 风险格点。"
        )

    tab = tab.dropna(subset=["age_left", "lambda_hat"]).copy()

    tab["性别"] = tab["性别"].astype(str)
    tab["age_left"] = tab["age_left"].astype(int)
    tab["duration_year"] = tab["duration_year"].astype(str)

    tab["lambda_hat"] = pd.to_numeric(tab["lambda_hat"], errors="coerce").clip(lower=0.0)
    tab["annual_death_prob"] = 1.0 - np.exp(-tab["lambda_hat"])
    tab["annual_survival_prob"] = 1.0 - tab["annual_death_prob"]

    return tab


def make_fallback_tables(tab: pd.DataFrame):
    """
    构造 fallback：
        1. 精确：性别 + 当前年龄 + duration_year
        2. 回退：性别 + duration_year
        3. 再回退：duration_year
        4. 全局

    如果读取的是 predictions_cox_transition_grid.csv，
    正常情况下 30--89 每个年龄、每个 duration_year 都会精确匹配，
    不会触发 fallback。
    """
    global_rate = tab["lambda_hat"].replace([np.inf, -np.inf], np.nan).dropna().mean()

    if not np.isfinite(global_rate):
        global_rate = 0.0

    sex_dur = (
        tab.groupby(["性别", "duration_year"], observed=False)
        .agg(lambda_hat=("lambda_hat", "mean"))
        .reset_index()
    )

    dur = (
        tab.groupby(["duration_year"], observed=False)
        .agg(lambda_hat=("lambda_hat", "mean"))
        .reset_index()
    )

    exact = tab[["性别", "age_left", "duration_year", "lambda_hat"]].copy()

    return exact, sex_dur, dur, float(global_rate)


def lookup_lambda(
    exact: pd.DataFrame,
    sex_dur: pd.DataFrame,
    dur: pd.DataFrame,
    global_rate: float,
    sex: str,
    age_t: int,
    duration_label: str,
) -> tuple[float, str]:
    """
    返回：
        lambda_hat, source_level

    source_level 标记这个 lambda 是精确匹配来的，还是 fallback 来的。
    """
    sub = exact[
        (exact["性别"].astype(str) == str(sex))
        & (exact["age_left"].astype(int) == int(age_t))
        & (exact["duration_year"].astype(str) == str(duration_label))
    ]

    if not sub.empty and np.isfinite(sub["lambda_hat"].iloc[0]):
        return float(sub["lambda_hat"].iloc[0]), "exact_sex_age_duration"

    sub = sex_dur[
        (sex_dur["性别"].astype(str) == str(sex))
        & (sex_dur["duration_year"].astype(str) == str(duration_label))
    ]

    if not sub.empty and np.isfinite(sub["lambda_hat"].iloc[0]):
        return float(sub["lambda_hat"].iloc[0]), "fallback_sex_duration"

    sub = dur[dur["duration_year"].astype(str) == str(duration_label)]

    if not sub.empty and np.isfinite(sub["lambda_hat"].iloc[0]):
        return float(sub["lambda_hat"].iloc[0]), "fallback_duration"

    return float(global_rate), "fallback_global"


def build_markov_matrix(
    exact: pd.DataFrame,
    sex_dur: pd.DataFrame,
    dur: pd.DataFrame,
    global_rate: float,
    sex: str,
    age_t: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    构造某个性别、某个当前年龄 age_t 下的 Markov 转移矩阵 P_t。
    """
    P = pd.DataFrame(0.0, index=STATES, columns=STATES)
    info_records = []

    # 本脚本只处理后遗症后的死亡转移。
    # H -> S1 和 H -> D 由之前的进入后遗症率、急性死亡率补。
    # 这里暂时设为 H -> H = 1。
    P.loc["H", "H"] = 1.0

    for k in range(1, 10):
        duration_label = str(k)

        lam, source_level = lookup_lambda(
            exact=exact,
            sex_dur=sex_dur,
            dur=dur,
            global_rate=global_rate,
            sex=sex,
            age_t=age_t,
            duration_label=duration_label,
        )

        q = 1.0 - np.exp(-lam)

        from_state = f"S{k}"
        next_state = f"S{k + 1}"

        P.loc[from_state, next_state] = 1.0 - q
        P.loc[from_state, "D"] = q

        info_records.append(
            {
                "model": "cox",
                "性别": sex,
                "age_t": age_t,
                "duration_year": duration_label,
                "from_state": from_state,
                "survive_to_state": next_state,
                "lambda_hat": lam,
                "annual_death_prob": q,
                "annual_survival_prob": 1.0 - q,
                "source_level": source_level,
            }
        )

    # S10：10 年及以上，活着就留在 S10。
    duration_label = "10+"

    lam, source_level = lookup_lambda(
        exact=exact,
        sex_dur=sex_dur,
        dur=dur,
        global_rate=global_rate,
        sex=sex,
        age_t=age_t,
        duration_label=duration_label,
    )

    q = 1.0 - np.exp(-lam)

    P.loc["S10", "S10"] = 1.0 - q
    P.loc["S10", "D"] = q

    info_records.append(
        {
            "model": "cox",
            "性别": sex,
            "age_t": age_t,
            "duration_year": duration_label,
            "from_state": "S10",
            "survive_to_state": "S10",
            "lambda_hat": lam,
            "annual_death_prob": q,
            "annual_survival_prob": 1.0 - q,
            "source_level": source_level,
        }
    )

    # D：死亡吸收态。
    P.loc["D", "D"] = 1.0

    return P, info_records


def matrix_to_long(P: pd.DataFrame, sex: str, age_t: int) -> list[dict]:
    records = []

    for from_state in STATES:
        for to_state in STATES:
            records.append(
                {
                    "model": "cox",
                    "性别": sex,
                    "age_t": age_t,
                    "from_state": from_state,
                    "to_state": to_state,
                    "prob": float(P.loc[from_state, to_state]),
                }
            )

    return records


def simulate_survival_from_entry_age(
    matrices: dict[tuple[str, int], pd.DataFrame],
    sex: str,
    entry_age: int,
    max_years: int,
) -> dict:
    """
    从进入后遗症年龄 entry_age 开始，初始状态为 S1。

    每过一年使用对应当前年龄的矩阵：
        第 1 年：P_entry_age
        第 2 年：P_{entry_age + 1}
        ...
        第 k 年：P_{entry_age + k - 1}

    返回：
        survival_k_year_prob = 活过 k 年的概率
        cumulative_k_year_death_prob = k 年内累计死亡概率
        annual_k_year_death_prob = 第 k 年条件死亡概率
    """
    v = pd.Series(0.0, index=STATES)
    v.loc["S1"] = 1.0

    rec = {
        "model": "cox",
        "性别": sex,
        "entry_age": entry_age,
    }

    for j in range(1, max_years + 1):
        age_t = entry_age + j - 1
        key = (sex, age_t)

        if key not in matrices:
            raise KeyError(
                f"缺少矩阵：性别={sex}, age_t={age_t}。"
                f"如果 max_entry_age={entry_age} 且 max_years={max_years}，"
                f"请确保 max_matrix_age 至少为 {entry_age + max_years - 1}。"
            )

        P = matrices[key]

        death_before = float(v.loc["D"])
        v = v @ P
        death_after = float(v.loc["D"])

        annual_uncond_death = death_after - death_before
        alive_before = max(1.0 - death_before, 1e-12)
        annual_cond_death = annual_uncond_death / alive_before

        rec[f"used_matrix_age_{j}_year"] = age_t
        rec[f"annual_{j}_year_death_prob"] = annual_cond_death
        rec[f"cumulative_{j}_year_death_prob"] = death_after
        rec[f"survival_{j}_year_prob"] = 1.0 - death_after

    return rec


def make_5year_group_table(
    single_age_table: pd.DataFrame,
    min_entry_age: int,
    max_entry_age: int,
    width: int,
) -> pd.DataFrame:
    rows = []

    for sex in sorted(single_age_table["性别"].astype(str).unique()):
        sub_sex = single_age_table[
            single_age_table["性别"].astype(str) == str(sex)
        ].copy()

        for left in range(min_entry_age, max_entry_age + 1, width):
            right = min(left + width - 1, max_entry_age)

            sub = sub_sex[
                (sub_sex["entry_age"] >= left)
                & (sub_sex["entry_age"] <= right)
            ].copy()

            if sub.empty:
                continue

            rec = {
                "model": "cox",
                "性别": sex,
                "entry_age_group": f"{left}-{right}岁",
                "n_single_ages": int(sub["entry_age"].nunique()),
            }

            prob_cols = [
                c for c in sub.columns
                if c.startswith("survival_")
                or c.startswith("cumulative_")
                or c.startswith("annual_")
            ]

            for c in prob_cols:
                rec[c] = float(sub[c].mean())

            rows.append(rec)

    return pd.DataFrame(rows)


def get_output_age_range(
    min_matrix_age: int,
    max_matrix_age: int,
    min_output_matrix_age: int | None,
    max_output_matrix_age: int | None,
) -> tuple[int, int]:
    if min_output_matrix_age is None:
        min_output_matrix_age = min_matrix_age

    if max_output_matrix_age is None:
        max_output_matrix_age = max_matrix_age

    min_output_matrix_age = max(min_output_matrix_age, min_matrix_age)
    max_output_matrix_age = min(max_output_matrix_age, max_matrix_age)

    if min_output_matrix_age > max_output_matrix_age:
        raise ValueError(
            "输出矩阵年龄范围为空："
            f"min_output_matrix_age={min_output_matrix_age}, "
            f"max_output_matrix_age={max_output_matrix_age}"
        )

    return min_output_matrix_age, max_output_matrix_age


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--model", type=str, default="cox")
    parser.add_argument("--splits", type=str, default="train,val,test")

    # 计算矩阵所需的年龄范围。
    # 如果要算 79 岁进入后遗症后活 10 年，需要用到 P_79,...,P_88。
    # 这里默认多给到 89，方便保留备用矩阵。
    parser.add_argument("--min_matrix_age", type=int, default=30)
    parser.add_argument("--max_matrix_age", type=int, default=89)

    # 如果只想把矩阵文件输出到 79，可以运行：
    #   python 12_matrix.py --max_output_matrix_age 79
    # 但内部仍然会计算到 max_matrix_age，用于生存递推。
    parser.add_argument("--min_output_matrix_age", type=int, default=None)
    parser.add_argument("--max_output_matrix_age", type=int, default=None)

    parser.add_argument("--min_entry_age", type=int, default=30)
    parser.add_argument("--max_entry_age", type=int, default=79)

    parser.add_argument("--age_group_width", type=int, default=5)
    parser.add_argument("--max_years", type=int, default=10)

    args = parser.parse_args()

    needed_max_matrix_age = args.max_entry_age + args.max_years - 1

    if args.max_matrix_age < needed_max_matrix_age:
        raise ValueError(
            f"当前设置 max_entry_age={args.max_entry_age}, max_years={args.max_years}，"
            f"至少需要 max_matrix_age >= {needed_max_matrix_age}。"
            f"但现在 max_matrix_age={args.max_matrix_age}。"
        )

    output_dir = Path(args.output_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    pred = read_predictions(output_dir, args.model, splits)
    rate_lattice = make_rate_lattice(pred)

    rate_lattice_path = output_dir / "cox_rate_lattice_by_age_duration.csv"
    rate_lattice.to_csv(rate_lattice_path, index=False, encoding="utf-8-sig")

    exact, sex_dur, dur, global_rate = make_fallback_tables(rate_lattice)

    sexes = sorted(rate_lattice["性别"].astype(str).dropna().unique())

    matrices = {}
    matrix_long_records_all = []
    kernel_records_all = []

    for sex in sexes:
        for age_t in range(args.min_matrix_age, args.max_matrix_age + 1):
            P, info = build_markov_matrix(
                exact=exact,
                sex_dur=sex_dur,
                dur=dur,
                global_rate=global_rate,
                sex=sex,
                age_t=age_t,
            )

            row_sums = P.sum(axis=1).to_numpy()
            max_err = np.max(np.abs(row_sums - 1.0))

            if max_err > 1e-10:
                raise ValueError(
                    f"矩阵行和不为 1：性别={sex}, age_t={age_t}, max_err={max_err}"
                )

            matrices[(sex, age_t)] = P
            matrix_long_records_all.extend(matrix_to_long(P, sex, age_t))
            kernel_records_all.extend(info)

    kernel_df_all = pd.DataFrame(kernel_records_all)
    kernel_path = output_dir / "cox_transition_kernel_by_age_duration.csv"
    kernel_df_all.to_csv(kernel_path, index=False, encoding="utf-8-sig")

    min_out_age, max_out_age = get_output_age_range(
        min_matrix_age=args.min_matrix_age,
        max_matrix_age=args.max_matrix_age,
        min_output_matrix_age=args.min_output_matrix_age,
        max_output_matrix_age=args.max_output_matrix_age,
    )

    # 只把指定年龄范围的矩阵输出到 blocks / long / xlsx。
    matrix_long_records_out = []

    for rec in matrix_long_records_all:
        if min_out_age <= int(rec["age_t"]) <= max_out_age:
            matrix_long_records_out.append(rec)

    matrix_long_df = pd.DataFrame(matrix_long_records_out)
    matrix_long_path = output_dir / "cox_markov_matrices_long.csv"
    matrix_long_df.to_csv(matrix_long_path, index=False, encoding="utf-8-sig")

    blocks_path = output_dir / "cox_markov_matrices_blocks.csv"
    with open(blocks_path, "w", encoding="utf-8-sig") as f:
        for sex in sexes:
            for age_t in range(min_out_age, max_out_age + 1):
                P = matrices[(sex, age_t)]
                f.write(f"# model=cox, 性别={sex}, age_t={age_t}\n")
                P.to_csv(f)
                f.write("\n")

    xlsx_path = output_dir / "cox_markov_matrices.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sex in sexes:
            for age_t in range(min_out_age, max_out_age + 1):
                P = matrices[(sex, age_t)]
                sheet_name = f"{sex}_{age_t}"
                sheet_name = sheet_name[:31]
                P.to_excel(writer, sheet_name=sheet_name)

    # 单岁进入年龄的生存概率表。
    single_age_rows = []

    for sex in sexes:
        for entry_age in range(args.min_entry_age, args.max_entry_age + 1):
            rec = simulate_survival_from_entry_age(
                matrices=matrices,
                sex=sex,
                entry_age=entry_age,
                max_years=args.max_years,
            )
            single_age_rows.append(rec)

    single_age_table = pd.DataFrame(single_age_rows)
    single_age_path = output_dir / "cox_survival_table_single_age.csv"
    single_age_table.to_csv(single_age_path, index=False, encoding="utf-8-sig")

    # 5 岁年龄组聚合后的 “活 1 年、活 2 年、...、活 10 年” 表。
    group_table = make_5year_group_table(
        single_age_table=single_age_table,
        min_entry_age=args.min_entry_age,
        max_entry_age=args.max_entry_age,
        width=args.age_group_width,
    )

    group_path = output_dir / "cox_survival_table_5year.csv"
    group_table.to_csv(group_path, index=False, encoding="utf-8-sig")

    print("已输出：", rate_lattice_path)
    print("已输出：", kernel_path)
    print("已输出：", matrix_long_path)
    print("已输出：", blocks_path)
    print("已输出：", xlsx_path)
    print("已输出：", single_age_path)
    print("已输出：", group_path)
    print(f"内部计算矩阵年龄范围：{args.min_matrix_age}-{args.max_matrix_age}")
    print(f"实际输出矩阵年龄范围：{min_out_age}-{max_out_age}")
    print("完成。")


if __name__ == "__main__":
    main()