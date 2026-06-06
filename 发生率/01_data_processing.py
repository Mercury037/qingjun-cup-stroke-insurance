# -*- coding: utf-8 -*-
"""
01_data_processing.py

作用：
1. 读取 Excel 中的“无理赔”和“有理赔”两个 sheet；
2. 对“有理赔”中同一出险人多次住院的情况，只保留首次住院；
3. 按 1 岁年龄段切分每个人的观察期，并只保留 30--85 岁区间；
4. 计算每个 person-period 片段的：
   - exposure：该单岁年龄段内的暴露年数
   - y / claim_count：该单岁年龄段内是否发生首次住院
   - sample_weight：该行代表的保单数权重
   - weighted_exposure：加权暴露年数
   - weighted_claim_count：加权首次住院人数
   - policy_count：该单岁年龄段内的保单数贡献
5. 按 person_id 划分 train / val / test，避免同一个人出现在不同集合中。

默认输入：
    某医疗险数据.xlsx

默认输出到当前文件夹：
    person_period_all.csv
    person_period_train.csv
    person_period_val.csv
    person_period_test.csv
    data_processing_summary.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_NO_CLAIM_COLS = ["性别", "出生年份", "观察起点", "观察终点"]
REQUIRED_CLAIM_COLS = ["出险人标识", "性别", "出生年份", "观察起点", "观察终点", "住院日期"]



def safe_weight(s: pd.Series) -> pd.Series:
    w = pd.to_numeric(s, errors="coerce").fillna(1.0)
    w = w.clip(lower=0.0)
    return w


def age_band_label(age_left: int) -> str:
    """单岁年龄组标签，例如 30, 31, ..., 85。"""
    return str(int(age_left))


def build_base_population(df_no_claim: pd.DataFrame, df_claim: pd.DataFrame) -> pd.DataFrame:
    """
    构造个人/保单层面的基础表。
    对有理赔数据，同一个出险人只保留首次住院。
    """
    # 无理赔：一行可能代表多个保单，用“保单数”作为 sample_weight
    no_claim = df_no_claim.copy().reset_index(drop=True)
    no_claim["person_id"] = "N_" + (no_claim.index + 1).astype(str)

    no_claim["sample_weight"] = safe_weight(no_claim["保单数"])
    no_claim["first_claim_date"] = pd.NaT
    no_claim["has_first_claim"] = 0
    no_claim["source_sheet"] = "无理赔"

    no_claim_base = no_claim[
        ["person_id", "性别", "出生年份", "观察起点", "观察终点",
         "sample_weight", "first_claim_date", "has_first_claim", "source_sheet"]
    ].copy()

    # 有理赔：同一个出险人多次住院，只保留首次住院
    claim = df_claim.copy()

    # 先删除缺失的出险人标识
    claim = claim.dropna(subset=["出险人标识"]).copy()

    # 保留字符串版 ID，用来生成 person_id
    claim["出险人标识"] = claim["出险人标识"].astype(str).str.strip()

    # 新增数字排序列，保证按 1, 2, 3, ..., 10, 11 的自然数顺序排
    claim["出险人标识_num"] = pd.to_numeric(claim["出险人标识"], errors="coerce")

    claim = claim.sort_values(["出险人标识_num", "住院日期"])

    first_claim = (
        claim
        .drop_duplicates(subset=["出险人标识"], keep="first")
        .copy()
    )

    first_claim["person_id"] = "C_" + first_claim["出险人标识"].astype(str)
    first_claim["sample_weight"] = 1.0
    first_claim["first_claim_date"] = first_claim["住院日期"]
    first_claim["has_first_claim"] = 1
    first_claim["source_sheet"] = "有理赔"

    claim_base = first_claim[
        ["person_id", "性别", "出生年份", "观察起点", "观察终点",
         "sample_weight", "first_claim_date", "has_first_claim", "source_sheet"]
    ].copy()

    base = pd.concat([no_claim_base, claim_base], ignore_index=True)

    return base.reset_index(drop=True)


def split_one_person(
    row: pd.Series,
    min_age: int = 30,
    max_age: int = 85,
    min_event_exposure_days: float = 0.5,
):
    """
    将一个人的观察期按 1 岁年龄段切开，并只保留 [min_age, max_age] 的单岁年龄段。

    例如 min_age=30, max_age=85 时，保留：
        [30,31), [31,32), ..., [85,86)

    对首次住院者：
    - 如果首次住院发生在保留年龄窗口内，则暴露时间只计算到首次住院日，并在对应单岁片段上标 y=1；
    - 如果首次住院发生在 30 岁前，则该人在保留窗口内没有有效片段，会被自然丢弃；
    - 如果首次住院发生在 85 岁以后，则 30--85 岁内只作为未发病暴露处理，不把 85 岁片段误标为 y=1。
    """
    person_id = row["person_id"]
    sex = row["性别"]
    birth = row["出生年份"]
    obs_start = row["观察起点"]
    obs_end = row["观察终点"]
    weight = float(row["sample_weight"])
    first_claim_date = row["first_claim_date"]
    has_event = int(row["has_first_claim"])

    if pd.isna(birth) or pd.isna(obs_start) or pd.isna(obs_end) or obs_end < obs_start:
        return []

    # 有首次住院：随访截止到首次住院；否则截止到观察终点。
    # 注意：即使事件发生在 85 岁以后，下面的单岁窗口也只会截到 [85,86)，不会把窗口外事件标为窗口内事件。
    follow_end = first_claim_date if has_event == 1 and pd.notna(first_claim_date) else obs_end
    follow_end = min(follow_end, obs_end)

    rows = []

    for age_left in range(min_age, max_age + 1):
        age_right = age_left + 1
        band_start = birth + pd.DateOffset(years=age_left)
        band_end = birth + pd.DateOffset(years=age_right)

        left = max(obs_start, band_start)
        right = min(follow_end, band_end)

        if right > left:
            exposure_year = (right - left).days / 365.25
            rows.append({
                "person_id": person_id,
                "性别": sex,
                "age_range": age_band_label(age_left),
                "age_left": age_left,
                "age_right": age_right,
                "age_mid": age_left + 0.5,
                "interval_start": left,
                "interval_end": right,
                "exposure": exposure_year,
                "sample_weight": weight,
                "source_sheet": row["source_sheet"],
                "first_claim_date": first_claim_date if has_event == 1 else pd.NaT,
                "has_first_claim_person": 0,
            })

    # 极端情况：事件发生在观察起点当天，right > left 可能造不出暴露片段。
    # 只在事件年龄落入 [min_age, max_age] 时补一个很小的暴露时间；窗口外事件直接丢掉/视为窗口外。
    if has_event == 1 and len(rows) == 0 and pd.notna(first_claim_date):
        event_age = (first_claim_date - birth).days / 365.25
        age_left = int(np.floor(event_age))
        if min_age <= age_left <= max_age:
            age_right = age_left + 1
            band_end = birth + pd.DateOffset(years=age_right)
            tiny_end = min(obs_start + pd.Timedelta(days=min_event_exposure_days), band_end, obs_end)
            if tiny_end <= obs_start:
                tiny_end = obs_start + pd.Timedelta(days=min_event_exposure_days)
            rows.append({
                "person_id": person_id,
                "性别": sex,
                "age_range": age_band_label(age_left),
                "age_left": age_left,
                "age_right": age_right,
                "age_mid": age_left + 0.5,
                "interval_start": obs_start,
                "interval_end": tiny_end,
                "exposure": min_event_exposure_days / 365.25,
                "sample_weight": weight,
                "source_sheet": row["source_sheet"],
                "first_claim_date": first_claim_date,
                "has_first_claim_person": 0,
            })

    # 默认全部视为未发病片段；只有首次住院日真正落在某个保留的单岁片段内，才标 y=1。
    for r in rows:
        r["claim_count"] = 0
        r["y"] = 0

    if has_event == 1 and len(rows) > 0 and pd.notna(first_claim_date):
        event_candidates = [
            k for k, r in enumerate(rows)
            if r["interval_start"] <= first_claim_date <= r["interval_end"]
            and min_age <= int(r["age_left"]) <= max_age
        ]
        if event_candidates:
            event_idx = event_candidates[-1]
            rows[event_idx]["claim_count"] = 1
            rows[event_idx]["y"] = 1

    event_in_kept_window = int(any(r["claim_count"] == 1 for r in rows))

    for r in rows:
        r["has_first_claim_person"] = event_in_kept_window
        r["weighted_exposure"] = r["exposure"] * r["sample_weight"]
        r["weighted_claim_count"] = r["claim_count"] * r["sample_weight"]
        r["policy_count"] = r["sample_weight"]

    return rows

def make_person_period(base: pd.DataFrame, min_age: int = 30, max_age: int = 85) -> pd.DataFrame:
    all_rows = []
    for _, row in base.iterrows():
        all_rows.extend(split_one_person(row, min_age=min_age, max_age=max_age))

    data = pd.DataFrame(all_rows)
    if data.empty:
        raise ValueError("切分后的 person-period 数据为空，请检查日期列和观察期。")

    data = data[data["exposure"] > 0].copy()
    data["log_exposure"] = np.log(data["exposure"])
    # 按 person_id 的数字部分进行自然排序
    data["_person_prefix"] = data["person_id"].str.extract(r"^([A-Za-z]+)_", expand=False)

    data["_person_num"] = pd.to_numeric(
        data["person_id"].str.extract(r"_(\d+\.?\d*)$", expand=False),
        errors="coerce"
    )

    # C_1, C_2, ..., C_10；N_1, N_2, ..., N_10
    data = (
        data
        .sort_values(["_person_prefix", "_person_num", "interval_start"])
        .drop(columns=["_person_prefix", "_person_num"])
        .reset_index(drop=True)
    )
    data["segment_id"] = np.arange(len(data))

    return data


def stratified_person_split(
    person_table: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    按 person_id 划分 train/val/test，并尽量按是否理赔分层。
    """
    rng = np.random.default_rng(seed)
    parts = []

    for event_value, g in person_table.groupby("has_first_claim_person"):
        ids = g["person_id"].to_numpy()
        rng.shuffle(ids)

        n = len(ids)
        n_train = int(round(n * train_size))
        n_val = int(round(n * val_size))

        # 保证不要越界
        n_train = min(n_train, n)
        n_val = min(n_val, max(n - n_train, 0))

        train_ids = ids[:n_train]
        val_ids = ids[n_train:n_train + n_val]
        test_ids = ids[n_train + n_val:]

        parts.append(pd.DataFrame({"person_id": train_ids, "split": "train"}))
        parts.append(pd.DataFrame({"person_id": val_ids, "split": "val"}))
        parts.append(pd.DataFrame({"person_id": test_ids, "split": "test"}))

    split = pd.concat(parts, ignore_index=True)
    return split


def main():
    print("当前工作目录：", Path.cwd())
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel_path", type=str, default="../某医疗险数据.xlsx")
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=123333)
    # parser.add_argument("--seed", type=int, default=1233)
    parser.add_argument("--train_size", type=float, default=0.70)
    parser.add_argument("--val_size", type=float, default=0.10)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=85, help="保留到多少岁，包含该年龄。默认 85 表示保留 [85,86) 这一岁。")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = args.excel_path
    print(f"读取 Excel：{excel_path}")

    xls = pd.ExcelFile(excel_path)
    print("所有 sheet：", xls.sheet_names)

    df_no_claim = pd.read_excel(excel_path, sheet_name="无理赔")
    df_claim = pd.read_excel(excel_path, sheet_name="有理赔")

    df_no_claim.columns = df_no_claim.columns.astype(str).str.strip() #转成字符串 并 删去空格
    df_claim.columns = df_claim.columns.astype(str).str.strip()

    # 两张表合并成一张基础人群表
    base = build_base_population(df_no_claim, df_claim)
    base.to_csv(output_dir / "base_population_first_claim.csv", index=False, encoding="utf-8-sig")

    data = make_person_period(base, min_age=args.min_age, max_age=args.max_age)

    person_table = (
        data
        .groupby("person_id", as_index=False)
        .agg(
            has_first_claim_person=("has_first_claim_person", "max"),
        )
    )

    split = stratified_person_split(
        person_table,
        train_size=args.train_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    data = data.merge(split, on="person_id", how="left")
    if data["split"].isna().any():
        raise RuntimeError("存在未被划分到 train/val/test 的 person_id。")

    # 排序年龄段
    # 排序年龄段
    age_order = [age_band_label(i) for i in range(args.min_age, args.max_age + 1)]
    age_order = list(dict.fromkeys(age_order))

    data["age_range"] = pd.Categorical(
        data["age_range"],
        categories=age_order,
        ordered=True
    )

    data = data.sort_values(["split", "性别", "age_left", "person_id"]).reset_index(drop=True)

    # 保存
    data.to_csv(output_dir / "person_period_all.csv", index=False, encoding="utf-8-sig")
    # data.to_excel(output_dir / "person_period_all.xlsx", index=False)

    for sp in ["train", "val", "test"]:
        sub = data[data["split"] == sp].copy()
        sub.to_csv(output_dir / f"person_period_{sp}.csv", index=False, encoding="utf-8-sig")

    # split.to_csv(output_dir / "person_split.csv", index=False, encoding="utf-8-sig")

    summary = (
        data
        .groupby("split", observed=False)
        .agg(
            n_segments=("segment_id", "count"),
            n_persons=("person_id", "nunique"),
            policy_count=("policy_count", "sum"),
            weighted_exposure=("weighted_exposure", "sum"),
            weighted_claim_count=("weighted_claim_count", "sum"),
        )
        .reset_index()
    )
    summary["raw_rate_per_year"] = summary["weighted_claim_count"] / summary["weighted_exposure"]
    summary["rate_per_10000"] = summary["raw_rate_per_year"] * 10000
    summary.to_csv(output_dir / "data_processing_summary.csv", index=False, encoding="utf-8-sig")

    print("数据处理完成。输出文件：")
    print("base_population_first_claim.csv")
    print("person_period_all.csv")
    print("person_period_train.csv")
    print("person_period_val.csv")
    print("person_period_test.csv")
    print("data_processing_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
