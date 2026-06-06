# -*- coding: utf-8 -*-
"""
01_data_processing.py

作用：
1. 读取 Excel 中的“数据”sheet；
2. 以“后遗症鉴定日期”作为脑中风后遗症理赔事件日期；
3. 对每一行汇总记录，用“保单数”作为 sample_weight；
4. 按 1 岁年龄段切分观察期，并只保留指定年龄区间；
5. 计算每个 person-period 片段的：
   - exposure：该单岁年龄段内的暴露年数；
   - y / claim_count：该单岁年龄段内是否发生脑中风后遗症事件；
   - sample_weight：该行代表的保单数权重；
   - weighted_exposure：加权暴露年数；
   - weighted_claim_count：加权脑中风后遗症事件数；
   - policy_count：该单岁年龄段内的保单数贡献；
6. 按 person_id 划分 train / val / test，避免同一条汇总记录出现在不同集合中。

默认输入：
    ./某重疾险数据.xlsx

默认输出到当前文件夹：
    base_population_stroke_sequelae.csv
    person_period_all.csv
    person_period_train.csv
    person_period_val.csv
    person_period_test.csv
    data_processing_summary.csv

注意：
- 这里计算的是“脑中风后遗症理赔发生率”，不是医学意义上的脑中风发病率。
- “死亡日期”不作为脑中风后遗症事件，只作为已经体现在“观察终点”中的退出/删失信息保留。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EVENT_DATE_COL = "后遗症鉴定日期"
DEATH_DATE_COL = "死亡日期"
SHEET_NAME_DEFAULT = "数据"
REQUIRED_DATA_COLS = ["性别", "出生年份", "观察起点", "观察终点", EVENT_DATE_COL, "保单数"]


def safe_weight(s: pd.Series) -> pd.Series:
    w = pd.to_numeric(s, errors="coerce").fillna(1.0)
    w = w.clip(lower=0.0)
    return w


def age_band_label(age_left: int) -> str:
    """单岁年龄组标签，例如 30, 31, ..., 85。"""
    return str(int(age_left))


def _coerce_date_series(s: pd.Series) -> pd.Series:
    """
    稳健地把日期列转成 datetime。

    当前 Excel 中日期一般会被 pandas 直接读成 datetime；
    这里额外兼容两种常见情况：
    1. 只有年份，例如 1930；
    2. Excel 日期序列号，例如 37257。
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce")

    numeric = pd.to_numeric(s, errors="coerce")
    non_na = numeric.dropna()
    if not non_na.empty:
        med = float(non_na.median())
        # 形如 1930、1955 这种出生年份，统一记为当年 1 月 1 日。
        if 1800 <= med <= 2200:
            years = numeric.round().astype("Int64")
            out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
            mask = years.notna()
            out.loc[mask] = pd.to_datetime(years.loc[mask].astype(str) + "-01-01", errors="coerce")
            return out
        # 形如 37257 这种 Excel 日期序列号。
        if med > 10000:
            return pd.to_datetime(numeric, errors="coerce", unit="D", origin="1899-12-30")

    return pd.to_datetime(s, errors="coerce")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    missing = [c for c in REQUIRED_DATA_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            "数据 sheet 缺少必要字段：" + ", ".join(missing)
            + f"。当前字段为：{list(df.columns)}"
        )

    for col in ["出生年份", "观察起点", "观察终点", EVENT_DATE_COL, DEATH_DATE_COL]:
        if col in df.columns:
            df[col] = _coerce_date_series(df[col])

    return df


def read_raw_data(excel_path: Path, sheet_name: str = SHEET_NAME_DEFAULT) -> pd.DataFrame:
    xls = pd.ExcelFile(excel_path)
    if sheet_name not in xls.sheet_names:
        raise ValueError(
            f"Excel 必须包含 '{sheet_name}' 这个 sheet。当前 sheet={xls.sheet_names}"
        )
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    return normalize_columns(df)


def build_base_population(df_data: pd.DataFrame) -> pd.DataFrame:
    """
    构造汇总记录层面的基础表。

    每一行代表一批同质保单，用“保单数”作为 sample_weight。
    后遗症鉴定日期非空且位于观察期内时，认为发生了脑中风后遗症理赔事件。
    """
    data = normalize_columns(df_data).reset_index(drop=True)
    data["person_id"] = "P_" + (data.index + 1).astype(str)
    data["sample_weight"] = safe_weight(data["保单数"])

    event_date = data[EVENT_DATE_COL]
    in_window = event_date.notna() & (event_date >= data["观察起点"]) & (event_date <= data["观察终点"])

    data["first_claim_date"] = event_date.where(in_window, pd.NaT)
    data["sequelae_assessment_date"] = data["first_claim_date"]
    data["has_first_claim"] = in_window.astype(int)
    data["source_sheet"] = SHEET_NAME_DEFAULT

    if DEATH_DATE_COL not in data.columns:
        data[DEATH_DATE_COL] = pd.NaT

    base_cols = [
        "person_id", "性别", "出生年份", "观察起点", "观察终点",
        "sample_weight", "first_claim_date", "sequelae_assessment_date",
        DEATH_DATE_COL, "has_first_claim", "source_sheet",
    ]
    return data[base_cols].copy().reset_index(drop=True)


def split_one_person(
    row: pd.Series,
    min_age: int = 30,
    max_age: int = 85,
    min_event_exposure_days: float = 0.5,
):
    """
    将一条汇总记录的观察期按 1 岁年龄段切开，并只保留 [min_age, max_age]。

    对脑中风后遗症事件：
    - 若后遗症鉴定日期在观察期和保留年龄窗口内，则暴露时间只计算到该日期，
      并在对应单岁片段上标 y=1；
    - 若后遗症鉴定日期为空，则视为右删失，暴露到观察终点；
    - 若后遗症鉴定日期在保留年龄窗口外，则窗口内只贡献未事件暴露。
    """
    person_id = row["person_id"]
    sex = row["性别"]
    birth = row["出生年份"]
    obs_start = row["观察起点"]
    obs_end = row["观察终点"]
    weight = float(row["sample_weight"])
    first_claim_date = row["first_claim_date"]
    has_event_raw = int(row["has_first_claim"])

    if pd.isna(birth) or pd.isna(obs_start) or pd.isna(obs_end) or obs_end < obs_start:
        return []

    event_observed = (
        has_event_raw == 1
        and pd.notna(first_claim_date)
        and obs_start <= first_claim_date <= obs_end
    )

    # 脑中风后遗症事件：随访截止到后遗症鉴定日期；否则截止到观察终点。
    follow_end = first_claim_date if event_observed else obs_end
    follow_end = min(follow_end, obs_end)

    rows = []

    # 只遍历和观察期有可能重叠的年龄，避免对所有年龄做无效循环。
    approx_start_age = int(np.floor((obs_start - birth).days / 365.25)) - 1
    approx_end_age = int(np.ceil((follow_end - birth).days / 365.25)) + 1
    loop_start = max(min_age, approx_start_age)
    loop_end = min(max_age, approx_end_age)

    for age_left in range(loop_start, loop_end + 1):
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
                "first_claim_date": first_claim_date if event_observed else pd.NaT,
                "sequelae_assessment_date": first_claim_date if event_observed else pd.NaT,
                DEATH_DATE_COL: row.get(DEATH_DATE_COL, pd.NaT),
                "has_first_claim_person": 0,
            })

    # 极端情况：事件发生在观察起点当天，right > left 可能造不出暴露片段。
    if event_observed and len(rows) == 0:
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
                "sequelae_assessment_date": first_claim_date,
                DEATH_DATE_COL: row.get(DEATH_DATE_COL, pd.NaT),
                "has_first_claim_person": 0,
            })

    for r in rows:
        r["claim_count"] = 0
        r["y"] = 0

    if event_observed and len(rows) > 0:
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

    data["_person_prefix"] = data["person_id"].str.extract(r"^([A-Za-z]+)_", expand=False)
    data["_person_num"] = pd.to_numeric(
        data["person_id"].str.extract(r"_(\d+\.?\d*)$", expand=False),
        errors="coerce"
    )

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
    """按 person_id 划分 train/val/test，并尽量按是否发生脑中风后遗症事件分层。"""
    rng = np.random.default_rng(seed)
    parts = []

    for event_value, g in person_table.groupby("has_first_claim_person"):
        ids = g["person_id"].to_numpy()
        rng.shuffle(ids)

        n = len(ids)
        n_train = int(round(n * train_size))
        n_val = int(round(n * val_size))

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
    parser.add_argument("--excel_path", type=str, default="../某重疾险数据.xlsx")
    parser.add_argument("--sheet_name", type=str, default=SHEET_NAME_DEFAULT)
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=444443)
    parser.add_argument("--train_size", type=float, default=0.8)
    parser.add_argument("--val_size", type=float, default=0.01)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=80, help="保留到多少岁，包含该年龄。默认 85 表示保留 [85,86) 这一岁。")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = Path(args.excel_path)
    print(f"读取 Excel：{excel_path}")
    print(f"读取 sheet：{args.sheet_name}")

    df_data = read_raw_data(excel_path, sheet_name=args.sheet_name)
    print("字段：", list(df_data.columns))

    base = build_base_population(df_data)
    base.to_csv(output_dir / "base_population_stroke_sequelae.csv", index=False, encoding="utf-8-sig")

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

    age_order = [age_band_label(i) for i in range(args.min_age, args.max_age + 1)]
    age_order = list(dict.fromkeys(age_order))

    data["age_range"] = pd.Categorical(
        data["age_range"],
        categories=age_order,
        ordered=True
    )

    data = data.sort_values(["split", "性别", "age_left", "person_id"]).reset_index(drop=True)

    data.to_csv(output_dir / "person_period_all.csv", index=False, encoding="utf-8-sig")

    for sp in ["train", "val", "test"]:
        sub = data[data["split"] == sp].copy()
        sub.to_csv(output_dir / f"person_period_{sp}.csv", index=False, encoding="utf-8-sig")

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
    print("base_population_stroke_sequelae.csv")
    print("person_period_all.csv")
    print("person_period_train.csv")
    print("person_period_val.csv")
    print("person_period_test.csv")
    print("data_processing_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
