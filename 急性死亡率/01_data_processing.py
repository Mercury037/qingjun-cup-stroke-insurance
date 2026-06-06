# -*- coding: utf-8 -*-
"""
01_data_processing.py

作用：
1. 读取 Excel 中的“数据”sheet；
2. 不再剔除“后遗症鉴定日期”非空的样本，所有重疾险记录都进入急性死亡率风险集；
3. 只有“后遗症鉴定日期”为空，且“死亡日期”非空并位于观察期内，才记为脑中风急性死亡事件；
4. 有后遗症记录的样本保留在分母中，但 claim_count / y 记为 0；
5. 对每一行汇总记录，用“保单数”作为 sample_weight；
6. 按 1 岁年龄段切分观察期，并只保留指定年龄区间；
7. 计算每个 person-period 片段的：
   - exposure：该单岁年龄段内的暴露年数；
   - y / claim_count：该单岁年龄段内是否发生急性死亡事件；
   - sample_weight：该行代表的保单数权重；
   - weighted_exposure：加权暴露年数；
   - weighted_claim_count：加权急性死亡事件数；
   - policy_count：该单岁年龄段内的保单数贡献；
8. 按 person_id 划分 train / val / test，避免同一条汇总记录出现在不同集合中。

默认输入：
    ./某重疾险数据.xlsx

默认输出到当前文件夹：
    base_population_stroke_acute_death.csv
    person_period_all.csv
    person_period_train.csv
    person_period_val.csv
    person_period_test.csv
    data_processing_summary.csv

注意：
- 这里计算的是“全体重疾险投保人口径下的脑中风急性死亡发生率”；
- 急性死亡事件定义为：后遗症鉴定日期为空，并且死亡日期在观察期内；
- 为了兼容后续 02--06 脚本，事件列名仍保留为 claim_count / weighted_claim_count；
  但在这一版中 claim_count=1 表示“急性死亡事件”，不是后遗症理赔事件。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEQUELAE_DATE_COL = "后遗症鉴定日期"
EVENT_DATE_COL = "死亡日期"
SHEET_NAME_DEFAULT = "数据"
REQUIRED_DATA_COLS = ["性别", "出生年份", "观察起点", "观察终点", EVENT_DATE_COL, SEQUELAE_DATE_COL, "保单数"]


def safe_weight(s: pd.Series) -> pd.Series:
    w = pd.to_numeric(s, errors="coerce").fillna(1.0)
    w = w.clip(lower=0.0)
    return w


def age_band_label(age_left: int) -> str:
    """单岁年龄组标签，例如 30, 31, ..., 85。"""
    return str(int(age_left))


def _add_years(ts: pd.Timestamp, years: int) -> pd.Timestamp:
    """比 pd.DateOffset(years=...) 更快的加整年函数；兼容 2 月 29 日。"""
    ts = pd.Timestamp(ts)
    try:
        return ts.replace(year=ts.year + int(years))
    except ValueError:
        # 例如 2 月 29 日加到非闰年，统一落到 2 月 28 日。
        return ts.replace(year=ts.year + int(years), day=28)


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

    for col in ["出生年份", "观察起点", "观察终点", EVENT_DATE_COL, SEQUELAE_DATE_COL]:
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

    急性死亡率口径：
    1. 不剔除“后遗症鉴定日期”非空的样本，所有重疾险记录都进入风险集；
    2. 只有“后遗症鉴定日期”为空，且“死亡日期”非空并位于观察期内，才认为发生急性死亡事件；
    3. 有后遗症记录的样本保留在分母中，但 has_first_claim=0；
    4. 未发生急性死亡事件者暴露到观察终点。
    """
    data = normalize_columns(df_data).reset_index(drop=True).copy()

    data["person_id"] = "P_" + (data.index + 1).astype(str)
    data["sample_weight"] = safe_weight(data["保单数"])

    sequelae_date = data[SEQUELAE_DATE_COL]
    event_date = data[EVENT_DATE_COL]

    has_sequelae_record = sequelae_date.notna()
    death_in_window = (
        event_date.notna()
        & (event_date >= data["观察起点"])
        & (event_date <= data["观察终点"])
    )

    # 核心口径：后遗症与急性死亡互斥；只有没有后遗症记录且观察期内死亡，才记为急性死亡事件。
    acute_death_event = (~has_sequelae_record) & death_in_window

    data["first_claim_date"] = event_date.where(acute_death_event, pd.NaT)
    data["acute_death_date"] = data["first_claim_date"]
    data["sequelae_assessment_date"] = sequelae_date
    data["has_sequelae_record"] = has_sequelae_record.astype(int)
    data["death_in_observation_window"] = death_in_window.astype(int)
    data["has_first_claim"] = acute_death_event.astype(int)
    data["source_sheet"] = SHEET_NAME_DEFAULT

    base_cols = [
        "person_id", "性别", "出生年份", "观察起点", "观察终点",
        "sample_weight", "first_claim_date", "acute_death_date",
        EVENT_DATE_COL, "sequelae_assessment_date", SEQUELAE_DATE_COL,
        "has_sequelae_record", "death_in_observation_window",
        "has_first_claim", "source_sheet",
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

    对急性死亡事件：
    - 只有 build_base_population 已经判定 has_first_claim=1 的记录才会作为事件；
    - 有后遗症记录的样本 has_first_claim=0，保留在风险集并暴露到观察终点；
    - 若急性死亡日期在保留年龄窗口内，则暴露时间只计算到死亡日期，并在对应单岁片段上标 y=1。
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

    # 急性死亡事件：随访截止到死亡日期；否则截止到观察终点。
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
        band_start = _add_years(birth, age_left)
        band_end = _add_years(birth, age_right)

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
                "acute_death_date": first_claim_date if event_observed else pd.NaT,
                EVENT_DATE_COL: row.get(EVENT_DATE_COL, pd.NaT),
                "sequelae_assessment_date": row.get("sequelae_assessment_date", pd.NaT),
                "has_first_claim_person": 0,
            })

    # 极端情况：死亡发生在观察起点当天，right > left 可能造不出暴露片段。
    if event_observed and len(rows) == 0:
        event_age = (first_claim_date - birth).days / 365.25
        age_left = int(np.floor(event_age))
        if min_age <= age_left <= max_age:
            age_right = age_left + 1
            band_end = _add_years(birth, age_right)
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
                "acute_death_date": first_claim_date,
                EVENT_DATE_COL: row.get(EVENT_DATE_COL, pd.NaT),
                "sequelae_assessment_date": row.get("sequelae_assessment_date", pd.NaT),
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


def _make_birthday_array(year: np.ndarray, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """批量构造生日日期；对 2 月 29 日落到非闰年的情况改成 2 月 28 日。"""
    dates = pd.to_datetime({"year": year, "month": month, "day": day}, errors="coerce")
    dates_arr = dates.to_numpy(dtype="datetime64[ns]")

    invalid = pd.isna(dates_arr)
    if invalid.any():
        fix = invalid & (month == 2) & (day == 29)
        if fix.any():
            day2 = day.copy()
            day2[fix] = 28
            dates2 = pd.to_datetime({"year": year, "month": month, "day": day2}, errors="coerce")
            dates2_arr = dates2.to_numpy(dtype="datetime64[ns]")
            dates_arr[fix] = dates2_arr[fix]
    return dates_arr


def make_person_period(base: pd.DataFrame, min_age: int = 30, max_age: int = 85, include_detail: bool = False) -> pd.DataFrame:
    """
    向量化构造 person-period 数据。

    原始版本逐行 iterrows + DateOffset，在 30 多万行 Excel 上会很慢；这里先批量展开年龄段，
    再统一计算每个片段的 interval_start / interval_end / exposure。
    """
    base = base.reset_index(drop=True).copy()
    n = len(base)
    if n == 0:
        raise ValueError("基础样本为空。")

    birth = pd.to_datetime(base["出生年份"], errors="coerce")
    obs_start = pd.to_datetime(base["观察起点"], errors="coerce")
    obs_end = pd.to_datetime(base["观察终点"], errors="coerce")
    first_claim = pd.to_datetime(base["first_claim_date"], errors="coerce")
    has_event_raw = base["has_first_claim"].astype(int).to_numpy()

    valid = birth.notna() & obs_start.notna() & obs_end.notna() & (obs_end >= obs_start)
    if not valid.all():
        base = base.loc[valid].reset_index(drop=True)
        birth = birth.loc[valid].reset_index(drop=True)
        obs_start = obs_start.loc[valid].reset_index(drop=True)
        obs_end = obs_end.loc[valid].reset_index(drop=True)
        first_claim = first_claim.loc[valid].reset_index(drop=True)
        has_event_raw = base["has_first_claim"].astype(int).to_numpy()
        n = len(base)

    event_observed = (
        (has_event_raw == 1)
        & first_claim.notna().to_numpy()
        & (first_claim >= obs_start).to_numpy()
        & (first_claim <= obs_end).to_numpy()
    )

    follow_end = obs_end.copy()
    follow_end.loc[event_observed] = first_claim.loc[event_observed]

    approx_start_age = np.floor((obs_start - birth).dt.days.to_numpy() / 365.25).astype(int) - 1
    approx_end_age = np.ceil((follow_end - birth).dt.days.to_numpy() / 365.25).astype(int) + 1
    loop_start = np.maximum(min_age, approx_start_age)
    loop_end = np.minimum(max_age, approx_end_age)
    counts = np.maximum(loop_end - loop_start + 1, 0).astype(np.int64)

    total = int(counts.sum())
    if total == 0:
        raise ValueError("切分后的 person-period 数据为空，请检查日期列、观察期以及年龄范围。")

    base_idx = np.repeat(np.arange(n), counts)
    starts_rep = np.repeat(loop_start, counts)
    block_starts = np.repeat(np.cumsum(counts) - counts, counts)
    age_left = starts_rep + (np.arange(total, dtype=np.int64) - block_starts)
    age_right = age_left + 1

    birth_year = birth.dt.year.to_numpy(dtype=np.int64)
    birth_month = birth.dt.month.to_numpy(dtype=np.int64)
    birth_day = birth.dt.day.to_numpy(dtype=np.int64)

    by = birth_year[base_idx]
    bm = birth_month[base_idx]
    bd = birth_day[base_idx]
    band_start = _make_birthday_array(by + age_left, bm, bd)
    band_end = _make_birthday_array(by + age_right, bm, bd)

    obs_start_arr = obs_start.to_numpy(dtype="datetime64[ns]")[base_idx]
    follow_end_arr = follow_end.to_numpy(dtype="datetime64[ns]")[base_idx]

    left = np.maximum(obs_start_arr, band_start)
    right = np.minimum(follow_end_arr, band_end)
    keep = right > left

    base_idx = base_idx[keep]
    age_left = age_left[keep]
    age_right = age_right[keep]
    left = left[keep]
    right = right[keep]

    exposure = (right - left) / np.timedelta64(1, "D") / 365.25

    first_claim_arr_all = first_claim.to_numpy(dtype="datetime64[ns]")
    event_observed_rep = event_observed[base_idx]
    first_claim_rep = first_claim_arr_all[base_idx]
    claim_count = (
        event_observed_rep
        & (first_claim_rep >= left)
        & (first_claim_rep <= right)
    ).astype(np.int8)

    event_by_base = np.zeros(n, dtype=np.int8)
    np.maximum.at(event_by_base, base_idx, claim_count)
    has_first_claim_person = event_by_base[base_idx]

    person_id_arr = base["person_id"].astype(str).to_numpy()[base_idx]
    sex_arr = base["性别"].astype(str).to_numpy()[base_idx]
    weight_arr = base["sample_weight"].astype(float).to_numpy()[base_idx]
    data_dict = {
        "person_id": person_id_arr,
        "性别": sex_arr,
        "age_range": age_left.astype(str),
        "age_left": age_left.astype(np.int16),
        "age_right": age_right.astype(np.int16),
        "age_mid": age_left.astype(float) + 0.5,
        "exposure": exposure.astype(float),
        "sample_weight": weight_arr,
        "has_first_claim_person": has_first_claim_person.astype(np.int8),
        "claim_count": claim_count.astype(np.int8),
        "y": claim_count.astype(np.int8),
    }
    if include_detail:
        source_arr = base["source_sheet"].astype(str).to_numpy()[base_idx]
        death_arr = pd.to_datetime(base[EVENT_DATE_COL], errors="coerce").to_numpy(dtype="datetime64[ns]")[base_idx]
        sequelae_arr = pd.to_datetime(base["sequelae_assessment_date"], errors="coerce").to_numpy(dtype="datetime64[ns]")[base_idx]
        nat = np.datetime64("NaT", "ns")
        event_date_out = np.where(event_observed_rep, first_claim_rep, nat)
        data_dict.update({
            "interval_start": left,
            "interval_end": right,
            "source_sheet": source_arr,
            "first_claim_date": event_date_out,
            "acute_death_date": event_date_out,
            EVENT_DATE_COL: death_arr,
            "sequelae_assessment_date": sequelae_arr,
        })
    data = pd.DataFrame(data_dict)

    # 极端情况：死亡发生在观察起点当天，普通切分可能没有正暴露片段；补一个极小暴露片段。
    missing_event_base = np.where(event_observed & (event_by_base == 0))[0]
    extra_rows = []
    for i in missing_event_base:
        event_date = first_claim.iloc[i]
        event_age = (event_date - birth.iloc[i]).days / 365.25
        aleft = int(np.floor(event_age))
        if min_age <= aleft <= max_age:
            aright = aleft + 1
            b_end = _add_years(birth.iloc[i], aright)
            tiny_end = min(obs_start.iloc[i] + pd.Timedelta(days=0.5), b_end, obs_end.iloc[i])
            if tiny_end <= obs_start.iloc[i]:
                tiny_end = obs_start.iloc[i] + pd.Timedelta(days=0.5)
            rec = {
                "person_id": base.loc[i, "person_id"],
                "性别": base.loc[i, "性别"],
                "age_range": age_band_label(aleft),
                "age_left": aleft,
                "age_right": aright,
                "age_mid": aleft + 0.5,
                "exposure": 0.5 / 365.25,
                "sample_weight": float(base.loc[i, "sample_weight"]),
                "has_first_claim_person": 1,
                "claim_count": 1,
                "y": 1,
            }
            if include_detail:
                rec.update({
                    "interval_start": obs_start.iloc[i],
                    "interval_end": tiny_end,
                    "source_sheet": base.loc[i, "source_sheet"],
                    "first_claim_date": event_date,
                    "acute_death_date": event_date,
                    EVENT_DATE_COL: base.loc[i, EVENT_DATE_COL],
                    "sequelae_assessment_date": row.get("sequelae_assessment_date", pd.NaT),
                })
            extra_rows.append(rec)
    if extra_rows:
        data = pd.concat([data, pd.DataFrame(extra_rows)], ignore_index=True)

    data = data[data["exposure"] > 0].copy()
    data["weighted_exposure"] = data["exposure"] * data["sample_weight"]
    data["weighted_claim_count"] = data["claim_count"] * data["sample_weight"]
    data["policy_count"] = data["sample_weight"]
    data["log_exposure"] = np.log(data["exposure"])
    data["segment_id"] = np.arange(len(data))

    return data.reset_index(drop=True)


def write_csv_fast(
    df: pd.DataFrame,
    path: Path,
    chunksize: int = 100000,
    float_format: str = "%.10g",
    verbose: bool = True,
) -> None:
    """分块写 CSV，避免单次 to_csv 在大文件上非常慢或占用过多内存。"""
    path = Path(path)
    if path.exists():
        path.unlink()
    n = len(df)
    for start in range(0, n, chunksize):
        part = df.iloc[start:start + chunksize]
        part.to_csv(
            path,
            mode="w" if start == 0 else "a",
            header=(start == 0),
            index=False,
            encoding="utf-8-sig" if start == 0 else "utf-8",
            float_format=float_format,
        )
        if verbose:
            done = min(start + chunksize, n)
            print(f"  写入 {path.name}: {done:,}/{n:,}", flush=True)


def stratified_person_split(
    person_table: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    seed: int = 2026,
) -> pd.DataFrame:
    """按 person_id 划分 train/val/test，并尽量按是否发生急性死亡事件分层。"""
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
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--train_size", type=float, default=0.70)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=85, help="保留到多少岁，包含该年龄。默认 85 表示保留 [85,86) 这一岁。")
    parser.add_argument(
        "--save_detail_columns",
        action="store_true",
        help="默认只保存建模所需的精简列；开启后额外保留 interval_start、interval_end、事件日期等明细列。",
    )
    parser.add_argument(
        "--skip_all_file",
        action="store_true",
        help="只输出 train/val/test，不额外输出 person_period_all.csv；大数据时可明显减少写盘时间。",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = Path(args.excel_path)
    print(f"读取 Excel：{excel_path}")
    print(f"读取 sheet：{args.sheet_name}")

    df_data = read_raw_data(excel_path, sheet_name=args.sheet_name)
    print("字段：", list(df_data.columns))

    base = build_base_population(df_data)
    base.to_csv(output_dir / "base_population_stroke_acute_death.csv", index=False, encoding="utf-8-sig")

    data = make_person_period(base, min_age=args.min_age, max_age=args.max_age, include_detail=args.save_detail_columns)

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

    # 模型训练和评价并不依赖日期明细列。默认输出精简列，可以显著减小 CSV 体积和写盘时间；
    # 如需核对每个片段的起止日期，可加 --save_detail_columns 输出全量明细列。
    model_cols = [
        "person_id", "性别", "age_range", "age_left", "age_right", "age_mid",
        "exposure", "sample_weight", "has_first_claim_person",
        "claim_count", "y", "weighted_exposure", "weighted_claim_count",
        "policy_count", "log_exposure", "segment_id", "split",
    ]
    output_data = data if args.save_detail_columns else data[model_cols]

    print(f"person-period 切分完成：{len(output_data):,} 行，开始写出 CSV。")
    if args.skip_all_file:
        print("已按 --skip_all_file 跳过 person_period_all.csv。")
    else:
        write_csv_fast(output_data, output_dir / "person_period_all.csv")

    for sp in ["train", "val", "test"]:
        sub = output_data.loc[output_data["split"] == sp]
        write_csv_fast(sub, output_dir / f"person_period_{sp}.csv")
        print(f"已写出 person_period_{sp}.csv：{len(sub):,} 行")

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

    n_raw = len(df_data)
    n_retained = len(base)
    n_with_sequelae = int(base["has_sequelae_record"].sum())
    n_death_in_window = int(base["death_in_observation_window"].sum())
    n_acute_death_event = int(base["has_first_claim"].sum())
    extra = pd.DataFrame({
        "item": [
            "raw_records",
            "retained_records_in_risk_set",
            "records_with_sequelae_date_retained_as_non_event",
            "death_records_in_observation_window_before_sequelae_rule",
            "acute_death_events_no_sequelae_and_death_in_window",
        ],
        "value": [
            n_raw,
            n_retained,
            n_with_sequelae,
            n_death_in_window,
            n_acute_death_event,
        ],
    })
    summary.to_csv(output_dir / "data_processing_summary.csv", index=False, encoding="utf-8-sig")
    extra.to_csv(output_dir / "data_processing_filter_summary.csv", index=False, encoding="utf-8-sig")

    print("数据处理完成。输出文件：")
    print("base_population_stroke_acute_death.csv")
    print("person_period_all.csv")
    print("person_period_train.csv")
    print("person_period_val.csv")
    print("person_period_test.csv")
    print("data_processing_summary.csv")
    print("data_processing_filter_summary.csv")
    print("保留进入风险集记录数：", n_retained)
    print("其中有后遗症记录、作为非急性死亡事件保留的记录数：", n_with_sequelae)
    print("观察期内死亡记录数（应用后遗症互斥规则前）：", n_death_in_window)
    print("最终急性死亡事件记录数：", n_acute_death_event)
    print(summary)


if __name__ == "__main__":
    main()
