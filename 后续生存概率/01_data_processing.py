# -*- coding: utf-8 -*-
"""
01_data_processing.py

后遗症状态 -> 死亡 的转移概率数据处理脚本。

核心口径：
1. 只保留已经进入脑中风后遗症状态的记录，即“后遗症鉴定日期”非空且位于观察期内；
2. 观察起点改为“后遗症鉴定日期”；
3. 触发事件改为“死亡日期”；
4. 未死亡者暴露到正常观察终点，作为右删失；
5. 将每个样本从后遗症鉴定日期开始切成 person-period 片段，片段同时按：
   - 当前年龄 age_range；
   - 已处后遗症时间 duration_year，1,2,...,9,10+；
   进行切割；
6. 输出 person_period_train/val/test.csv，供 frequency、Poisson GLM、Poisson NN 使用；
7. 同时输出 survival_train/val/test.csv，供 Cox 模型使用。

默认输入：
    ../某重疾险数据.xlsx

默认输出：
    base_population_post_sequelae_death.csv
    person_period_all.csv
    person_period_train.csv / val.csv / test.csv
    survival_all.csv
    survival_train.csv / val.csv / test.csv
    data_processing_summary.csv
    data_processing_filter_summary.csv
"""

import argparse
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


SEQUELAE_DATE_COL = "后遗症鉴定日期"
EVENT_DATE_COL = "死亡日期"
SHEET_NAME_DEFAULT = "数据"
REQUIRED_DATA_COLS = ["性别", "出生年份", "观察起点", "观察终点", EVENT_DATE_COL, SEQUELAE_DATE_COL, "保单数"]


def safe_weight(s: pd.Series) -> pd.Series:
    w = pd.to_numeric(s, errors="coerce").fillna(1.0)
    return w.clip(lower=0.0)


def age_band_label(age_left: int) -> str:
    return str(int(age_left))


def duration_label(duration_index: int, max_duration_state: int = 10) -> str:
    if int(duration_index) >= int(max_duration_state):
        return f"{int(max_duration_state)}+"
    return str(int(duration_index))


def duration_order(max_duration_state: int = 10) -> List[str]:
    return [str(i) for i in range(1, max_duration_state)] + [f"{max_duration_state}+"]



def _make_shifted_dates(base_dates: pd.Series, years_offset: np.ndarray) -> np.ndarray:
    """批量给日期加整年，兼容 2 月 29 日。"""
    bd = pd.to_datetime(base_dates, errors="coerce")
    year = bd.dt.year.to_numpy(dtype=np.int64) + years_offset.astype(np.int64)
    month = bd.dt.month.to_numpy(dtype=np.int64)
    day = bd.dt.day.to_numpy(dtype=np.int64)
    dates = pd.to_datetime({"year": year, "month": month, "day": day}, errors="coerce")
    arr = dates.to_numpy(dtype="datetime64[ns]")
    invalid = pd.isna(arr)
    if invalid.any():
        fix = invalid & (month == 2) & (day == 29)
        if fix.any():
            day2 = day.copy()
            day2[fix] = 28
            dates2 = pd.to_datetime({"year": year, "month": month, "day": day2}, errors="coerce")
            arr[fix] = dates2.to_numpy(dtype="datetime64[ns]")[fix]
    return arr

def _add_years(ts: pd.Timestamp, years: int) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    try:
        return ts.replace(year=ts.year + int(years))
    except ValueError:
        return ts.replace(year=ts.year + int(years), day=28)


def _coerce_date_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce")

    numeric = pd.to_numeric(s, errors="coerce")
    non_na = numeric.dropna()
    if not non_na.empty:
        med = float(non_na.median())
        if 1800 <= med <= 2200:
            years = numeric.round().astype("Int64")
            out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
            mask = years.notna()
            out.loc[mask] = pd.to_datetime(years.loc[mask].astype(str) + "-01-01", errors="coerce")
            return out
        if med > 10000:
            return pd.to_datetime(numeric, errors="coerce", unit="D", origin="1899-12-30")

    return pd.to_datetime(s, errors="coerce")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    missing = [c for c in REQUIRED_DATA_COLS if c not in df.columns]
    if missing:
        raise ValueError("数据 sheet 缺少必要字段：" + ", ".join(missing) + f"。当前字段为：{list(df.columns)}")
    for col in ["出生年份", "观察起点", "观察终点", EVENT_DATE_COL, SEQUELAE_DATE_COL]:
        df[col] = _coerce_date_series(df[col])
    return df


def read_raw_data(excel_path: Path, sheet_name: str = SHEET_NAME_DEFAULT) -> pd.DataFrame:
    xls = pd.ExcelFile(excel_path)
    if sheet_name not in xls.sheet_names:
        raise ValueError(f"Excel 必须包含 '{sheet_name}' 这个 sheet。当前 sheet={xls.sheet_names}")
    return normalize_columns(pd.read_excel(excel_path, sheet_name=sheet_name))


def build_base_population(df_data: pd.DataFrame) -> pd.DataFrame:
    """构造后遗症人群基础表。"""
    data0 = normalize_columns(df_data).reset_index(drop=True)
    n_raw = len(data0)

    has_sequelae = data0[SEQUELAE_DATE_COL].notna()
    valid_dates = (
        data0["出生年份"].notna()
        & data0["观察起点"].notna()
        & data0["观察终点"].notna()
        & (data0["观察终点"] >= data0["观察起点"])
    )
    seq_in_window = (
        has_sequelae
        & valid_dates
        & (data0[SEQUELAE_DATE_COL] >= data0["观察起点"])
        & (data0[SEQUELAE_DATE_COL] <= data0["观察终点"])
    )

    data = data0.loc[seq_in_window].copy().reset_index(drop=True)
    data["person_id"] = "P_" + (data.index + 1).astype(str)
    data["sample_weight"] = safe_weight(data["保单数"])

    death = data[EVENT_DATE_COL]
    event_in_window = (
        death.notna()
        & (death >= data[SEQUELAE_DATE_COL])
        & (death <= data["观察终点"])
    )

    data["first_claim_date"] = death.where(event_in_window, pd.NaT)
    data["post_sequelae_death_date"] = data["first_claim_date"]
    data["sequelae_assessment_date"] = data[SEQUELAE_DATE_COL]
    data["has_first_claim"] = event_in_window.astype(int)
    data["source_sheet"] = SHEET_NAME_DEFAULT

    seq_date = data[SEQUELAE_DATE_COL]
    data["entry_age"] = (seq_date - data["出生年份"]).dt.days / 365.25
    data["entry_age_left"] = np.floor(data["entry_age"]).astype("Int64")
    data["entry_age_mid"] = data["entry_age_left"].astype(float) + 0.5
    data["entry_age_range"] = data["entry_age_left"].astype(str)

    follow_end = data["观察终点"].copy()
    follow_end.loc[event_in_window] = death.loc[event_in_window]
    data["follow_start"] = seq_date
    data["follow_end"] = follow_end
    data["duration_years"] = (follow_end - seq_date).dt.days / 365.25

    data["raw_records_before_filter"] = n_raw
    data["records_without_sequelae_date"] = int((~has_sequelae).sum())
    data["records_with_sequelae_outside_window_or_invalid"] = int(has_sequelae.sum() - len(data))

    base_cols = [
        "person_id", "性别", "出生年份", "观察起点", "观察终点",
        "sample_weight", "follow_start", "follow_end", "duration_years",
        "entry_age", "entry_age_left", "entry_age_mid", "entry_age_range",
        "first_claim_date", "post_sequelae_death_date", EVENT_DATE_COL,
        SEQUELAE_DATE_COL, "sequelae_assessment_date", "has_first_claim", "source_sheet",
        "raw_records_before_filter", "records_without_sequelae_date",
        "records_with_sequelae_outside_window_or_invalid",
    ]
    return data[base_cols].copy().reset_index(drop=True)


def _duration_index_from_elapsed(elapsed_years: float, max_duration_state: int) -> int:
    # elapsed in [0,1) -> 1; [1,2) -> 2; ...; [9, inf) -> 10 when max_duration_state=10
    idx = int(np.floor(max(elapsed_years, 0.0))) + 1
    return min(idx, int(max_duration_state))


def split_one_person(
    row: pd.Series,
    min_age: int = 0,
    max_age: int = 85,
    max_duration_state: int = 10,
    include_10_plus: bool = True,
    min_event_exposure_days: float = 0.5,
) -> List[dict]:
    """
    将一个后遗症患者切成“后遗症后年度片段”。

    为了避免样本量变得过大，这里按后遗症后第几年切割；当前年龄用该年度片段
    中点时的年龄归入单岁 age_range。这样仍然同时考虑：性别、当前年龄、已处后遗症时间。
    """
    person_id = row["person_id"]
    sex = row["性别"]
    birth = pd.Timestamp(row["出生年份"])
    seq_date = pd.Timestamp(row["sequelae_assessment_date"])
    follow_end = pd.Timestamp(row["follow_end"])
    weight = float(row["sample_weight"])
    event_date = row["first_claim_date"]
    event_observed = int(row["has_first_claim"]) == 1 and pd.notna(event_date)
    if event_observed:
        event_date = pd.Timestamp(event_date)

    if pd.isna(birth) or pd.isna(seq_date) or pd.isna(follow_end) or follow_end < seq_date:
        return []

    terminal_end = follow_end
    if not include_10_plus:
        terminal_end = min(terminal_end, _add_years(seq_date, max_duration_state))

    rows: List[dict] = []

    # 死亡恰好发生在后遗症鉴定日时，补极小暴露。
    if terminal_end <= seq_date:
        if event_observed and event_date == seq_date:
            right = seq_date + pd.Timedelta(days=min_event_exposure_days)
            mid = seq_date + (right - seq_date) / 2
            aleft = int(np.floor((mid - birth).days / 365.25))
            if min_age <= aleft <= max_age:
                exposure = min_event_exposure_days / 365.25
                rows.append({
                    "person_id": person_id, "性别": sex,
                    "entry_age": row["entry_age"], "entry_age_left": int(row["entry_age_left"]),
                    "entry_age_mid": float(row["entry_age_mid"]), "entry_age_range": row["entry_age_range"],
                    "age_range": age_band_label(aleft), "age_left": aleft, "age_right": aleft + 1, "age_mid": aleft + 0.5,
                    "duration_year": "1", "duration_index": 1,
                    "duration_start": 0.0, "duration_end": exposure, "duration_mid": 0.5,
                    "interval_start": seq_date, "interval_end": right, "exposure": exposure,
                    "sample_weight": weight, "claim_count": 1, "y": 1,
                })
        return rows

    # 每个后遗症年度一个片段；10+ 之后仍逐年切，duration_year 统一记为 10+。
    k = 0
    left = seq_date
    max_loop = 200  # 安全阈值，实际数据不会接近。
    while left < terminal_end and k < max_loop:
        right = min(_add_years(seq_date, k + 1), terminal_end)
        if right <= left:
            break

        d_idx = min(k + 1, int(max_duration_state))
        d_lab = duration_label(d_idx, max_duration_state=max_duration_state)
        dur_start = (left - seq_date).days / 365.25
        dur_end = (right - seq_date).days / 365.25
        mid = left + (right - left) / 2
        age_value = (mid - birth).days / 365.25
        age_left = int(np.floor(age_value))

        if min_age <= age_left <= max_age:
            claim = int(event_observed and left <= event_date <= right)
            exposure = (right - left).days / 365.25
            if exposure > 0:
                rows.append({
                    "person_id": person_id,
                    "性别": sex,
                    "entry_age": row["entry_age"],
                    "entry_age_left": int(row["entry_age_left"]),
                    "entry_age_mid": float(row["entry_age_mid"]),
                    "entry_age_range": row["entry_age_range"],
                    "age_range": age_band_label(age_left),
                    "age_left": age_left,
                    "age_right": age_left + 1,
                    "age_mid": age_left + 0.5,
                    "duration_year": d_lab,
                    "duration_index": d_idx,
                    "duration_start": dur_start,
                    "duration_end": dur_end,
                    "duration_mid": min(d_idx - 0.5, max_duration_state - 0.5),
                    "interval_start": left,
                    "interval_end": right,
                    "exposure": exposure,
                    "sample_weight": weight,
                    "claim_count": claim,
                    "y": claim,
                })

        if right >= terminal_end:
            break
        left = right
        k += 1

    if event_observed and rows:
        event_hits = [i for i, r in enumerate(rows) if r["claim_count"] == 1]
        if len(event_hits) > 1:
            for i in event_hits[:-1]:
                rows[i]["claim_count"] = 0
                rows[i]["y"] = 0

    event_in_kept_window = int(any(r["claim_count"] == 1 for r in rows))
    for r in rows:
        r["has_first_claim_person"] = event_in_kept_window
        r["weighted_exposure"] = r["exposure"] * r["sample_weight"]
        r["weighted_claim_count"] = r["claim_count"] * r["sample_weight"]
        r["policy_count"] = r["sample_weight"]
        r["log_exposure"] = np.log(max(r["exposure"], 1e-12))
        r["first_claim_date"] = event_date if event_in_kept_window else pd.NaT
        r["post_sequelae_death_date"] = event_date if event_in_kept_window else pd.NaT
        r[EVENT_DATE_COL] = row.get(EVENT_DATE_COL, pd.NaT)
        r[SEQUELAE_DATE_COL] = row.get(SEQUELAE_DATE_COL, pd.NaT)
        r["sequelae_assessment_date"] = row.get("sequelae_assessment_date", pd.NaT)
        r["source_sheet"] = row.get("source_sheet", SHEET_NAME_DEFAULT)
    return rows

def make_person_period(
    base: pd.DataFrame,
    min_age: int = 0,
    max_age: int = 85,
    max_duration_state: int = 10,
    include_10_plus: bool = True,
    include_detail: bool = False,
) -> pd.DataFrame:
    """
    向量化构造 person-period 数据。

    每个人从后遗症鉴定日期开始按“后遗症后年度”切割：
    [0,1), [1,2), ..., [8,9), [9,10), [10,11), ...。
    其中 duration_year 标签为 1,...,9,10+；第 10 年及之后都归入 10+ 状态。
    当前年龄按片段中点年龄归入单岁 age_range。
    """
    base = base.reset_index(drop=True).copy()
    if base.empty:
        raise ValueError("后遗症基础样本为空。")

    duration = pd.to_numeric(base["duration_years"], errors="coerce").fillna(0.0).clip(lower=0.0)
    counts = np.ceil(duration.to_numpy(dtype=float)).astype(np.int64)
    # 死亡在后遗症鉴定当天时，duration=0，也保留一个极小暴露片段。
    counts = np.maximum(counts, 1)
    if not include_10_plus:
        counts = np.minimum(counts, int(max_duration_state))

    total = int(counts.sum())
    if total == 0:
        raise ValueError("切分后的 person-period 数据为空。")

    base_idx = np.repeat(np.arange(len(base)), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    k = np.arange(total, dtype=np.int64) - starts  # 0 表示后遗症后第 1 年

    seq = pd.to_datetime(base["sequelae_assessment_date"], errors="coerce")
    follow_end = pd.to_datetime(base["follow_end"], errors="coerce")
    birth = pd.to_datetime(base["出生年份"], errors="coerce")

    left = _make_shifted_dates(seq.iloc[base_idx].reset_index(drop=True), k)
    annual_right = _make_shifted_dates(seq.iloc[base_idx].reset_index(drop=True), k + 1)
    follow_arr = follow_end.to_numpy(dtype="datetime64[ns]")[base_idx]
    right = np.minimum(annual_right, follow_arr)

    # duration=0 的事件补 0.5 天暴露。
    zero_or_negative = right <= left
    if zero_or_negative.any():
        right[zero_or_negative] = left[zero_or_negative] + np.timedelta64(12, "h")

    exposure = (right - left) / np.timedelta64(1, "D") / 365.25
    keep = exposure > 0
    base_idx = base_idx[keep]
    k = k[keep]
    left = left[keep]
    right = right[keep]
    exposure = exposure[keep]

    # 当前年龄：用片段中点来归入单岁年龄。
    birth_arr = birth.to_numpy(dtype="datetime64[ns]")[base_idx]
    mid = left + (right - left) / 2
    age_left = np.floor((mid - birth_arr) / np.timedelta64(1, "D") / 365.25).astype(np.int64)
    keep_age = (age_left >= int(min_age)) & (age_left <= int(max_age))
    base_idx = base_idx[keep_age]
    k = k[keep_age]
    left = left[keep_age]
    right = right[keep_age]
    exposure = exposure[keep_age]
    age_left = age_left[keep_age]

    if len(base_idx) == 0:
        raise ValueError("按年龄范围过滤后 person-period 数据为空。")

    d_idx = np.minimum(k + 1, int(max_duration_state)).astype(np.int64)
    d_lab = np.array([duration_label(x, max_duration_state=max_duration_state) for x in d_idx], dtype=object)

    seq_arr = seq.to_numpy(dtype="datetime64[ns]")[base_idx]
    duration_start = (left - seq_arr) / np.timedelta64(1, "D") / 365.25
    duration_end = (right - seq_arr) / np.timedelta64(1, "D") / 365.25

    event_date_all = pd.to_datetime(base["first_claim_date"], errors="coerce").to_numpy(dtype="datetime64[ns]")
    has_event_all = base["has_first_claim"].astype(int).to_numpy()
    event_date = event_date_all[base_idx]
    has_event = has_event_all[base_idx] == 1
    claim_count = (has_event & (event_date >= left) & (event_date <= right)).astype(np.int8)

    # 同一人最多只能有一个死亡事件；如果边界重合导致重复，保留最后一个。
    if claim_count.sum() > 0:
        tmp = pd.DataFrame({"person_id": base["person_id"].astype(str).to_numpy()[base_idx], "claim": claim_count, "pos": np.arange(len(claim_count))})
        hit = tmp[tmp["claim"] == 1]
        if not hit.empty:
            keep_hit_pos = hit.groupby("person_id")["pos"].max().to_numpy()
            new_claim = np.zeros_like(claim_count)
            new_claim[keep_hit_pos] = 1
            claim_count = new_claim

    event_by_person = pd.DataFrame({
        "person_id": base["person_id"].astype(str).to_numpy()[base_idx],
        "claim_count": claim_count,
    }).groupby("person_id")["claim_count"].transform("max").to_numpy(dtype=np.int8)

    weight = base["sample_weight"].astype(float).to_numpy()[base_idx]
    data_dict = {
        "person_id": base["person_id"].astype(str).to_numpy()[base_idx],
        "性别": base["性别"].astype(str).to_numpy()[base_idx],
        "entry_age": base["entry_age"].astype(float).to_numpy()[base_idx],
        "entry_age_left": base["entry_age_left"].astype(int).to_numpy()[base_idx],
        "entry_age_mid": base["entry_age_mid"].astype(float).to_numpy()[base_idx],
        "entry_age_range": base["entry_age_range"].astype(str).to_numpy()[base_idx],
        "age_range": age_left.astype(str),
        "age_left": age_left.astype(np.int16),
        "age_right": (age_left + 1).astype(np.int16),
        "age_mid": age_left.astype(float) + 0.5,
        "duration_year": d_lab,
        "duration_index": d_idx.astype(np.int16),
        "duration_start": duration_start.astype(float),
        "duration_end": duration_end.astype(float),
        "duration_mid": np.minimum(d_idx.astype(float) - 0.5, max_duration_state - 0.5),
        "exposure": exposure.astype(float),
        "sample_weight": weight,
        "has_first_claim_person": event_by_person,
        "claim_count": claim_count.astype(np.int8),
        "y": claim_count.astype(np.int8),
    }
    if include_detail:
        data_dict.update({
            "interval_start": left,
            "interval_end": right,
            "first_claim_date": np.where(event_by_person == 1, event_date, np.datetime64("NaT", "ns")),
            "post_sequelae_death_date": np.where(event_by_person == 1, event_date, np.datetime64("NaT", "ns")),
            EVENT_DATE_COL: pd.to_datetime(base[EVENT_DATE_COL], errors="coerce").to_numpy(dtype="datetime64[ns]")[base_idx],
            SEQUELAE_DATE_COL: pd.to_datetime(base[SEQUELAE_DATE_COL], errors="coerce").to_numpy(dtype="datetime64[ns]")[base_idx],
            "sequelae_assessment_date": pd.to_datetime(base["sequelae_assessment_date"], errors="coerce").to_numpy(dtype="datetime64[ns]")[base_idx],
            "source_sheet": base["source_sheet"].astype(str).to_numpy()[base_idx],
        })

    data = pd.DataFrame(data_dict)
    data["duration_year"] = pd.Categorical(
        data["duration_year"].astype(str),
        categories=duration_order(max_duration_state),
        ordered=True,
    )
    data["weighted_exposure"] = data["exposure"] * data["sample_weight"]
    data["weighted_claim_count"] = data["claim_count"] * data["sample_weight"]
    data["policy_count"] = data["sample_weight"]
    data["log_exposure"] = np.log(data["exposure"].astype(float).clip(lower=1e-12))
    data["segment_id"] = np.arange(len(data))

    if not include_detail:
        keep_cols = [
            "person_id", "性别",
            "entry_age", "entry_age_left", "entry_age_mid", "entry_age_range",
            "age_range", "age_left", "age_right", "age_mid",
            "duration_year", "duration_index", "duration_start", "duration_end", "duration_mid",
            "exposure", "sample_weight", "has_first_claim_person",
            "claim_count", "y", "weighted_exposure", "weighted_claim_count",
            "policy_count", "log_exposure", "segment_id",
        ]
        data = data[keep_cols].copy()
    return data.reset_index(drop=True)

def make_survival_data(base: pd.DataFrame) -> pd.DataFrame:
    surv = base.copy()
    surv["event"] = surv["has_first_claim"].astype(int)
    surv["duration_years"] = pd.to_numeric(surv["duration_years"], errors="coerce")
    surv = surv[(surv["duration_years"].notna()) & (surv["duration_years"] >= 0)].copy()
    # Cox 不能处理严格 0 时长，死亡在起点当天时补极小时间。
    surv.loc[surv["duration_years"] <= 0, "duration_years"] = 0.5 / 365.25
    keep_cols = [
        "person_id", "性别", "entry_age", "entry_age_left", "entry_age_mid", "entry_age_range",
        "duration_years", "event", "sample_weight",
        "follow_start", "follow_end", "sequelae_assessment_date", "post_sequelae_death_date",
    ]
    return surv[keep_cols].copy().reset_index(drop=True)


def stratified_person_split(person_table: pd.DataFrame, train_size: float, val_size: float, seed: int) -> pd.DataFrame:
    if train_size <= 0 or val_size < 0 or train_size + val_size >= 1:
        raise ValueError("需要满足 train_size > 0, val_size >= 0, train_size + val_size < 1。")
    rng = np.random.default_rng(seed)
    records = []
    for event_value, group in person_table.groupby("has_first_claim_person"):
        ids = group["person_id"].astype(str).to_numpy()
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(round(n * train_size))
        n_val = int(round(n * val_size))
        n_train = min(max(n_train, 1 if n > 0 else 0), n)
        n_val = min(max(n_val, 0), max(n - n_train, 0))
        train_ids = ids[:n_train]
        val_ids = ids[n_train:n_train + n_val]
        test_ids = ids[n_train + n_val:]
        records.extend({"person_id": pid, "split": "train"} for pid in train_ids)
        records.extend({"person_id": pid, "split": "val"} for pid in val_ids)
        records.extend({"person_id": pid, "split": "test"} for pid in test_ids)
    return pd.DataFrame(records)


def write_csv_fast(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    print("当前工作目录：", Path.cwd())
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel_path", type=str, default="../某重疾险数据.xlsx")
    parser.add_argument("--sheet_name", type=str, default=SHEET_NAME_DEFAULT)
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=12322333)
    parser.add_argument("--train_size", type=float, default=0.80)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=89)
    parser.add_argument("--max_duration_state", type=int, default=10, help="默认 10 表示 duration_year 为 1,...,9,10+。")
    parser.add_argument("--no_10_plus", action="store_true", help="开启后只保留前 max_duration_state 年，不估计 10+ 状态。")
    parser.add_argument("--save_detail_columns", action="store_true")
    parser.add_argument("--skip_all_file", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = Path(args.excel_path)
    print(f"读取 Excel：{excel_path}")
    df_data = read_raw_data(excel_path, sheet_name=args.sheet_name)
    print("字段：", list(df_data.columns))

    base = build_base_population(df_data)
    write_csv_fast(base, output_dir / "base_population_post_sequelae_death.csv")

    data = make_person_period(
        base,
        min_age=args.min_age,
        max_age=args.max_age,
        max_duration_state=args.max_duration_state,
        include_10_plus=not args.no_10_plus,
        include_detail=args.save_detail_columns,
    )
    survival = make_survival_data(base)

    person_table = data.groupby("person_id", as_index=False).agg(has_first_claim_person=("has_first_claim_person", "max"))
    split = stratified_person_split(person_table, train_size=args.train_size, val_size=args.val_size, seed=args.seed)

    data = data.merge(split, on="person_id", how="left")
    survival = survival.merge(split, on="person_id", how="inner")
    if data["split"].isna().any():
        raise RuntimeError("存在未被划分到 train/val/test 的 person_id。")

    print(f"person-period 切分完成：{len(data):,} 行。")
    if args.skip_all_file:
        print("已按 --skip_all_file 跳过 person_period_all.csv。")
    else:
        write_csv_fast(data, output_dir / "person_period_all.csv")
    write_csv_fast(survival, output_dir / "survival_all.csv")

    for sp in ["train", "val", "test"]:
        write_csv_fast(data.loc[data["split"] == sp].copy(), output_dir / f"person_period_{sp}.csv")
        write_csv_fast(survival.loc[survival["split"] == sp].copy(), output_dir / f"survival_{sp}.csv")
        print(f"已写出 {sp}: person-period={int((data['split']==sp).sum()):,}, survival={int((survival['split']==sp).sum()):,}")

    summary = data.groupby("split", observed=False).agg(
        n_segments=("segment_id", "count"),
        n_persons=("person_id", "nunique"),
        policy_count=("policy_count", "sum"),
        weighted_exposure=("weighted_exposure", "sum"),
        weighted_claim_count=("weighted_claim_count", "sum"),
    ).reset_index()
    summary["raw_rate_per_year"] = summary["weighted_claim_count"] / summary["weighted_exposure"]
    summary["rate_per_10000"] = summary["raw_rate_per_year"] * 10000
    write_csv_fast(summary, output_dir / "data_processing_summary.csv")

    n_raw = len(df_data)
    n_with_seq = int(df_data[SEQUELAE_DATE_COL].notna().sum())
    extra = pd.DataFrame({
        "item": [
            "raw_records",
            "records_with_sequelae_date",
            "valid_post_sequelae_records",
            "post_sequelae_death_records_in_observation_window",
            "weighted_valid_post_sequelae_records",
            "weighted_post_sequelae_deaths",
        ],
        "value": [
            n_raw,
            n_with_seq,
            len(base),
            int(base["has_first_claim"].sum()),
            float(base["sample_weight"].sum()),
            float((base["has_first_claim"] * base["sample_weight"]).sum()),
        ],
    })
    write_csv_fast(extra, output_dir / "data_processing_filter_summary.csv")

    print("数据处理完成。")
    print(summary)
    print(extra)


if __name__ == "__main__":
    main()
