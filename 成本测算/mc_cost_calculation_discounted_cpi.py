# -*- coding: utf-8 -*-
"""
mc_cost_calculation_discounted_cpi.py

功能：
1. 读取 率.xlsx 中的三类责任触发概率：
   - 发生率：脑中风治疗责任触发概率；
   - 急性死亡率：脑中风身故责任触发概率；
   - 后遗症率：脑中风康复责任进入严重后遗症状态的概率；
   - 后遗症后生存概率：进入严重后遗症后第 1--10 年累计生存概率。
2. 读取 发病时的赔付参数.csv，用分段混合模型模拟治疗责任赔款金额，并做 10 万封顶。
3. 对每个性别、每个 5 岁年龄段，模拟 N_LIVES 个被保险人，分别计算三类责任的贴现后净成本。
4. 输出：
   - mc_cost_result_discounted_cpi.xlsx
   - mc_cost_summary_discounted_cpi.csv

本版口径：
- 不再做 +1 岁或 shift1 敏感性；先把每个性别--年龄段的成本算好。
- 实际定价时，可按“投保年龄 + 1”去匹配费率表；该动作不在本成本脚本中处理。
- 所有赔付均假设年末给付。
- 治疗责任和急性身故责任贴现 1 年。
- 康复责任每年给付 5 万，最多 10 年；第 k 年给付贴现 k 年。
- 年贴现率采用中国近 10 个完整年度 CPI 通货膨胀率的算术平均：
  2016--2024 年使用 World Bank/FRED 年度 CPI inflation，2025 年使用国家统计局公布的全年 CPI 0.0%。
  当前脚本默认 ANNUAL_DISCOUNT_RATE = 0.014394140740717227，即约 1.4394%。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


# =========================
# 可修改参数
# =========================
BASE_DIR = Path(__file__).resolve().parent
RATE_FILE = BASE_DIR / "率.xlsx"
CLAIM_PARAM_FILE = BASE_DIR / "发病时的赔付参数.csv"
OUTPUT_FILE = BASE_DIR / "mc_cost_result_discounted_cpi.xlsx"
OUTPUT_CSV = BASE_DIR / "mc_cost_summary_discounted_cpi.csv"

N_LIVES = 10_000_0000
RANDOM_SEED = 20260605

TREATMENT_CAP = 100_000.0        # 脑中风治疗责任最高赔付 10 万
ACUTE_DEATH_BENEFIT = 100_000.0  # 脑中风身故责任赔付 10 万
REHAB_ANNUAL_BENEFIT = 50_000.0  # 脑中风康复责任每年赔付 5 万
MAX_REHAB_YEARS = 10

# 近 10 年中国 CPI 通货膨胀率平均，2016--2025。
# CPI_INFLATION_RATES = {
#     2016: 0.02000001821919430,
#     2017: 0.01593136000714350,
#     2018: 0.02074790399655760,
#     2019: 0.02899234163582260,
#     2020: 0.02419421894577820,
#     2021: 0.00981015135544881,
#     2022: 0.01973575557390500,
#     2023: 0.00234836828893050,
#     2024: 0.00218128938439177,
#     2025: 0.00000000000000000,
# }
CPI_INFLATION_RATES = {
    2021: 0.00981015135544881,
    2022: 0.01973575557390500,
    2023: 0.00234836828893050,
    2024: 0.00218128938439177,
    2025: 0.00000000000000000,
}
ANNUAL_DISCOUNT_RATE = float(np.mean(list(CPI_INFLATION_RATES.values())))
DISCOUNT_FACTOR = 1.0 / (1.0 + ANNUAL_DISCOUNT_RATE)


# =========================
# 工具函数
# =========================
def normalize_age_group(x: object) -> str:
    """统一年龄段写法，例如 '30-34岁' -> '30-34'。"""
    return str(x).strip().replace("岁", "")


def age_left(age_group: str) -> int:
    s = normalize_age_group(age_group)
    if "+" in s:
        return int(s.replace("+", ""))
    return int(s.split("-")[0])


def map_claim_param_age_group(age_group: str) -> str:
    """将 5 岁年龄段映射到赔款分布参数中的年龄段。"""
    left = age_left(age_group)
    if left < 45:
        return "30-45"
    if left < 60:
        return "45-60"
    return "60+"


def gpd_inverse_cdf(rng: np.random.Generator, xi: float, scale: float, size: int) -> np.ndarray:
    """生成 loc=0 的 GPD excess。"""
    if size <= 0:
        return np.empty(0)
    u = rng.random(size)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    if abs(xi) < 1e-10:
        return -scale * np.log1p(-u)
    return scale / xi * ((1.0 - u) ** (-xi) - 1.0)


def sample_treatment_payment(
    rng: np.random.Generator,
    param_row: pd.Series,
    size: int,
    cap: float = TREATMENT_CAP,
) -> np.ndarray:
    """
    按分段混合模型模拟治疗责任赔款金额。

    small part: X <= d, X = d * Beta(alpha, beta)
    tail part:
      - raw_x_minus_d: X = d + GPD_excess
      - loglog_x_minus_loglog_d: log(log X) = log(log d) + GPD_excess
    最后统一进行 cap 封顶。
    """
    if size <= 0:
        return np.empty(0)

    d = float(param_row["deductible_d"])
    p_small = float(param_row["p_small"])
    alpha = float(param_row["beta_alpha"])
    beta = float(param_row["beta_beta"])
    xi = float(param_row["gpd_shape_xi"])
    scale = float(param_row["gpd_scale"])
    transform = str(param_row["gpd_transform"])
    threshold = float(param_row["gpd_threshold"])
    lower = float(param_row.get("gpd_lower", np.log(np.log(max(threshold, np.e)))))

    is_small = rng.random(size) < p_small
    x = np.empty(size, dtype=float)

    n_small = int(is_small.sum())
    if n_small > 0:
        x[is_small] = d * rng.beta(alpha, beta, size=n_small)

    n_tail = size - n_small
    if n_tail > 0:
        excess = gpd_inverse_cdf(rng, xi=xi, scale=scale, size=n_tail)
        if transform == "raw_x_minus_d":
            x[~is_small] = threshold + excess
        elif transform == "loglog_x_minus_loglog_d":
            t = lower + excess
            # 防止极端数值上溢；之后仍会做 10 万封顶。
            t = np.minimum(t, np.log(np.log(cap)) + 5.0)
            x[~is_small] = np.exp(np.exp(t))
        else:
            raise ValueError(f"未知 gpd_transform: {transform}")

    return np.clip(x, 0.0, cap)


# =========================
# 数据读取
# =========================
def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    incidence = pd.read_excel(RATE_FILE, sheet_name="发生率")
    sequela = pd.read_excel(RATE_FILE, sheet_name="后遗症率")
    acute_death = pd.read_excel(RATE_FILE, sheet_name="急性死亡率")
    survival = pd.read_excel(RATE_FILE, sheet_name="后遗症后生存概率")
    claim_params = pd.read_csv(CLAIM_PARAM_FILE, encoding="utf-8-sig")

    incidence = incidence.dropna(subset=["性别", "age_group"]).copy()
    sequela = sequela.dropna(subset=["性别", "年龄段"]).copy()
    acute_death = acute_death.dropna(subset=["性别", "年龄段"]).copy()
    survival = survival.dropna(subset=["性别", "年龄段"]).copy()

    incidence["年龄段"] = incidence["age_group"].map(normalize_age_group)
    sequela["年龄段"] = sequela["年龄段"].map(normalize_age_group)
    acute_death["年龄段"] = acute_death["年龄段"].map(normalize_age_group)
    survival["年龄段"] = survival["年龄段"].map(normalize_age_group)

    return incidence, sequela, acute_death, survival, claim_params


# =========================
# 三类责任模拟
# =========================
def simulate_treatment(
    rng: np.random.Generator,
    incidence: pd.DataFrame,
    claim_params: pd.DataFrame,
) -> pd.DataFrame:
    param_lookup = {
        (str(row["gender"]), str(row["age_group"])): row
        for _, row in claim_params.iterrows()
    }

    rows = []
    for _, r in incidence.iterrows():
        gender = str(r["性别"])
        ag = normalize_age_group(r["年龄段"])
        p = float(r["one_year_prob"])
        param_ag = map_claim_param_age_group(ag)
        param_key = (gender, param_ag)
        if param_key not in param_lookup:
            raise KeyError(f"赔款参数中缺少: {param_key}")

        n_claims = int(rng.binomial(N_LIVES, p))
        payments = sample_treatment_payment(rng, param_lookup[param_key], n_claims)
        total_undiscounted = float(payments.sum())
        total_pv = total_undiscounted * DISCOUNT_FACTOR

        avg_payment_if_claim = float(payments.mean()) if n_claims > 0 else 0.0
        rows.append({
            "性别": gender,
            "年龄段": ag,
            "治疗责任_发生概率": p,
            "治疗责任_模拟发病人数": n_claims,
            "治疗责任_赔款参数年龄段": param_ag,
            "治疗责任_平均发病赔款_未贴现": avg_payment_if_claim,
            "治疗责任_MC净成本_未贴现": total_undiscounted / N_LIVES,
            "治疗责任_MC净成本": total_pv / N_LIVES,
            "治疗责任_理论近似净成本": p * avg_payment_if_claim * DISCOUNT_FACTOR,
        })
    return pd.DataFrame(rows)


def simulate_acute_death(rng: np.random.Generator, acute_death: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in acute_death.iterrows():
        gender = str(r["性别"])
        ag = normalize_age_group(r["年龄段"])
        p = float(r["p"])
        n_dead = int(rng.binomial(N_LIVES, p))
        undiscounted = n_dead * ACUTE_DEATH_BENEFIT / N_LIVES
        pv = undiscounted * DISCOUNT_FACTOR
        rows.append({
            "性别": gender,
            "年龄段": ag,
            "身故责任_发生概率": p,
            "身故责任_模拟身故人数": n_dead,
            "身故责任_MC净成本_未贴现": undiscounted,
            "身故责任_MC净成本": pv,
            "身故责任_理论净成本": p * ACUTE_DEATH_BENEFIT * DISCOUNT_FACTOR,
        })
    return pd.DataFrame(rows)


def simulate_rehab(
    rng: np.random.Generator,
    sequela: pd.DataFrame,
    survival: pd.DataFrame,
) -> pd.DataFrame:
    surv_cols = [f"累计{k}年" for k in range(1, MAX_REHAB_YEARS + 1)]
    surv_lookup: Dict[Tuple[str, str], np.ndarray] = {
        (str(row["性别"]), normalize_age_group(row["年龄段"])): row[surv_cols].astype(float).to_numpy()
        for _, row in survival.iterrows()
    }
    discount_by_year = DISCOUNT_FACTOR ** np.arange(1, MAX_REHAB_YEARS + 1)

    rows = []
    for _, r in sequela.iterrows():
        gender = str(r["性别"])
        ag = normalize_age_group(r["年龄段"])
        p = float(r["p"])
        key = (gender, ag)
        if key not in surv_lookup:
            raise KeyError(f"后遗症后生存概率表中缺少: {key}")
        surv = surv_lookup[key]

        n_seq = int(rng.binomial(N_LIVES, p))
        if n_seq > 0:
            # 用同一个 U 与递减累计生存概率比较，保证同一样本的生存状态按年份单调。
            u = rng.random(n_seq)
            alive = u[:, None] < surv[None, :]
            pay_years = alive.sum(axis=1)
            pv_if_seq = alive @ (REHAB_ANNUAL_BENEFIT * discount_by_year)
            total_pv = float(pv_if_seq.sum())
            total_undiscounted = float(pay_years.sum() * REHAB_ANNUAL_BENEFIT)
            avg_pay_years_if_seq = float(pay_years.mean())
            avg_pv_if_seq = float(pv_if_seq.mean())
        else:
            total_pv = 0.0
            total_undiscounted = 0.0
            avg_pay_years_if_seq = 0.0
            avg_pv_if_seq = 0.0

        expected_pay_years_if_seq = float(surv.sum())
        expected_pv_if_seq = float(np.sum(surv * REHAB_ANNUAL_BENEFIT * discount_by_year))
        rows.append({
            "性别": gender,
            "年龄段": ag,
            "康复责任_后遗症发生概率": p,
            "康复责任_模拟后遗症人数": n_seq,
            "康复责任_进入后平均赔付年数_MC": avg_pay_years_if_seq,
            "康复责任_进入后平均赔付年数_理论": expected_pay_years_if_seq,
            "康复责任_进入后平均赔付现值_MC": avg_pv_if_seq,
            "康复责任_进入后平均赔付现值_理论": expected_pv_if_seq,
            "康复责任_MC净成本_未贴现": total_undiscounted / N_LIVES,
            "康复责任_MC净成本": total_pv / N_LIVES,
            "康复责任_理论净成本": p * expected_pv_if_seq,
        })
    return pd.DataFrame(rows)


# =========================
# 输出格式辅助
# =========================
def write_outputs(
    result: pd.DataFrame,
    summary_cols: list[str],
    treatment_df: pd.DataFrame,
    death_df: pd.DataFrame,
    rehab_df: pd.DataFrame,
    claim_params: pd.DataFrame,
) -> None:
    result[summary_cols].to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    inflation_df = pd.DataFrame({
        "年份": list(CPI_INFLATION_RATES.keys()),
        "CPI通胀率": list(CPI_INFLATION_RATES.values()),
    })
    inflation_df["CPI通胀率_%"] = inflation_df["CPI通胀率"] * 100
    meta_df = pd.DataFrame({
        "项目": [
            "模拟样本量",
            "年贴现率",
            "贴现因子",
            "治疗责任赔付时点",
            "身故责任赔付时点",
            "康复责任赔付时点",
            "康复责任最多赔付年数",
            "治疗责任赔付上限",
            "身故责任保额",
            "康复责任年给付额",
        ],
        "取值": [
            N_LIVES,
            ANNUAL_DISCOUNT_RATE,
            DISCOUNT_FACTOR,
            "第1年末",
            "第1年末",
            "第k年末，k=1,...,10",
            MAX_REHAB_YEARS,
            TREATMENT_CAP,
            ACUTE_DEATH_BENEFIT,
            REHAB_ANNUAL_BENEFIT,
        ],
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="xlsxwriter") as writer:
        result[summary_cols].to_excel(writer, sheet_name="cost_summary", index=False)
        result.to_excel(writer, sheet_name="cost_details", index=False)
        treatment_df.to_excel(writer, sheet_name="treatment_sim", index=False)
        death_df.to_excel(writer, sheet_name="acute_death_sim", index=False)
        rehab_df.to_excel(writer, sheet_name="rehab_sim", index=False)
        inflation_df.to_excel(writer, sheet_name="discount_rate", index=False)
        meta_df.to_excel(writer, sheet_name="metadata", index=False)
        claim_params.to_excel(writer, sheet_name="claim_params", index=False)

        # 简单美化：冻结首行、设置列宽与数字格式。
        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        money_fmt = workbook.add_format({"num_format": "0.0000"})
        pct_fmt = workbook.add_format({"num_format": "0.000000%"})
        int_fmt = workbook.add_format({"num_format": "0"})

        for sheet_name, df in {
            "cost_summary": result[summary_cols],
            "cost_details": result,
            "treatment_sim": treatment_df,
            "acute_death_sim": death_df,
            "rehab_sim": rehab_df,
            "discount_rate": inflation_df,
            "metadata": meta_df,
            "claim_params": claim_params,
        }.items():
            ws = writer.sheets[sheet_name]
            ws.freeze_panes(1, 0)
            for col_idx, col in enumerate(df.columns):
                ws.write(0, col_idx, col, header_fmt)
                width = min(max(len(str(col)) + 2, 12), 32)
                if "成本" in str(col) or "赔付" in str(col) or "保额" in str(col) or "上限" in str(col):
                    ws.set_column(col_idx, col_idx, width, money_fmt)
                elif "概率" in str(col) or "通胀率" in str(col):
                    ws.set_column(col_idx, col_idx, width, pct_fmt)
                elif "人数" in str(col) or "样本量" in str(col) or "年份" in str(col):
                    ws.set_column(col_idx, col_idx, width, int_fmt)
                else:
                    ws.set_column(col_idx, col_idx, width)


# =========================
# 主程序
# =========================
def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    incidence, sequela, acute_death, survival, claim_params = load_inputs()

    treatment_df = simulate_treatment(rng, incidence, claim_params)
    death_df = simulate_acute_death(rng, acute_death)
    rehab_df = simulate_rehab(rng, sequela, survival)

    result = treatment_df.merge(death_df, on=["性别", "年龄段"], how="outer")
    result = result.merge(rehab_df, on=["性别", "年龄段"], how="outer")

    result["总净成本_MC_未贴现"] = (
        result["治疗责任_MC净成本_未贴现"]
        + result["身故责任_MC净成本_未贴现"]
        + result["康复责任_MC净成本_未贴现"]
    )
    result["总净成本_MC"] = (
        result["治疗责任_MC净成本"]
        + result["身故责任_MC净成本"]
        + result["康复责任_MC净成本"]
    )
    result["总净成本_理论近似"] = (
        result["治疗责任_理论近似净成本"]
        + result["身故责任_理论净成本"]
        + result["康复责任_理论净成本"]
    )

    result["年龄段左端"] = result["年龄段"].map(age_left)
    result = result.sort_values(["性别", "年龄段左端"]).drop(columns=["年龄段左端"])

    summary_cols = [
        "性别", "年龄段",
        "治疗责任_MC净成本", "身故责任_MC净成本", "康复责任_MC净成本", "总净成本_MC",
        "总净成本_MC_未贴现",
        "治疗责任_理论近似净成本", "身故责任_理论净成本", "康复责任_理论净成本", "总净成本_理论近似",
    ]

    write_outputs(result, summary_cols, treatment_df, death_df, rehab_df, claim_params)

    print("Done.")
    print(f"ANNUAL_DISCOUNT_RATE = {ANNUAL_DISCOUNT_RATE:.12f} ({ANNUAL_DISCOUNT_RATE * 100:.4f}%)")
    print(f"DISCOUNT_FACTOR = {DISCOUNT_FACTOR:.12f}")
    print(f"Results saved to: {OUTPUT_FILE}")
    print(f"Summary saved to: {OUTPUT_CSV}")
    print(result[summary_cols].to_string(index=False))


if __name__ == "__main__":
    main()
