# -*- coding: utf-8 -*-
"""
13_plot_conditional_death_prob.py

作用：
    在 12_matrix.py 的输出基础上，画 Cox 后遗症状态下的条件死亡概率图。

默认读取：
    1. cox_transition_kernel_by_age_duration.csv
       用于读取 Cox 模型计算出的：
           性别 × 当前年龄 age_t × duration_year
           -> annual_death_prob

    2. predictions_cox_train.csv / predictions_cox_val.csv / predictions_cox_test.csv
       用于按同样分组计算“实际经验条件死亡概率”，并画成虚线。

输出：
    figures_conditional_death_prob/
        conditional_death_prob_性别_1_5.png
        conditional_death_prob_性别_6_10plus.png

    plot_conditional_death_prob_values.csv
        画图用的长表数据。

说明：
    横轴：当前年龄 age_t
    纵轴：未来一年条件死亡概率
    实线：Cox 模型值
    虚线：实际经验值

    对 duration_year = 1,2,...,9,10+ 分别画线。
"""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DURATION_ORDER = [str(k) for k in range(1, 10)] + ["10+"]


def normalize_duration(x):
    """
    统一 duration_year 的写法：
        1, 1.0, "1" -> "1"
        10, "10", "10+" -> "10+"
    """
    if pd.isna(x):
        return np.nan

    s = str(x).strip()
    s = s.replace("＋", "+")

    if s in ["10+", "10年以上", "10年及以上", ">=10", ">= 10"]:
        return "10+"

    try:
        v = int(float(s))
        if v >= 10:
            return "10+"
        return str(v)
    except Exception:
        return s


def duration_sort_key(d):
    d = normalize_duration(d)
    if d == "10+":
        return 10
    return int(d)


def safe_name(x):
    """
    用于文件名。
    """
    s = str(x)
    s = re.sub(r"[\\/:*?\"<>| ]+", "_", s)
    s = s.replace("+", "plus")
    return s


def find_first_col(df, candidates):
    """
    在 df 中寻找第一个存在的列名。
    """
    cols = list(df.columns)
    lower_map = {str(c).lower(): c for c in cols}

    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower_map:
            return lower_map[c.lower()]

    return None


def read_model_conditional_death(output_dir: Path) -> pd.DataFrame:
    """
    读取 12_matrix.py 输出的 Cox 条件死亡概率。

    优先读取：
        cox_transition_kernel_by_age_duration.csv

    如果没有，再读取：
        cox_rate_lattice_by_age_duration.csv
    """
    kernel_path = output_dir / "cox_transition_kernel_by_age_duration.csv"
    lattice_path = output_dir / "cox_rate_lattice_by_age_duration.csv"

    if kernel_path.exists():
        df = pd.read_csv(kernel_path)
        df.columns = [str(c).strip() for c in df.columns]

        required = ["性别", "age_t", "duration_year"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{kernel_path} 缺少必要列：{missing}")

        if "annual_death_prob" in df.columns:
            df["model_cond_death_prob"] = pd.to_numeric(
                df["annual_death_prob"], errors="coerce"
            )
        elif "lambda_hat" in df.columns:
            lam = pd.to_numeric(df["lambda_hat"], errors="coerce").clip(lower=0.0)
            df["model_cond_death_prob"] = 1.0 - np.exp(-lam)
        else:
            raise ValueError(
                f"{kernel_path} 里既没有 annual_death_prob，也没有 lambda_hat。"
            )

        out = df[["性别", "age_t", "duration_year", "model_cond_death_prob"]].copy()

    elif lattice_path.exists():
        df = pd.read_csv(lattice_path)
        df.columns = [str(c).strip() for c in df.columns]

        required = ["性别", "age_left", "duration_year"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{lattice_path} 缺少必要列：{missing}")

        if "annual_death_prob" in df.columns:
            df["model_cond_death_prob"] = pd.to_numeric(
                df["annual_death_prob"], errors="coerce"
            )
        elif "lambda_hat" in df.columns:
            lam = pd.to_numeric(df["lambda_hat"], errors="coerce").clip(lower=0.0)
            df["model_cond_death_prob"] = 1.0 - np.exp(-lam)
        else:
            raise ValueError(
                f"{lattice_path} 里既没有 annual_death_prob，也没有 lambda_hat。"
            )

        out = df[["性别", "age_left", "duration_year", "model_cond_death_prob"]].copy()
        out = out.rename(columns={"age_left": "age_t"})

    else:
        raise FileNotFoundError(
            "没有找到 cox_transition_kernel_by_age_duration.csv 或 "
            "cox_rate_lattice_by_age_duration.csv。请先运行 12_matrix.py。"
        )

    out["性别"] = out["性别"].astype(str)
    out["age_t"] = pd.to_numeric(out["age_t"], errors="coerce")
    out["duration_year"] = out["duration_year"].apply(normalize_duration)
    out["model_cond_death_prob"] = pd.to_numeric(
        out["model_cond_death_prob"], errors="coerce"
    )

    out = out.dropna(subset=["age_t", "duration_year", "model_cond_death_prob"]).copy()
    out["age_t"] = out["age_t"].astype(int)
    out["model_cond_death_prob"] = out["model_cond_death_prob"].clip(0.0, 1.0)

    return out


def read_actual_conditional_death(
    output_dir: Path,
    splits: list[str],
    observed_prob_mode: str = "rate_to_prob",
) -> pd.DataFrame | None:
    """
    从 predictions_cox_train/val/test.csv 计算实际经验条件死亡概率。

    分组：
        性别 × age_left × duration_year

    经验 rate：
        observed_rate = sum(weighted_event) / sum(weighted_exposure)

    默认转成概率：
        observed_prob = 1 - exp(-observed_rate)

    如果 observed_prob_mode = "event_over_exposure"：
        observed_prob = observed_rate

    注意：
        如果 predictions 文件中没有真实事件列，则返回 None。
    """
    dfs = []

    for split in splits:
        path = output_dir / f"predictions_cox_{split}.csv"
        if not path.exists():
            print(f"跳过：{path} 不存在")
            continue

        tmp = pd.read_csv(path)
        tmp.columns = [str(c).strip() for c in tmp.columns]
        tmp["split"] = split
        dfs.append(tmp)

    if not dfs:
        print("没有找到 predictions_cox_train/val/test.csv，无法画实际经验虚线。")
        return None

    df = pd.concat(dfs, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["性别", "age_left", "duration_year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"预测文件缺少 {missing}，无法计算实际经验虚线。")
        return None

    event_col = find_first_col(
        df,
        [
            "weighted_claim_count",
            "weighted_death_count",
            "weighted_event",
            "weighted_y",
            "claim_count",
            "death_count",
            "event_count",
            "event",
            "death_event",
            "死亡",
            "是否死亡",
            "y",
            "status",
        ],
    )

    if event_col is None:
        print(
            "没有识别到真实事件列，无法计算实际经验虚线。\n"
            "你可以检查 predictions_cox_train/val/test.csv 里是否有 "
            "weighted_claim_count、claim_count、event、death_event 等列。"
        )
        return None

    exposure_col = find_first_col(
        df,
        [
            "weighted_exposure",
            "exposure",
            "person_year",
            "person_years",
            "duration_exposure",
        ],
    )

    weight_col = find_first_col(
        df,
        [
            "sample_weight",
            "weight",
            "保单数",
        ],
    )

    df["性别"] = df["性别"].astype(str)
    df["age_t"] = pd.to_numeric(df["age_left"], errors="coerce")
    df["duration_year"] = df["duration_year"].apply(normalize_duration)

    event_raw = pd.to_numeric(df[event_col], errors="coerce").fillna(0.0)

    if str(event_col).lower().startswith("weighted_"):
        df["_weighted_event"] = event_raw
    elif weight_col is not None:
        w = pd.to_numeric(df[weight_col], errors="coerce").fillna(1.0)
        df["_weighted_event"] = event_raw * w
    else:
        df["_weighted_event"] = event_raw

    if exposure_col is not None:
        df["_denominator"] = pd.to_numeric(df[exposure_col], errors="coerce").fillna(0.0)
    elif weight_col is not None:
        df["_denominator"] = pd.to_numeric(df[weight_col], errors="coerce").fillna(1.0)
    else:
        df["_denominator"] = 1.0

    df = df.dropna(subset=["age_t", "duration_year"]).copy()
    df["age_t"] = df["age_t"].astype(int)

    tab = (
        df.groupby(["性别", "age_t", "duration_year"], observed=False)
        .agg(
            actual_event=("_weighted_event", "sum"),
            actual_exposure=("_denominator", "sum"),
            n_rows=("_weighted_event", "size"),
        )
        .reset_index()
    )

    tab["actual_rate"] = tab["actual_event"] / tab["actual_exposure"].replace(0, np.nan)
    tab["actual_rate"] = tab["actual_rate"].replace([np.inf, -np.inf], np.nan)

    if observed_prob_mode == "rate_to_prob":
        tab["actual_cond_death_prob"] = 1.0 - np.exp(
            -tab["actual_rate"].clip(lower=0.0)
        )
    elif observed_prob_mode == "event_over_exposure":
        tab["actual_cond_death_prob"] = tab["actual_rate"]
    else:
        raise ValueError(
            "observed_prob_mode 只能是 rate_to_prob 或 event_over_exposure。"
        )

    tab["actual_cond_death_prob"] = tab["actual_cond_death_prob"].clip(0.0, 1.0)

    print(f"实际经验值使用事件列：{event_col}")
    if exposure_col is not None:
        print(f"实际经验值使用分母列：{exposure_col}")
    elif weight_col is not None:
        print(f"实际经验值使用权重列作为分母：{weight_col}")
    else:
        print("实际经验值使用行数作为分母。")

    return tab


def parse_duration_groups(s: str) -> list[list[str]]:
    """
    例如：
        "1,2,3,4,5|6,7,8,9,10+"
    """
    groups = []

    for part in s.split("|"):
        durs = []
        for x in part.split(","):
            x = x.strip()
            if not x:
                continue
            durs.append(normalize_duration(x))

        durs = sorted(set(durs), key=duration_sort_key)
        if durs:
            groups.append(durs)

    return groups


def apply_chinese_font():
    """
    尽量避免中文乱码。
    """
    plt.rcParams["axes.unicode_minus"] = False

    candidates = [
        "Arial Unicode MS",
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Heiti SC",
        "PingFang SC",
    ]

    plt.rcParams["font.sans-serif"] = candidates + plt.rcParams.get(
        "font.sans-serif", []
    )


def plot_by_sex_and_duration_group(
    plot_df: pd.DataFrame,
    fig_dir: Path,
    duration_groups: list[list[str]],
    min_actual_exposure: float,
    min_age: int,
    max_age: int,
    plot_prob: str,
    dpi: int,
):
    apply_chinese_font()
    fig_dir.mkdir(parents=True, exist_ok=True)

    if plot_prob == "death":
        model_col = "model_cond_death_prob"
        actual_col = "actual_cond_death_prob"
        y_label = "未来一年条件死亡概率"
        file_prob = "death"
    elif plot_prob == "survival":
        plot_df = plot_df.copy()
        plot_df["model_cond_survival_prob"] = 1.0 - plot_df["model_cond_death_prob"]

        if "actual_cond_death_prob" in plot_df.columns:
            plot_df["actual_cond_survival_prob"] = (
                1.0 - plot_df["actual_cond_death_prob"]
            )

        model_col = "model_cond_survival_prob"
        actual_col = "actual_cond_survival_prob"
        y_label = "未来一年条件生存概率"
        file_prob = "survival"
    else:
        raise ValueError("plot_prob 只能是 death 或 survival。")

    plot_df = plot_df[
        (plot_df["age_t"] >= min_age) & (plot_df["age_t"] <= max_age)
    ].copy()

    sexes = sorted(plot_df["性别"].astype(str).dropna().unique())

    for sex in sexes:
        sub_sex = plot_df[plot_df["性别"].astype(str) == str(sex)].copy()

        for idx, durs in enumerate(duration_groups, start=1):
            fig, ax = plt.subplots(figsize=(11, 6.5))

            has_any_line = False

            for dur in durs:
                sub = sub_sex[
                    sub_sex["duration_year"].astype(str) == str(dur)
                ].copy()
                sub = sub.sort_values("age_t")

                if sub.empty:
                    continue

                line, = ax.plot(
                    sub["age_t"],
                    sub[model_col],
                    linewidth=2.0,
                    label=f"持续{dur}年：Cox",
                )
                has_any_line = True

                if actual_col in sub.columns:
                    sub_actual = sub.dropna(subset=[actual_col]).copy()

                    if "actual_exposure" in sub_actual.columns:
                        sub_actual = sub_actual[
                            sub_actual["actual_exposure"] >= min_actual_exposure
                        ].copy()

                    if not sub_actual.empty:
                        ax.plot(
                            sub_actual["age_t"],
                            sub_actual[actual_col],
                            linestyle="--",
                            marker="o",
                            markersize=3,
                            linewidth=1.6,
                            color=line.get_color(),
                            label=f"持续{dur}年：实际",
                        )

            if not has_any_line:
                plt.close(fig)
                continue

            dur_name = "_".join([safe_name(d) for d in durs])

            # 不设置标题：去掉四张图上方的 title
            ax.set_xlabel("当前年龄")
            ax.set_ylabel(y_label)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))

            ax.grid(True, alpha=0.3)
            ax.legend(ncol=2, fontsize=9)

            fig.tight_layout()

            out_path = (
                fig_dir
                / f"conditional_{file_prob}_prob_{safe_name(sex)}_{dur_name}.png"
            )
            fig.savefig(out_path, dpi=dpi)
            plt.close(fig)

            print(f"已输出：{out_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--splits", type=str, default="train,val,test")

    parser.add_argument("--min_age", type=int, default=30)
    parser.add_argument("--max_age", type=int, default=75)

    parser.add_argument(
        "--duration_groups",
        type=str,
        default="1,2,3,4,5|6,7,8,9,10+",
        help="持续年限分图，例如：'1,2,3,4,5|6,7,8,9,10+'",
    )

    parser.add_argument(
        "--observed_prob_mode",
        type=str,
        default="rate_to_prob",
        choices=["rate_to_prob", "event_over_exposure"],
        help=(
            "实际经验值的计算方式。"
            "rate_to_prob 表示先算 observed_rate，再转成 1-exp(-rate)；"
            "event_over_exposure 表示直接使用 event/exposure。"
        ),
    )

    parser.add_argument(
        "--min_actual_exposure",
        type=float,
        default=20.0,
        help="实际虚线最小暴露量门槛，低于该值的点不画，避免极端噪声。",
    )

    parser.add_argument(
        "--plot_prob",
        type=str,
        default="death",
        choices=["death", "survival"],
        help="death 画条件死亡概率；survival 画条件生存概率。",
    )

    parser.add_argument("--fig_dir", type=str, default="figures_conditional_death_prob")
    parser.add_argument("--dpi", type=int, default=300)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    fig_dir = output_dir / args.fig_dir

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    model_df = read_model_conditional_death(output_dir)

    actual_df = read_actual_conditional_death(
        output_dir=output_dir,
        splits=splits,
        observed_prob_mode=args.observed_prob_mode,
    )

    if actual_df is not None:
        plot_df = model_df.merge(
            actual_df,
            on=["性别", "age_t", "duration_year"],
            how="left",
        )
    else:
        plot_df = model_df.copy()

    plot_df["duration_year"] = plot_df["duration_year"].apply(normalize_duration)
    plot_df = plot_df[plot_df["duration_year"].isin(DURATION_ORDER)].copy()

    value_path = output_dir / "plot_conditional_death_prob_values.csv"
    plot_df.to_csv(value_path, index=False, encoding="utf-8-sig")
    print(f"已输出画图数据：{value_path}")

    duration_groups = parse_duration_groups(args.duration_groups)

    plot_by_sex_and_duration_group(
        plot_df=plot_df,
        fig_dir=fig_dir,
        duration_groups=duration_groups,
        min_actual_exposure=args.min_actual_exposure,
        min_age=args.min_age,
        max_age=args.max_age,
        plot_prob=args.plot_prob,
        dpi=args.dpi,
    )

    print("完成。")


if __name__ == "__main__":
    main()