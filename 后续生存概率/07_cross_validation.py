# -*- coding: utf-8 -*-
"""
07_cross_validation.py

对后遗症状态 -> 死亡 的五类方法做 K 折交叉验证：
    1. frequency
    2. Poisson GLM
    3. Poisson NN
    4. Cox
    5. Cox-NN

划分原则：
- 外层按 person_id 做 K 折，避免同一人的不同 person-period 片段同时出现在训练集和测试集；
- outer train 内部再切 valid；
- frequency / GLM / NN / Cox / Cox-NN 使用同一份 person_period_train.csv；
- valid 只用于 NN early stopping；
- Cox 使用 survival_train.csv 拟合，但 person_id 划分与 person-period 完全一致。

输出：
    cv_metrics_by_fold.csv
    cv_metrics_summary.csv
    cv_metrics_by_fold_age30_80.csv
    cv_metrics_summary_age30_80.csv
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


MODEL_ORDER = ["frequency", "poisson_glm", "poisson_nn", "cox", "cox_nn"]

SUMMARY_NUMERIC_COLS = [
    "poisson_nll",
    "poisson_deviance",
    "group_rate_rmse_per_10000",
    "group_rate_mae_per_10000",
    "observed_claim_count",
    "pred_claim_count",
    "overall_OE_ratio",

    "brier_score_exposure",
    "binary_logloss_exposure",

    "harrell_c_index_sampled",
    "integrated_brier_score_naive",
]


def load_module_from_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def require_files(script_dir: Path):
    required = [
        "01_data_processing.py",
        "02_frequency_rate.py",
        "03_poisson_glm.py",
        "04_poisson_nn_model.py",
        "05_train_poisson_nn.py",
        "06_evaluate_models.py",
        "08_cox_model.py",
        "10_cox_nn_model.py",
        "11_train_cox_nn.py",
    ]

    missing = [name for name in required if not (script_dir / name).exists()]

    if missing:
        raise FileNotFoundError(
            "当前脚本需要和 01--11 脚本放在同一文件夹下。缺少："
            + ", ".join(missing)
        )


def read_and_build_data(
    excel_path: Path,
    min_age: int,
    max_age: int,
    max_duration_state: int,
    script_dir: Path,
    sheet_name: str,
):
    dp = load_module_from_file(
        "data_processing_for_cv",
        script_dir / "01_data_processing.py",
    )

    df_data = dp.read_raw_data(excel_path, sheet_name=sheet_name)
    base = dp.build_base_population(df_data)

    period = dp.make_person_period(
        base,
        min_age=min_age,
        max_age=max_age,
        max_duration_state=max_duration_state,
        include_10_plus=True,
        include_detail=False,
    )

    survival = dp.make_survival_data(base)

    if "split" in period.columns:
        period = period.drop(columns=["split"])

    if "split" in survival.columns:
        survival = survival.drop(columns=["split"])

    return period.reset_index(drop=True), survival.reset_index(drop=True)


def person_level_table(period: pd.DataFrame) -> pd.DataFrame:
    return period.groupby("person_id", as_index=False).agg(
        has_first_claim_person=("has_first_claim_person", "max")
    )


def stratified_kfold_person_ids(
    person_tab: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> List[np.ndarray]:
    if n_splits < 2:
        raise ValueError("n_splits 至少为 2。")

    rng = np.random.default_rng(seed)
    folds: List[List[str]] = [[] for _ in range(n_splits)]

    for _, group in person_tab.groupby("has_first_claim_person"):
        ids = group["person_id"].astype(str).to_numpy()
        rng.shuffle(ids)

        for k, arr in enumerate(np.array_split(ids, n_splits)):
            folds[k].extend(arr.tolist())

    return [np.asarray(fold, dtype=str) for fold in folds]


def stratified_train_valid_split(
    person_tab: pd.DataFrame,
    valid_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not (0 < valid_size < 1):
        raise ValueError("nn_valid_size 必须在 (0, 1) 内。")

    rng = np.random.default_rng(seed)

    train_ids = []
    valid_ids = []

    for _, group in person_tab.groupby("has_first_claim_person"):
        ids = group["person_id"].astype(str).to_numpy()
        rng.shuffle(ids)

        n = len(ids)

        if n <= 1:
            train_ids.extend(ids.tolist())
            continue

        n_valid = int(round(n * valid_size))
        n_valid = min(max(n_valid, 1), n - 1)

        valid_ids.extend(ids[:n_valid].tolist())
        train_ids.extend(ids[n_valid:].tolist())

    return np.asarray(train_ids, dtype=str), np.asarray(valid_ids, dtype=str)


def _subset_by_ids(data: pd.DataFrame, ids: Iterable[str]) -> pd.DataFrame:
    id_set = set(map(str, ids))
    return data[data["person_id"].astype(str).isin(id_set)].copy()


def write_split_files(
    period: pd.DataFrame,
    survival: pd.DataFrame,
    fold_dir: Path,
    train_ids,
    valid_ids,
    test_ids,
):
    fold_dir.mkdir(parents=True, exist_ok=True)

    for name, ids in [
        ("train", train_ids),
        ("val", valid_ids),
        ("test", test_ids),
    ]:
        _subset_by_ids(period, ids).to_csv(
            fold_dir / f"person_period_{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        _subset_by_ids(survival, ids).to_csv(
            fold_dir / f"survival_{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )


def save_fold_data_summary(
    period: pd.DataFrame,
    fold_dir: Path,
    outer_train_ids,
    nn_train_ids,
    nn_valid_ids,
    test_ids,
):
    records = []

    for split_name, ids in [
        ("outer_train", outer_train_ids),
        ("nn_train", nn_train_ids),
        ("nn_valid", nn_valid_ids),
        ("outer_test", test_ids),
    ]:
        sub = _subset_by_ids(period, ids)

        rec = {
            "split": split_name,
            "n_segments": int(len(sub)),
            "n_persons": int(sub["person_id"].nunique()),
            "policy_count": float(sub["policy_count"].sum()),
            "weighted_exposure": float(sub["weighted_exposure"].sum()),
            "weighted_claim_count": float(sub["weighted_claim_count"].sum()),
        }

        rec["rate_per_10000"] = (
            rec["weighted_claim_count"] / rec["weighted_exposure"] * 10000
            if rec["weighted_exposure"] > 0
            else np.nan
        )

        records.append(rec)

    pd.DataFrame(records).to_csv(
        fold_dir / "fold_data_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def run_command(cmd: List[str], cwd: Path):
    print("运行：", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd), text=True)

    if proc.returncode != 0:
        raise RuntimeError(f"命令运行失败：{' '.join(cmd)}")


def run_models(
    fold: int,
    fold_dir: Path,
    script_dir: Path,
    python_exe: str,
    args,
):
    run_command(
        [
            python_exe,
            str(script_dir / "02_frequency_rate.py"),
            "--output_dir",
            str(fold_dir),
            "--rate_floor",
            str(args.rate_floor),
        ],
        cwd=script_dir,
    )

    run_command(
        [
            python_exe,
            str(script_dir / "03_poisson_glm.py"),
            "--output_dir",
            str(fold_dir),
            "--formula",
            args.glm_formula,
            "--alpha",
            str(args.glm_alpha),
            "--rate_floor",
            str(args.rate_floor),
        ],
        cwd=script_dir,
    )

    run_command(
        [
            python_exe,
            str(script_dir / "05_train_poisson_nn.py"),
            "--output_dir",
            str(fold_dir),
            "--hidden_dims",
            args.nn_hidden_dims,
            "--dropout",
            str(args.nn_dropout),
            "--lr",
            str(args.nn_lr),
            "--weight_decay",
            str(args.nn_weight_decay),
            "--batch_size",
            str(args.nn_batch_size),
            "--epochs",
            str(args.nn_epochs),
            "--patience",
            str(args.nn_patience),
            "--seed",
            str(args.seed + fold),
            "--device",
            args.nn_device,
        ],
        cwd=script_dir,
    )

    run_command(
        [
            python_exe,
            str(script_dir / "08_cox_model.py"),
            "--output_dir",
            str(fold_dir),
            "--formula",
            args.cox_formula,
            "--rate_floor",
            str(args.rate_floor),
            "--max_expanded_rows",
            str(args.cox_max_expanded_rows),
        ],
        cwd=script_dir,
    )

    run_command(
        [
            python_exe,
            str(script_dir / "11_train_cox_nn.py"),
            "--output_dir",
            str(fold_dir),
            "--hidden_dims",
            args.cox_nn_hidden_dims,
            "--dropout",
            str(args.cox_nn_dropout),
            "--lr",
            str(args.cox_nn_lr),
            "--weight_decay",
            str(args.cox_nn_weight_decay),
            "--batch_size",
            str(args.cox_nn_batch_size),
            "--epochs",
            str(args.cox_nn_epochs),
            "--patience",
            str(args.cox_nn_patience),
            "--seed",
            str(args.seed + fold),
            "--device",
            args.cox_nn_device,
            "--rate_floor",
            str(args.rate_floor),
        ],
        cwd=script_dir,
    )

    run_command(
        [
            python_exe,
            str(script_dir / "06_evaluate_models.py"),
            "--output_dir",
            str(fold_dir),
        ],
        cwd=script_dir,
    )


def read_fold_metrics(
    fold_dir: Path,
    fold: int,
    suffix: str = "",
) -> pd.DataFrame:
    path = fold_dir / f"model_comparison_metrics{suffix}.csv"

    if not path.exists():
        raise FileNotFoundError(f"找不到当前折评价结果：{path}")

    df = pd.read_csv(path)
    df.insert(0, "fold", fold)

    return df


def make_cv_summary(metrics_by_fold: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    missing_cols = [
        c for c in SUMMARY_NUMERIC_COLS
        if c not in metrics_by_fold.columns
    ]

    if missing_cols:
        print("警告：以下指标列不存在，将跳过：", missing_cols)

    for model in MODEL_ORDER:
        sub = metrics_by_fold[metrics_by_fold["model"] == model].copy()

        if sub.empty:
            continue

        row: Dict[str, float] = {
            "model": model,
            "n_folds": int(sub["fold"].nunique()),
        }

        for col in SUMMARY_NUMERIC_COLS:
            if col not in sub.columns:
                continue

            values = pd.to_numeric(sub[col], errors="coerce")

            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = (
                float(values.std(ddof=1))
                if values.notna().sum() > 1
                else np.nan
            )
            row[f"{col}_min"] = float(values.min())
            row[f"{col}_max"] = float(values.max())

        rows.append(row)

    return pd.DataFrame(rows)


def maybe_clean_fold_outputs(fold_dir: Path):
    keep = {
        "fold_data_summary.csv",

        "model_comparison_metrics.csv",
        "model_comparison_metrics_age30_80.csv",

        "model_comparison_group_table.csv",
        "model_comparison_group_table_age30_80.csv",

        "model_comparison_survival_brier_by_time.csv",
        "model_comparison_survival_brier_by_time_age30_80.csv",

        "nn_training_history.csv",
        "cox_nn_training_history.csv",

        "glm_summary.txt",
        "cox_summary.txt",
        "cox_nn_summary.txt",
    }

    for path in fold_dir.iterdir():
        if path.is_file() and path.name not in keep:
            path.unlink()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--excel_path", type=str, default="../某重疾险数据.xlsx")
    parser.add_argument("--sheet_name", type=str, default="数据")
    parser.add_argument("--output_dir", type=str, default="cv_results_post_79")

    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=89)
    parser.add_argument("--max_duration_state", type=int, default=10)

    parser.add_argument("--nn_valid_size", type=float, default=0.10)

    parser.add_argument(
        "--glm_formula",
        type=str,
        default="claim_count ~ C(性别) + age_mid + C(duration_year)",
    )
    parser.add_argument("--glm_alpha", type=float, default=0.0)

    parser.add_argument(
        "--cox_formula",
        type=str,
        default="duration_years ~ C(性别) + entry_age_mid",
    )
    parser.add_argument("--cox_max_expanded_rows", type=int, default=500000)

    parser.add_argument("--rate_floor", type=float, default=1e-12)

    parser.add_argument("--nn_hidden_dims", type=str, default="32,32")
    parser.add_argument("--nn_dropout", type=float, default=0.0)
    parser.add_argument("--nn_lr", type=float, default=1e-3)
    parser.add_argument("--nn_weight_decay", type=float, default=1e-4)
    parser.add_argument("--nn_batch_size", type=int, default=512)
    parser.add_argument("--nn_epochs", type=int, default=10)
    parser.add_argument("--nn_patience", type=int, default=50)
    parser.add_argument("--nn_device", type=str, default="auto")

    parser.add_argument("--cox_nn_hidden_dims", type=str, default="32,32")
    parser.add_argument("--cox_nn_dropout", type=float, default=0.0)
    parser.add_argument("--cox_nn_lr", type=float, default=1e-3)
    parser.add_argument("--cox_nn_weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--cox_nn_batch_size",
        type=int,
        default=0,
        help="默认 0 表示 Cox-NN 使用全 batch 风险集 loss。",
    )
    parser.add_argument("--cox_nn_epochs", type=int, default=10)
    parser.add_argument("--cox_nn_patience", type=int, default=20)
    parser.add_argument("--cox_nn_device", type=str, default="auto")

    parser.add_argument("--clean_fold_outputs", action="store_true")

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    require_files(script_dir)

    excel_path = Path(args.excel_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("脚本目录：", script_dir)
    print("读取 Excel：", excel_path)
    print("输出目录：", output_dir)

    period, survival = read_and_build_data(
        excel_path=excel_path,
        min_age=args.min_age,
        max_age=args.max_age,
        max_duration_state=args.max_duration_state,
        script_dir=script_dir,
        sheet_name=args.sheet_name,
    )

    period.to_csv(
        output_dir / "person_period_for_cv.csv",
        index=False,
        encoding="utf-8-sig",
    )

    survival.to_csv(
        output_dir / "survival_for_cv.csv",
        index=False,
        encoding="utf-8-sig",
    )

    person_tab = person_level_table(period)

    person_tab.to_csv(
        output_dir / "person_table_for_cv.csv",
        index=False,
        encoding="utf-8-sig",
    )

    folds = stratified_kfold_person_ids(
        person_tab,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    all_ids = set(person_tab["person_id"].astype(str))

    metrics_all = []
    metrics_sub = []

    for fold, test_ids in enumerate(folds, start=1):
        fold_dir = output_dir / f"fold_{fold:02d}"

        if fold_dir.exists():
            shutil.rmtree(fold_dir)

        fold_dir.mkdir(parents=True, exist_ok=True)

        test_set = set(map(str, test_ids))
        outer_train_ids = np.asarray(sorted(all_ids - test_set), dtype=str)

        outer_train_tab = person_tab[
            person_tab["person_id"].astype(str).isin(outer_train_ids)
        ].copy()

        nn_train_ids, nn_valid_ids = stratified_train_valid_split(
            outer_train_tab,
            valid_size=args.nn_valid_size,
            seed=args.seed + fold,
        )

        write_split_files(
            period,
            survival,
            fold_dir,
            nn_train_ids,
            nn_valid_ids,
            test_ids,
        )

        save_fold_data_summary(
            period,
            fold_dir,
            outer_train_ids,
            nn_train_ids,
            nn_valid_ids,
            test_ids,
        )

        run_models(
            fold,
            fold_dir,
            script_dir,
            sys.executable,
            args,
        )

        metrics_all.append(read_fold_metrics(fold_dir, fold, suffix=""))
        metrics_sub.append(read_fold_metrics(fold_dir, fold, suffix="_age30_80"))

        if args.clean_fold_outputs:
            maybe_clean_fold_outputs(fold_dir)

    by_fold = pd.concat(metrics_all, ignore_index=True)

    by_fold.to_csv(
        output_dir / "cv_metrics_by_fold.csv",
        index=False,
        encoding="utf-8-sig",
    )

    make_cv_summary(by_fold).to_csv(
        output_dir / "cv_metrics_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    by_fold_sub = pd.concat(metrics_sub, ignore_index=True)

    by_fold_sub.to_csv(
        output_dir / "cv_metrics_by_fold_age30_80.csv",
        index=False,
        encoding="utf-8-sig",
    )

    make_cv_summary(by_fold_sub).to_csv(
        output_dir / "cv_metrics_summary_age30_80.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("交叉验证完成。")
    print("全集 summary：", output_dir / "cv_metrics_summary.csv")
    print("30-80 子集 summary：", output_dir / "cv_metrics_summary_age30_80.csv")


if __name__ == "__main__":
    main()