# -*- coding: utf-8 -*-
"""
07_cross_validation.py

作用：
对生命表 / frequency、Poisson GLM、Poisson NN 做 K 折交叉验证，并只汇总最终 summary。

推荐结构：
1. 先从原始 Excel 构造完整 person-period 数据；
2. 外层按 person_id 做 K 折划分：outer train / outer test；
3. 再从 outer train 内部按 person_id 切出 train / valid；
4. 每一折中：
   - 生命表 frequency：只用 train 训练，用 outer test 测试；
   - Poisson GLM：只用 train 训练，用 outer test 测试；
   - Poisson NN：只用 train 训练，valid 仅用于 early stopping，用 outer test 测试；
5. 因此三种模型的参数估计都使用完全相同的 train，valid 文件保留但 classical 模型不会使用；
6. 每折调用原有 02/03/05/06 脚本；
7. 最终输出：
   - cv_metrics_by_fold.csv：每一折每个模型的指标；
   - cv_metrics_summary.csv：各模型各指标在 K 折上的 mean/std/min/max。

注意：
- 划分单位是 person_id，不是 person-period 行，避免同一个人的不同年龄段同时出现在训练集和测试集。
- 为了比较更公平，frequency、Poisson GLM、Poisson NN 三者使用相同的 person_period_train.csv。
- person_period_val.csv 只给 Poisson NN 做 early stopping；frequency 和 GLM 不使用验证集。

示例：
python 07_cross_validation.py --excel_path "../某医疗险数据.xlsx" --output_dir "cv_results" --n_splits 5
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


MODEL_ORDER = ["frequency", "poisson_glm", "poisson_nn"]
SUMMARY_NUMERIC_COLS = [
    "poisson_nll",
    "poisson_deviance",
    "group_rate_rmse_per_10000",
    "group_rate_mae_per_10000",
    "observed_claim_count",
    "pred_claim_count",
    "overall_OE_ratio",
    "brier_score",
    "binary_logloss",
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
    ]
    missing = [name for name in required if not (script_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "当前脚本需要和原来的 01--06 脚本放在同一文件夹下。缺少："
            + ", ".join(missing)
        )


def read_and_build_person_period(excel_path: Path, min_age: int, max_age: int, script_dir: Path) -> pd.DataFrame:
    """调用 01_data_processing.py 中已有函数，构造完整 person-period 数据，但不使用其随机 train/val/test 划分。"""
    dp = load_module_from_file("data_processing_for_cv", script_dir / "01_data_processing.py")

    xls = pd.ExcelFile(excel_path)
    if "无理赔" not in xls.sheet_names or "有理赔" not in xls.sheet_names:
        raise ValueError(f"Excel 必须包含 '无理赔' 和 '有理赔' 两个 sheet。当前 sheet={xls.sheet_names}")

    df_no_claim = pd.read_excel(excel_path, sheet_name="无理赔")
    df_claim = pd.read_excel(excel_path, sheet_name="有理赔")

    df_no_claim.columns = df_no_claim.columns.astype(str).str.strip()
    df_claim.columns = df_claim.columns.astype(str).str.strip()

    base = dp.build_base_population(df_no_claim, df_claim)
    data = dp.make_person_period(base, min_age=min_age, max_age=max_age)

    # 保证一些关键列存在且类型稳定
    if "split" in data.columns:
        data = data.drop(columns=["split"])
    data["age_range"] = data["age_range"].astype(str)
    data["log_exposure"] = np.log(data["exposure"].astype(float))
    return data.reset_index(drop=True)


def person_level_table(data: pd.DataFrame) -> pd.DataFrame:
    tab = (
        data.groupby("person_id", as_index=False)
        .agg(has_first_claim_person=("has_first_claim_person", "max"))
    )
    tab["has_first_claim_person"] = tab["has_first_claim_person"].astype(int)
    return tab


def stratified_kfold_person_ids(person_tab: pd.DataFrame, n_splits: int, seed: int) -> List[np.ndarray]:
    """按 has_first_claim_person 分层构造 person_id 的 K 折。"""
    if n_splits < 2:
        raise ValueError("n_splits 至少为 2。")

    rng = np.random.default_rng(seed)
    folds: List[List[str]] = [[] for _ in range(n_splits)]

    for event_value, group in person_tab.groupby("has_first_claim_person"):
        ids = group["person_id"].astype(str).to_numpy()
        rng.shuffle(ids)
        split_ids = np.array_split(ids, n_splits)
        for k, arr in enumerate(split_ids):
            folds[k].extend(arr.tolist())

    return [np.asarray(fold, dtype=str) for fold in folds]


def stratified_train_valid_split(
    person_tab: pd.DataFrame,
    valid_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """在 outer train 内部按 person_id 分层切出 NN train / NN valid。"""
    if not (0 < valid_size < 1):
        raise ValueError("nn_valid_size 必须在 (0, 1) 内。")

    rng = np.random.default_rng(seed)
    train_ids: List[str] = []
    valid_ids: List[str] = []

    for event_value, group in person_tab.groupby("has_first_claim_person"):
        ids = group["person_id"].astype(str).to_numpy()
        rng.shuffle(ids)

        n = len(ids)
        if n <= 1:
            # 极小分层无法再切验证集，全部放入训练集。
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


def write_split_files_for_classical_models(
    data: pd.DataFrame,
    fold_dir: Path,
    outer_train_ids: Iterable[str],
    nn_valid_ids: Iterable[str],
    test_ids: Iterable[str],
):
    """
    旧方案辅助函数：让 frequency / GLM 使用完整 outer train。
    当前公平比较版本不再调用该函数，保留仅为兼容。
    """
    fold_dir.mkdir(parents=True, exist_ok=True)
    _subset_by_ids(data, outer_train_ids).to_csv(
        fold_dir / "person_period_train.csv", index=False, encoding="utf-8-sig"
    )
    _subset_by_ids(data, nn_valid_ids).to_csv(
        fold_dir / "person_period_val.csv", index=False, encoding="utf-8-sig"
    )
    _subset_by_ids(data, test_ids).to_csv(
        fold_dir / "person_period_test.csv", index=False, encoding="utf-8-sig"
    )


def write_split_files_for_nn(
    data: pd.DataFrame,
    fold_dir: Path,
    nn_train_ids: Iterable[str],
    nn_valid_ids: Iterable[str],
    test_ids: Iterable[str],
):
    """
    写出当前折统一使用的 train / val / test 文件：
    - train：三种模型都使用的训练集；
    - val：仅 Poisson NN 用于 early stopping；
    - test：三种模型统一评价的外层测试集。
    """
    fold_dir.mkdir(parents=True, exist_ok=True)
    _subset_by_ids(data, nn_train_ids).to_csv(
        fold_dir / "person_period_train.csv", index=False, encoding="utf-8-sig"
    )
    _subset_by_ids(data, nn_valid_ids).to_csv(
        fold_dir / "person_period_val.csv", index=False, encoding="utf-8-sig"
    )
    _subset_by_ids(data, test_ids).to_csv(
        fold_dir / "person_period_test.csv", index=False, encoding="utf-8-sig"
    )


def save_fold_data_summary(
    data: pd.DataFrame,
    fold_dir: Path,
    outer_train_ids: Iterable[str],
    nn_train_ids: Iterable[str],
    nn_valid_ids: Iterable[str],
    test_ids: Iterable[str],
):
    """保存当前折划分摘要。这里把 outer_train、NN train、NN valid、outer_test 分开统计。"""
    fold_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for split_name, ids in [
        ("outer_train", outer_train_ids),
        ("nn_train", nn_train_ids),
        ("nn_valid", nn_valid_ids),
        ("outer_test", test_ids),
    ]:
        sub = _subset_by_ids(data, ids)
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
            if rec["weighted_exposure"] > 0 else np.nan
        )
        records.append(rec)
    pd.DataFrame(records).to_csv(fold_dir / "fold_data_summary.csv", index=False, encoding="utf-8-sig")


def run_classical_models(
    fold_dir: Path,
    script_dir: Path,
    python_exe: str,
    glm_formula: str,
    glm_alpha: float,
    rate_floor: float,
):
    """运行生命表/frequency 和 Poisson GLM。此时 person_period_train.csv 应为 outer train。"""
    run_command(
        [
            python_exe,
            str(script_dir / "02_frequency_rate.py"),
            "--output_dir",
            str(fold_dir),
            "--rate_floor",
            str(rate_floor),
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
            glm_formula,
            "--alpha",
            str(glm_alpha),
            "--rate_floor",
            str(rate_floor),
        ],
        cwd=script_dir,
    )


def run_nn_model(
    fold: int,
    fold_dir: Path,
    script_dir: Path,
    python_exe: str,
    nn_hidden_dims: str,
    nn_dropout: float,
    nn_lr: float,
    nn_weight_decay: float,
    nn_batch_size: int,
    nn_epochs: int,
    nn_patience: int,
    nn_device: str,
    seed: int,
):
    """运行 Poisson NN。此时 person_period_train.csv 应为 NN train。"""
    run_command(
        [
            python_exe,
            str(script_dir / "05_train_poisson_nn.py"),
            "--output_dir",
            str(fold_dir),
            "--hidden_dims",
            nn_hidden_dims,
            "--dropout",
            str(nn_dropout),
            "--lr",
            str(nn_lr),
            "--weight_decay",
            str(nn_weight_decay),
            "--batch_size",
            str(nn_batch_size),
            "--epochs",
            str(nn_epochs),
            "--patience",
            str(nn_patience),
            "--seed",
            str(seed + fold),
            "--device",
            nn_device,
        ],
        cwd=script_dir,
    )


def run_evaluation(fold_dir: Path, script_dir: Path, python_exe: str):
    run_command(
        [
            python_exe,
            str(script_dir / "06_evaluate_models.py"),
            "--output_dir",
            str(fold_dir),
        ],
        cwd=script_dir,
    )


def run_command(cmd: List[str], cwd: Path):
    print("运行：", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd), text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"命令运行失败：{' '.join(cmd)}")


def read_fold_metrics(fold_dir: Path, fold: int) -> pd.DataFrame:
    path = fold_dir / "model_comparison_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到当前折评价结果：{path}")
    df = pd.read_csv(path)
    df.insert(0, "fold", fold)
    return df


def make_cv_summary(metrics_by_fold: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for model in MODEL_ORDER:
        sub = metrics_by_fold[metrics_by_fold["model"] == model].copy()
        if sub.empty:
            continue
        row: Dict[str, float] = {"model": model, "n_folds": int(sub["fold"].nunique())}
        for col in SUMMARY_NUMERIC_COLS:
            values = pd.to_numeric(sub[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else np.nan
            row[f"{col}_min"] = float(values.min())
            row[f"{col}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def maybe_clean_fold_outputs(fold_dir: Path):
    """只保留每折 summary，删除较大的中间预测文件。"""
    keep = {
        "fold_data_summary.csv",
        "model_comparison_metrics.csv",
        "nn_training_history.csv",
        "glm_summary.txt",
    }
    for path in fold_dir.iterdir():
        if path.is_file() and path.name not in keep:
            path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--excel_path",
        type=str,
        default="/Users/yangtianfeng/Desktop/老婆保险杯/某医疗险数据.xlsx",
    )
    parser.add_argument("--output_dir", type=str, default="cv_results_3232")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2222)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=70)
    parser.add_argument("--nn_valid_size", type=float, default=0.10)

    parser.add_argument("--glm_formula", type=str, default="claim_count ~ C(性别) + C(age_mid)")
    parser.add_argument("--glm_alpha", type=float, default=0.0)
    parser.add_argument("--rate_floor", type=float, default=1e-12)

    parser.add_argument("--nn_hidden_dims", type=str, default="32,32")
    parser.add_argument("--nn_dropout", type=float, default=0)
    parser.add_argument("--nn_lr", type=float, default=1e-3)
    parser.add_argument("--nn_weight_decay", type=float, default=1e-4)
    parser.add_argument("--nn_batch_size", type=int, default=512)
    parser.add_argument("--nn_epochs", type=int, default=20)
    parser.add_argument("--nn_patience", type=int, default=50)
    parser.add_argument("--nn_device", type=str, default="auto")

    parser.add_argument(
        "--clean_fold_outputs",
        action="store_true",
        help="开启后，每折只保留必要 summary，删除预测文件等中间结果。",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    require_files(script_dir)

    excel_path = Path(args.excel_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("脚本目录：", script_dir)
    print("读取 Excel：", excel_path)
    print("输出目录：", output_dir)

    data = read_and_build_person_period(
        excel_path=excel_path,
        min_age=args.min_age,
        max_age=args.max_age,
        script_dir=script_dir,
    )
    data.to_csv(output_dir / "person_period_all_for_cv.csv", index=False, encoding="utf-8-sig")

    person_tab = person_level_table(data)
    person_tab.to_csv(output_dir / "person_table_for_cv.csv", index=False, encoding="utf-8-sig")

    folds = stratified_kfold_person_ids(person_tab, n_splits=args.n_splits, seed=args.seed)

    all_metrics = []
    split_records = []

    for fold_idx, test_ids in enumerate(folds, start=1):
        print("=" * 80)
        print(f"开始第 {fold_idx}/{args.n_splits} 折")

        test_set = set(test_ids.tolist())
        outer_train_tab = person_tab[~person_tab["person_id"].astype(str).isin(test_set)].copy()

        nn_train_ids, nn_valid_ids = stratified_train_valid_split(
            outer_train_tab,
            valid_size=args.nn_valid_size,
            seed=args.seed + 10000 + fold_idx,
        )

        fold_dir = output_dir / f"fold_{fold_idx:02d}"
        if fold_dir.exists():
            shutil.rmtree(fold_dir)
        fold_dir.mkdir(parents=True, exist_ok=True)

        outer_train_ids = outer_train_tab["person_id"].astype(str).to_numpy()

        save_fold_data_summary(
            data=data,
            fold_dir=fold_dir,
            outer_train_ids=outer_train_ids,
            nn_train_ids=nn_train_ids,
            nn_valid_ids=nn_valid_ids,
            test_ids=test_ids,
        )

        split_records.append({
            "fold": fold_idx,
            "n_outer_train_persons": len(set(outer_train_ids.tolist())),
            "n_nn_train_persons": len(set(nn_train_ids.tolist())),
            "n_nn_valid_persons": len(set(nn_valid_ids.tolist())),
            "n_test_persons": len(set(test_ids.tolist())),
        })

        # 为了公平比较，三种模型都使用同一份 train/valid/test 文件：
        # - train = NN train，即 outer train 中扣除 valid 后的训练集；
        # - val = NN valid，仅 Poisson NN 用于 early stopping；
        # - test = outer test，三种模型统一在这里评价。
        # frequency 和 Poisson GLM 不会使用 val 训练，只是原脚本会顺手生成 val 预测文件。
        write_split_files_for_nn(
            data=data,
            fold_dir=fold_dir,
            nn_train_ids=nn_train_ids,
            nn_valid_ids=nn_valid_ids,
            test_ids=test_ids,
        )

        run_classical_models(
            fold_dir=fold_dir,
            script_dir=script_dir,
            python_exe=sys.executable,
            glm_formula=args.glm_formula,
            glm_alpha=args.glm_alpha,
            rate_floor=args.rate_floor,
        )

        run_nn_model(
            fold=fold_idx,
            fold_dir=fold_dir,
            script_dir=script_dir,
            python_exe=sys.executable,
            nn_hidden_dims=args.nn_hidden_dims,
            nn_dropout=args.nn_dropout,
            nn_lr=args.nn_lr,
            nn_weight_decay=args.nn_weight_decay,
            nn_batch_size=args.nn_batch_size,
            nn_epochs=args.nn_epochs,
            nn_patience=args.nn_patience,
            nn_device=args.nn_device,
            seed=args.seed,
        )

        run_evaluation(fold_dir=fold_dir, script_dir=script_dir, python_exe=sys.executable)

        fold_metrics = read_fold_metrics(fold_dir, fold_idx)
        all_metrics.append(fold_metrics)

        print("-" * 80)
        print(f"第 {fold_idx}/{args.n_splits} 折完成。当前折核心指标：")
        show_cols = [
            "model",
            "poisson_nll",
            "group_rate_rmse_per_10000",
            "group_rate_mae_per_10000",
            "overall_OE_ratio",
            "brier_score",
            "binary_logloss",
        ]
        print(fold_metrics[show_cols].to_string(index=False))

        if args.clean_fold_outputs:
            maybe_clean_fold_outputs(fold_dir)

    metrics_by_fold = pd.concat(all_metrics, ignore_index=True)
    metrics_by_fold.to_csv(output_dir / "cv_metrics_by_fold.csv", index=False, encoding="utf-8-sig")

    split_df = pd.DataFrame(split_records)
    split_df.to_csv(output_dir / "cv_split_summary.csv", index=False, encoding="utf-8-sig")

    summary = make_cv_summary(metrics_by_fold)
    summary.to_csv(output_dir / "cv_metrics_summary.csv", index=False, encoding="utf-8-sig")

    config = vars(args).copy()
    config.update({
        "script_dir": str(script_dir),
        "excel_path": str(excel_path),
        "output_dir": str(output_dir),
    })
    with open(output_dir / "cv_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("交叉验证完成。核心输出文件：")
    print(output_dir / "cv_metrics_summary.csv")
    print(output_dir / "cv_metrics_by_fold.csv")
    print(output_dir / "cv_split_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
