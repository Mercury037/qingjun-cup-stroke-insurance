# -*- coding: utf-8 -*-
"""
11_train_cox_nn.py

训练 Neural Cox / DeepSurv 模型，用于估计后遗症状态 -> 死亡 的生存曲线。

输入：
    survival_train.csv / val.csv / test.csv
    person_period_train.csv / val.csv / test.csv

输出：
    cox_nn.pt
    cox_nn_config.json
    cox_nn_training_history.csv
    cox_nn_baseline_hazard.csv
    predictions_cox_nn_train.csv / val.csv / test.csv
    result_cox_nn_test_group_table.csv

说明：
- Cox-NN 的时间变量是进入后遗症后的持续时间 duration_years；
- 神经网络只输出相对风险评分 f_theta(X)；
- 基准累计风险函数用训练集上的 Breslow 估计得到；
- person-period 预测时，对每个片段计算
      mu_hat = [H0(duration_end)-H0(duration_start)] * exp(f_theta(X))。
"""

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

MODEL_FILE = Path(__file__).resolve().with_name("10_cox_nn_model.py")
spec = importlib.util.spec_from_file_location("cox_nn_model", MODEL_FILE)
cox_nn_model = importlib.util.module_from_spec(spec)
sys.modules["cox_nn_model"] = cox_nn_model
spec.loader.exec_module(cox_nn_model)

CoxRiskMLP = cox_nn_model.CoxRiskMLP
SurvivalDataset = cox_nn_model.SurvivalDataset
build_feature_config = cox_nn_model.build_feature_config
cox_breslow_loss = cox_nn_model.cox_breslow_loss
score_dataframe = cox_nn_model.score_dataframe
estimate_baseline_cumulative_hazard = cox_nn_model.estimate_baseline_cumulative_hazard
step_cumhaz = cox_nn_model.step_cumhaz

GROUP_COLS = ["性别", "age_range", "duration_year"]
DURATION_LEVELS = [str(i) for i in range(1, 10)] + ["10+"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_survival(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["duration_years"] = pd.to_numeric(df["duration_years"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").fillna(0).astype(int)
    df["sample_weight"] = pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    df["entry_age_mid"] = pd.to_numeric(df["entry_age_mid"], errors="coerce")
    df = df[(df["duration_years"].notna()) & (df["duration_years"] > 0) & (df["entry_age_mid"].notna())].copy()
    if df.empty:
        raise ValueError("survival 数据为空，请检查 01_data_processing.py 的输出。")
    return df.reset_index(drop=True)


def prepare_period(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["exposure"] > 0].copy()
    df["age_range"] = df["age_range"].astype(str)
    df["duration_year"] = pd.Categorical(df["duration_year"].astype(str), categories=DURATION_LEVELS, ordered=True)
    df["entry_age_mid"] = pd.to_numeric(df["entry_age_mid"], errors="coerce")
    df["duration_start"] = pd.to_numeric(df["duration_start"], errors="coerce").fillna(0.0)
    df["duration_end"] = pd.to_numeric(df["duration_end"], errors="coerce")
    return df.reset_index(drop=True)


def read_survival_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"survival_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    return prepare_survival(pd.read_csv(path))


def read_period_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    return prepare_period(pd.read_csv(path))


def full_batch_loss(model, df: pd.DataFrame, config, device: str) -> float:
    ds = SurvivalDataset(df, config)
    x = ds.x.to(device)
    duration = ds.duration.to(device)
    event = ds.event.to(device)
    weight = ds.weight.to(device)
    model.eval()
    with torch.no_grad():
        score = model(x)
        loss = cox_breslow_loss(score, duration, event, weight)
    return float(loss.detach().cpu().item())


def train_one_epoch(model, df: pd.DataFrame, config, optimizer, device: str, batch_size: int | None = None):
    """
    Cox loss 依赖风险集。默认使用全 batch 训练最稳；当数据特别大时可设 batch_size 做近似训练。
    """
    if batch_size is None or batch_size <= 0 or batch_size >= len(df):
        ds = SurvivalDataset(df, config)
        x = ds.x.to(device)
        duration = ds.duration.to(device)
        event = ds.event.to(device)
        weight = ds.weight.to(device)
        model.train()
        optimizer.zero_grad()
        score = model(x)
        loss = cox_breslow_loss(score, duration, event, weight)
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu().item())

    loader = DataLoader(SurvivalDataset(df, config), batch_size=batch_size, shuffle=True)
    total = 0.0
    n = 0
    model.train()
    for x, duration, event, weight in loader:
        x = x.to(device)
        duration = duration.to(device)
        event = event.to(device)
        weight = weight.to(device)
        optimizer.zero_grad()
        score = model(x)
        loss = cox_breslow_loss(score, duration, event, weight)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu().item()) * len(x)
        n += len(x)
    return total / max(n, 1)


def add_cox_nn_predictions(model, config, period: pd.DataFrame, times: np.ndarray, cumhaz: np.ndarray, device: str, rate_floor: float = 1e-12) -> pd.DataFrame:
    out = prepare_period(period)
    score = score_dataframe(model, out, config, device=device)
    risk_score = np.exp(np.clip(score, -20.0, 20.0))

    t0 = pd.to_numeric(out["duration_start"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    t1 = pd.to_numeric(out["duration_end"], errors="coerce").to_numpy(dtype=float)
    exposure = pd.to_numeric(out["exposure"], errors="coerce").to_numpy(dtype=float)
    t1 = np.maximum(t1, t0 + np.maximum(exposure, 1e-12))

    h0_0 = step_cumhaz(times, cumhaz, t0)
    h0_1 = step_cumhaz(times, cumhaz, t1)
    delta_h0 = np.maximum(h0_1 - h0_0, 0.0)
    mu = np.maximum(delta_h0 * risk_score, rate_floor)

    out["cox_nn_score"] = score
    out["cox_nn_risk_score"] = risk_score
    out["mu_hat"] = mu
    out["lambda_hat"] = (out["mu_hat"] / pd.to_numeric(out["exposure"], errors="coerce")).clip(lower=rate_floor)
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])
    out["weighted_mu_hat"] = pd.to_numeric(out["sample_weight"], errors="coerce").fillna(1.0) * out["mu_hat"]
    out["model"] = "cox_nn"
    return out


def group_prediction_table(pred: pd.DataFrame) -> pd.DataFrame:
    tab = pred.groupby(GROUP_COLS, observed=False).agg(
        policy_count=("policy_count", "sum"),
        weighted_exposure=("weighted_exposure", "sum"),
        observed_claim_count=("weighted_claim_count", "sum"),
        pred_claim_count=("weighted_mu_hat", "sum"),
    ).reset_index()
    tab["observed_rate"] = tab["observed_claim_count"] / tab["weighted_exposure"]
    tab["pred_rate"] = tab["pred_claim_count"] / tab["weighted_exposure"]
    tab["observed_rate_per_10000"] = tab["observed_rate"] * 10000
    tab["pred_rate_per_10000"] = tab["pred_rate"] * 10000
    tab["OE_ratio"] = tab["observed_claim_count"] / tab["pred_claim_count"].replace(0, np.nan)
    return tab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--hidden_dims", type=str, default="32,32")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=0, help="默认 0 表示全 batch Cox loss；大样本可设为 2048/4096 做近似。")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rate_floor", type=float, default=1e-12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    set_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)

    train_surv = read_survival_split(output_dir, "train")
    val_surv = read_survival_split(output_dir, "val")
    test_surv = read_survival_split(output_dir, "test")

    train_event_weight = float((train_surv["event"] * train_surv["sample_weight"]).sum())
    val_event_weight = float((val_surv["event"] * val_surv["sample_weight"]).sum())
    if train_event_weight <= 0:
        raise ValueError("训练集中没有后遗症后死亡事件，无法训练 Cox-NN。")
    if val_event_weight <= 0:
        print("警告：验证集中没有后遗症后死亡事件，Cox-NN 将用 train loss 做 early stopping 参考。")

    config = build_feature_config(train_surv)
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    model = CoxRiskMLP(input_dim=config.input_dim, hidden_dims=hidden_dims, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    history = []
    batch_size = None if args.batch_size <= 0 else args.batch_size

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_surv, config, optimizer, device=device, batch_size=batch_size)
        val_loss = full_batch_loss(model, val_surv, config, device=device) if val_event_weight > 0 else train_loss
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:04d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if np.isfinite(val_loss) and val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}. best_val={best_val:.6f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # 基准累计风险必须用训练集和最终模型重新估计。
    train_score = score_dataframe(model, train_surv, config, device=device)
    train_risk_score = np.exp(np.clip(train_score, -20.0, 20.0))
    times, cumhaz = estimate_baseline_cumulative_hazard(train_surv, train_risk_score)
    if len(times) == 0:
        raise ValueError("训练集无法估计 Cox-NN 基准风险：没有有效死亡事件。")

    torch.save(model.state_dict(), output_dir / "cox_nn.pt")
    with open(output_dir / "cox_nn_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)
    pd.DataFrame(history).to_csv(output_dir / "cox_nn_training_history.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"time": times, "baseline_cumhaz": cumhaz}).to_csv(output_dir / "cox_nn_baseline_hazard.csv", index=False, encoding="utf-8-sig")

    with open(output_dir / "cox_nn_summary.txt", "w", encoding="utf-8") as f:
        f.write("Neural Cox / DeepSurv 模型\n")
        f.write("模型形式：lambda(t|X)=lambda0(t)*exp(f_theta(X))\n")
        f.write("协变量：性别 one-hot + entry_age_mid 标准化\n")
        f.write(f"hidden_dims={hidden_dims}, dropout={args.dropout}, lr={args.lr}, weight_decay={args.weight_decay}\n")
        f.write(f"best_val_loss={best_val}\n")
        f.write(f"train_n={len(train_surv)}, val_n={len(val_surv)}, test_n={len(test_surv)}\n")
        f.write(f"train_weighted_events={train_event_weight}\n")

    preds = {}
    for split_name in ["train", "val", "test"]:
        period = read_period_split(output_dir, split_name)
        pred = add_cox_nn_predictions(model, config, period, times, cumhaz, device=device, rate_floor=args.rate_floor)
        preds[split_name] = pred
        pred.to_csv(output_dir / f"predictions_cox_nn_{split_name}.csv", index=False, encoding="utf-8-sig")

    group_prediction_table(preds["test"]).to_csv(output_dir / "result_cox_nn_test_group_table.csv", index=False, encoding="utf-8-sig")
    print("Cox-NN 模型完成。best_val=", best_val)


if __name__ == "__main__":
    main()
