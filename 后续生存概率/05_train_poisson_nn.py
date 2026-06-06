# -*- coding: utf-8 -*-
"""
05_train_poisson_nn.py

训练后遗症状态 -> 死亡 的 Poisson-NN / neural hazard model。
默认输出：
    poisson_nn.pt
    nn_config.json
    nn_training_history.csv
    predictions_nn_train.csv / val.csv / test.csv
    result_nn_rate_table.csv
    result_nn_test_group_table.csv
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

MODEL_FILE = Path(__file__).resolve().with_name("04_poisson_nn_model.py")
spec = importlib.util.spec_from_file_location("poisson_nn_model", MODEL_FILE)
poisson_nn_model = importlib.util.module_from_spec(spec)
sys.modules["poisson_nn_model"] = poisson_nn_model
spec.loader.exec_module(poisson_nn_model)

PoissonHazardMLP = poisson_nn_model.PoissonHazardMLP
PersonPeriodDataset = poisson_nn_model.PersonPeriodDataset
build_feature_config = poisson_nn_model.build_feature_config
poisson_hazard_loss = poisson_nn_model.poisson_hazard_loss
predict_dataframe = poisson_nn_model.predict_dataframe

GROUP_COLS = ["性别", "age_range", "duration_year"]
DURATION_LEVELS = [str(i) for i in range(1, 10)] + ["10+"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["exposure"] > 0].copy()
    df["age_range"] = df["age_range"].astype(str)
    df["duration_year"] = pd.Categorical(df["duration_year"].astype(str), categories=DURATION_LEVELS, ordered=True)
    return df


def read_split(output_dir: Path, split: str) -> pd.DataFrame:
    path = output_dir / f"person_period_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 01_data_processing.py")
    return prepare(pd.read_csv(path))


def evaluate_loss(model, loader, device):
    model.eval()
    total_loss_times_weight = 0.0
    total_weight = 0.0
    with torch.no_grad():
        for x, exposure, y, weight in loader:
            x = x.to(device)
            exposure = exposure.to(device)
            y = y.to(device)
            weight = weight.to(device)
            eta = model(x)
            batch_loss = poisson_hazard_loss(eta, exposure, y, weight)
            wsum = weight.sum().item()
            total_loss_times_weight += batch_loss.item() * wsum
            total_weight += wsum
    return total_loss_times_weight / max(total_weight, 1e-12)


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


def make_result_rate_table(train_pred: pd.DataFrame, test_pred: pd.DataFrame) -> pd.DataFrame:
    train_tab = group_prediction_table(train_pred).rename(columns={
        "policy_count": "train_policy_count",
        "weighted_exposure": "train_weighted_exposure",
        "observed_claim_count": "train_observed_claim_count",
        "pred_claim_count": "train_pred_claim_count",
        "observed_rate_per_10000": "train_observed_rate_per_10000",
        "pred_rate_per_10000": "train_pred_rate_per_10000",
    })
    test_tab = group_prediction_table(test_pred).rename(columns={
        "policy_count": "test_policy_count",
        "weighted_exposure": "test_weighted_exposure",
        "observed_claim_count": "test_observed_claim_count",
        "pred_claim_count": "test_pred_claim_count",
        "observed_rate_per_10000": "test_observed_rate_per_10000",
        "pred_rate_per_10000": "test_pred_rate_per_10000",
    })
    keep_train = GROUP_COLS + ["train_policy_count", "train_weighted_exposure", "train_observed_claim_count", "train_pred_claim_count", "train_observed_rate_per_10000", "train_pred_rate_per_10000"]
    keep_test = GROUP_COLS + ["test_policy_count", "test_weighted_exposure", "test_observed_claim_count", "test_pred_claim_count", "test_observed_rate_per_10000", "test_pred_rate_per_10000", "OE_ratio"]
    return train_tab[keep_train].merge(test_tab[keep_test], on=GROUP_COLS, how="outer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--hidden_dims", type=str, default="32,32")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    set_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)

    train = read_split(output_dir, "train")
    val = read_split(output_dir, "val")
    test = read_split(output_dir, "test")

    config = build_feature_config(train)
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    model = PoissonHazardMLP(input_dim=config.input_dim, hidden_dims=hidden_dims, dropout=args.dropout).to(device)

    train_loader = DataLoader(PersonPeriodDataset(train, config), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PersonPeriodDataset(val, config), batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_weighted = 0.0
        train_weight = 0.0
        for x, exposure, y, weight in train_loader:
            x = x.to(device)
            exposure = exposure.to(device)
            y = y.to(device)
            weight = weight.to(device)
            optimizer.zero_grad()
            eta = model(x)
            loss = poisson_hazard_loss(eta, exposure, y, weight)
            loss.backward()
            optimizer.step()
            wsum = weight.sum().item()
            train_loss_weighted += loss.item() * wsum
            train_weight += wsum

        train_loss = train_loss_weighted / max(train_weight, 1e-12)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:04d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val - 1e-8:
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

    torch.save(model.state_dict(), output_dir / "poisson_nn.pt")
    with open(output_dir / "nn_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)
    pd.DataFrame(history).to_csv(output_dir / "nn_training_history.csv", index=False, encoding="utf-8-sig")

    preds = {}
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        pred = predict_dataframe(model, df, config, device=device)
        preds[split_name] = pred
        pred.to_csv(output_dir / f"predictions_nn_{split_name}.csv", index=False, encoding="utf-8-sig")

    make_result_rate_table(preds["train"], preds["test"]).to_csv(output_dir / "result_nn_rate_table.csv", index=False, encoding="utf-8-sig")
    group_prediction_table(preds["test"]).to_csv(output_dir / "result_nn_test_group_table.csv", index=False, encoding="utf-8-sig")
    print("Poisson NN 完成。best_val=", best_val)


if __name__ == "__main__":
    main()
