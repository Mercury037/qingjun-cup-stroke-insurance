# -*- coding: utf-8 -*-
"""
10_cox_nn_model.py

Neural Cox / DeepSurv 模型文件，用于估计后遗症状态 -> 死亡 的生存曲线。

模型形式：
    lambda(t | X) = lambda_0(t) * exp(f_theta(X))

其中：
- t 是进入后遗症状态后的持续时间；
- lambda_0(t) 刻画“后遗症第几年”的基准风险；
- f_theta(X) 是神经网络风险评分，默认 X 包含进入后遗症年龄和性别。

训练损失：加权 Cox 部分似然的负数，ties 按 Breslow 方式处理。
"""

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


@dataclass
class CoxNNFeatureConfig:
    sex_columns: List[str]
    entry_age_mean: float
    entry_age_std: float
    input_dim: int


def build_feature_config(train: pd.DataFrame) -> CoxNNFeatureConfig:
    sex_dummies = pd.get_dummies(train["性别"].astype(str), prefix="sex")
    sex_columns = list(sex_dummies.columns)

    entry_age = pd.to_numeric(train["entry_age_mid"], errors="coerce")
    entry_age_mean = float(entry_age.mean())
    entry_age_std = float(entry_age.std())
    if not np.isfinite(entry_age_mean):
        entry_age_mean = 0.0
    if not np.isfinite(entry_age_std) or entry_age_std <= 0:
        entry_age_std = 1.0

    input_dim = 1 + len(sex_columns)
    return CoxNNFeatureConfig(
        sex_columns=sex_columns,
        entry_age_mean=entry_age_mean,
        entry_age_std=entry_age_std,
        input_dim=input_dim,
    )


def make_features(df: pd.DataFrame, config: CoxNNFeatureConfig) -> np.ndarray:
    out = pd.DataFrame(index=df.index)
    entry_age = pd.to_numeric(df["entry_age_mid"], errors="coerce").fillna(config.entry_age_mean)
    out["entry_age_mid_scaled"] = (entry_age.astype(float) - config.entry_age_mean) / config.entry_age_std

    sex_dummies = pd.get_dummies(df["性别"].astype(str), prefix="sex")
    sex_dummies = sex_dummies.reindex(columns=config.sex_columns, fill_value=0)

    out = pd.concat([out, sex_dummies], axis=1)
    return out.astype("float32").to_numpy()


class SurvivalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: CoxNNFeatureConfig):
        self.x = torch.tensor(make_features(df, config), dtype=torch.float32)
        self.duration = torch.tensor(pd.to_numeric(df["duration_years"], errors="coerce").astype("float32").to_numpy(), dtype=torch.float32)
        self.event = torch.tensor(pd.to_numeric(df["event"], errors="coerce").fillna(0).astype("float32").to_numpy(), dtype=torch.float32)
        self.weight = torch.tensor(pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0).astype("float32").to_numpy(), dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.duration[idx], self.event[idx], self.weight[idx]


class CoxRiskMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int] = (32, 32),
        dropout: float = 0.0,
        score_min: float = -10.0,
        score_max: float = 10.0,
    ):
        super().__init__()
        layers = []
        prev_dim = int(input_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(h)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = int(h)
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
        self.score_min = float(score_min)
        self.score_max = float(score_max)

    def forward(self, x):
        score = self.net(x).view(-1)
        return torch.clamp(score, min=self.score_min, max=self.score_max)


def cox_breslow_loss(score, duration, event, weight, eps: float = 1e-12):
    """
    加权 Cox 部分似然负对数。ties 采用 Breslow 近似。

    loss = - sum_t [ sum_{i:T_i=t,delta_i=1} w_i score_i
                     - d_w(t) log(sum_{l:T_l>=t} w_l exp(score_l)) ] / sum_i w_i delta_i
    """
    duration = duration.view(-1)
    event = event.view(-1)
    weight = weight.view(-1).clamp_min(0.0)
    score = score.view(-1)

    event_weight_total = torch.sum(weight * event)
    if event_weight_total.item() <= 0:
        # 没有事件时 Cox 部分似然不可识别；返回可反传的零损失，外层应避免这种训练集。
        return torch.sum(score * 0.0)

    order = torch.argsort(duration, descending=True)
    t = duration[order]
    e = event[order]
    w = weight[order]
    s = score[order]

    risk = w * torch.exp(s)
    cum_risk = torch.cumsum(risk, dim=0)

    unique_t, counts = torch.unique_consecutive(t, return_counts=True)
    group_id = torch.repeat_interleave(torch.arange(len(unique_t), device=score.device), counts)
    end_idx = torch.cumsum(counts, dim=0) - 1
    risk_sum_by_group = cum_risk[end_idx].clamp_min(eps)

    event_w_by_group = torch.zeros(len(unique_t), dtype=score.dtype, device=score.device)
    event_w_by_group.scatter_add_(0, group_id, w * e)

    event_score_sum = torch.sum(w * e * s)
    log_risk_sum = torch.sum(event_w_by_group * torch.log(risk_sum_by_group))
    neg_log_lik = -(event_score_sum - log_risk_sum)
    return neg_log_lik / event_weight_total.clamp_min(eps)


@torch.no_grad()
def score_dataframe(model: nn.Module, df: pd.DataFrame, config: CoxNNFeatureConfig, device: str = "cpu") -> np.ndarray:
    model.eval()
    x = torch.tensor(make_features(df, config), dtype=torch.float32).to(device)
    score = model(x).detach().cpu().numpy().reshape(-1)
    return score


def estimate_baseline_cumulative_hazard(train_surv: pd.DataFrame, risk_score: np.ndarray, eps: float = 1e-12):
    """用 Breslow 估计 Cox-NN 的基准累计风险函数。"""
    dat = train_surv.copy().reset_index(drop=True)
    dat["duration_years"] = pd.to_numeric(dat["duration_years"], errors="coerce")
    dat["event"] = pd.to_numeric(dat["event"], errors="coerce").fillna(0).astype(float)
    dat["sample_weight"] = pd.to_numeric(dat["sample_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    dat["risk_score"] = np.asarray(risk_score, dtype=float)
    dat = dat[(dat["duration_years"].notna()) & (dat["duration_years"] > 0)].copy()
    if dat.empty:
        return np.array([], dtype=float), np.array([], dtype=float)

    dat["weighted_risk"] = dat["sample_weight"] * dat["risk_score"]
    dat["event_weight"] = dat["sample_weight"] * dat["event"]

    grouped = dat.groupby("duration_years", as_index=False).agg(
        risk_at_time=("weighted_risk", "sum"),
        event_weight=("event_weight", "sum"),
    )
    grouped = grouped.sort_values("duration_years", ascending=False).reset_index(drop=True)
    grouped["risk_set_sum"] = grouped["risk_at_time"].cumsum()
    event_rows = grouped[grouped["event_weight"] > 0].copy()
    if event_rows.empty:
        return np.array([], dtype=float), np.array([], dtype=float)

    event_rows = event_rows.sort_values("duration_years", ascending=True).reset_index(drop=True)
    event_rows["delta_h0"] = event_rows["event_weight"] / event_rows["risk_set_sum"].clip(lower=eps)
    event_rows["cumhaz"] = event_rows["delta_h0"].cumsum()
    return event_rows["duration_years"].to_numpy(dtype=float), event_rows["cumhaz"].to_numpy(dtype=float)


def step_cumhaz(times: np.ndarray, cumhaz: np.ndarray, t) -> np.ndarray:
    arr = np.asarray(t, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    if len(times) == 0:
        return out
    idx = np.searchsorted(times, arr, side="right") - 1
    mask = idx >= 0
    out[mask] = cumhaz[idx[mask]]
    return out
