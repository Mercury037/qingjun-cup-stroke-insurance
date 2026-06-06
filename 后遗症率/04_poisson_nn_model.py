# -*- coding: utf-8 -*-
"""
04_poisson_nn_model.py

Poisson-NN / neural hazard model 的模型文件。

模型含义：
    神经网络输出 eta = log(lambda)，
    其中 lambda 是单位暴露时间内的脑中风后遗症发生率。

训练 loss：
    sum_i w_i [ exposure_i * exp(eta_i) - y_i * eta_i ] / sum_i w_i

其中：
    y_i = 该年龄段是否发生脑中风后遗症事件；
    exposure_i = 该年龄段暴露时间；
    w_i = sample_weight。
"""

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


@dataclass
class FeatureConfig:
    sex_columns: List[str]
    age_mean: float
    age_std: float
    input_dim: int


def build_feature_config(train: pd.DataFrame) -> FeatureConfig:
    sex_dummies = pd.get_dummies(train["性别"].astype(str), prefix="sex")
    sex_columns = list(sex_dummies.columns)

    age_mean = float(train["age_mid"].mean())
    age_std = float(train["age_mid"].std())
    if not np.isfinite(age_std) or age_std <= 0:
        age_std = 1.0

    input_dim = 1 + len(sex_columns)
    return FeatureConfig(
        sex_columns=sex_columns,
        age_mean=age_mean,
        age_std=age_std,
        input_dim=input_dim,
    )


def make_features(df: pd.DataFrame, config: FeatureConfig) -> np.ndarray:
    out = pd.DataFrame(index=df.index)

    out["age_mid_scaled"] = (df["age_mid"].astype(float) - config.age_mean) / config.age_std

    sex_dummies = pd.get_dummies(df["性别"].astype(str), prefix="sex")
    sex_dummies = sex_dummies.reindex(columns=config.sex_columns, fill_value=0)

    out = pd.concat([out, sex_dummies], axis=1)
    return out.astype("float32").to_numpy()


class PersonPeriodDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: FeatureConfig):
        self.x = torch.tensor(make_features(df, config), dtype=torch.float32)
        self.exposure = torch.tensor(df["exposure"].astype("float32").to_numpy(), dtype=torch.float32).view(-1, 1)
        self.y = torch.tensor(df["claim_count"].astype("float32").to_numpy(), dtype=torch.float32).view(-1, 1)
        self.weight = torch.tensor(df["sample_weight"].astype("float32").to_numpy(), dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.exposure[idx], self.y[idx], self.weight[idx]


class PoissonHazardMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int] = (32, 32),
        dropout: float = 0.0,
        eta_min: float = -20.0,
        eta_max: float = 5.0,
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(h)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = int(h)

        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)
        self.eta_min = eta_min
        self.eta_max = eta_max

    def forward(self, x):
        eta = self.net(x)
        eta = torch.clamp(eta, min=self.eta_min, max=self.eta_max)
        return eta

    def predict_lambda(self, x):
        eta = self.forward(x)
        return torch.exp(eta)


def poisson_hazard_loss(eta, exposure, y, weight, eps: float = 1e-12):
    """
    加权 Poisson hazard loss:
        w * [t * exp(eta) - y * eta]
    """
    lam = torch.exp(eta).clamp_min(eps)
    loss = exposure * lam - y * eta
    weighted = weight * loss
    return weighted.sum() / weight.sum().clamp_min(eps)


@torch.no_grad()
def predict_dataframe(model: nn.Module, df: pd.DataFrame, config: FeatureConfig, device: str = "cpu") -> pd.DataFrame:
    model.eval()
    x = torch.tensor(make_features(df, config), dtype=torch.float32).to(device)
    eta = model(x)
    lam = torch.exp(eta).cpu().numpy().reshape(-1)

    out = df.copy()
    out["lambda_hat"] = lam
    out["mu_hat"] = out["exposure"].to_numpy() * out["lambda_hat"].to_numpy()
    out["p_hat"] = 1.0 - np.exp(-out["mu_hat"])
    out["weighted_mu_hat"] = out["sample_weight"] * out["mu_hat"]
    out["model"] = "poisson_nn"
    return out
