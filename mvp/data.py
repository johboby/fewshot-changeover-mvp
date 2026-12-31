"""数据契约：MVP 的输入假设与真实数据接入口。

不成立条件（来自机会卡）：客户产线数字化基础（传感、数据采集）不具备，
则工具没有输入。因此本工具链只接受已落地的结构化特征向量，不做数采建设。

最小输入契约（CSV）：
  feature_0 ... feature_{d-1}  数值型，来自现有传感/视觉特征层
  label                        0=良品, 1=异常（仅标定/评估需要）
  phase                        old=换型前, new=换型后
换型后仅需：≤20 个已确认良品 + ≤20 个真实异常样本，即可完成重标定。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    """一次换型验证所需的全部数据切片。"""
    dim: int
    old_normal: np.ndarray        # 换型前良品，用于基线模型
    new_normal_cal: np.ndarray    # 换型后 ≤20 个确认良品（无异常标签）
    new_anom_real: np.ndarray     # 换型后 ≤20 个真实异常样本
    new_normal_eval: np.ndarray   # 换型后评估良品（不参与标定）
    new_anom_eval: np.ndarray     # 换型后评估异常（不参与标定）
    defect_dir: np.ndarray | None = None  # 仅模拟数据用于诊断，真实数据为 None


def simulate(seed: int = 17, dim: int = 8,
             n_old_normal: int = 600, n_new_normal_eval: int = 800,
             n_new_anom_eval: int = 80, n_cal: int = 20, n_real_anom: int = 20,
             drift_strength: float = 1.0) -> Dataset:
    """生成"工况漂移 + 个位数/二十以内异常样本"的可复现模拟数据。

    漂移设计：换型后正常样本均值发生偏移、方差放大，缺陷方向本身也略有变化。
    这模拟了"虚实迁移波动 / 跨型号分布不一致"，而不是同分布抽样。
    """
    rng = np.random.default_rng(seed)
    base_std = 1.0

    def normals(n: int, mu: np.ndarray, scale: float) -> np.ndarray:
        return mu + rng.normal(0, base_std * scale, size=(n, dim))

    # 缺陷方向：稀疏，仅少数维度有响应（贴近真实工艺缺陷的表现形式）
    defect = np.zeros(dim)
    for idx, amp in [(1, 3.6), (4, -3.0), (6, 2.8)]:
        defect[idx] = amp

    mu_old = np.zeros(dim)
    # 换型带来的正常工况漂移
    shift = np.zeros(dim)
    shift[0] = 0.85 * drift_strength
    shift[3] = 0.55 * drift_strength
    shift[5] = -0.35 * drift_strength
    mu_new = mu_old + shift
    scale_new = 1.30

    def with_defect(normal: np.ndarray, gain: float) -> np.ndarray:
        gamma = rng.uniform(0.75, 1.30, size=(normal.shape[0], 1))
        return normal + gamma * gain * defect + rng.normal(0, 0.25, size=normal.shape)

    old_normal = normals(n_old_normal, mu_old, 1.0)
    new_normal_cal = normals(n_cal, mu_new, scale_new)
    new_anom_real = with_defect(normals(n_real_anom, mu_new, scale_new), gain=1.0)
    new_normal_eval = normals(n_new_normal_eval, mu_new, scale_new)
    # 换型后缺陷表现略有变化（漂移不只作用于良品）
    new_anom_eval = with_defect(normals(n_new_anom_eval, mu_new, scale_new), gain=1.12)

    return Dataset(dim=dim, old_normal=old_normal,
                   new_normal_cal=new_normal_cal, new_anom_real=new_anom_real,
                   new_normal_eval=new_normal_eval, new_anom_eval=new_anom_eval,
                   defect_dir=defect)


def load_csv(path: str | Path) -> Dataset:
    """接入真实工序数据：按 phase 切片，标定集取前 max 个样本。"""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        raise ValueError("CSV 为空")
    feat_cols = sorted([k for k in rows[0] if k.startswith("feature_")],
                       key=lambda k: int(k.split("_")[1]))
    if not feat_cols:
        raise ValueError("缺少 feature_0 ... feature_N 列：产线无结构化特征输入，工具不成立")
    dim = len(feat_cols)

    def pick(phase: str, label: int) -> np.ndarray:
        arr = [np.array([float(r[c]) for c in feat_cols]) for r in rows
               if r.get("phase") == phase and int(float(r.get("label", -1))) == label]
        return np.stack(arr) if arr else np.empty((0, dim))

    old_normal = pick("old", 0)
    new_normal_all = pick("new", 0)
    new_anom_all = pick("new", 1)
    if old_normal.size == 0 or new_normal_all.size == 0 or new_anom_all.size == 0:
        raise ValueError("old/new 的良品或异常切片为空，无法完成一次重标定验证")

    n_cal = min(20, len(new_normal_all) // 2)
    n_real = min(20, len(new_anom_all) // 2)
    return Dataset(dim=dim, old_normal=old_normal,
                   new_normal_cal=new_normal_all[:n_cal],
                   new_anom_real=new_anom_all[:n_real],
                   new_normal_eval=new_normal_all[n_cal:],
                   new_anom_eval=new_anom_all[n_real:])


def build_eval_stream(ds: Dataset, seed: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """把评估集按时间顺序交织成一条产线流，返回 (特征, 标签)。"""
    x = np.vstack([ds.new_normal_eval, ds.new_anom_eval])
    y = np.concatenate([np.zeros(len(ds.new_normal_eval), dtype=int),
                        np.ones(len(ds.new_anom_eval), dtype=int)])
    order = np.random.default_rng(seed).permutation(len(y))
    return x[order], y[order]
