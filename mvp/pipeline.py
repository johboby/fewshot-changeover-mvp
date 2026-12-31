"""合成 + 换型重标定 + 置信度回退推理。

设计原则（对应机会卡）：
1. 异常样本个位数到二十以内 → 合成只用于阈值搜索与置信度带估计，绝不进评估标签；
2. 换型后不能停线 → 重标定只用 ≤20 个确认良品 + ≤20 个真实异常，不做长时采集；
3. 何时该报警交给工艺员 → 模型只给建议阈值与回放预估，工艺员取值优先；
4. 置信度不足自动回退到人工/规则 → 灰色带 + 防抖 + 硬规则兜底。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- 基础打分
def _score(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """对角马氏距离（欧氏 z 范数）。std 做下限保护，避免小样本估计塌缩。"""
    z = (np.atleast_2d(x) - mean) / np.maximum(std, 1e-6)
    return np.linalg.norm(z, axis=1)


def fit_baseline(old_normal: np.ndarray) -> dict:
    """换型前的既有模型：正常样本中心 + 尺度 + 高分位阈值。"""
    mean = old_normal.mean(axis=0)
    std = old_normal.std(axis=0, ddof=1)
    tau = float(np.quantile(_score(old_normal, mean, std), 0.995))
    return {"mean": mean, "std": std, "tau": tau}


def baseline_infer(x: np.ndarray, model: dict) -> list[str]:
    """基线行为：换型后直接沿用旧模型，无重标定、无回退。"""
    s = _score(x, model["mean"], model["std"])
    return ["ALARM" if v >= model["tau"] else "OK" for v in s]


# ---------------------------------------------------------------- 异常样本合成
def synthesize_anomalies(z_real: np.ndarray, z_cal: np.ndarray,
                         n_synth: int, rng: np.random.Generator) -> np.ndarray:
    """三种构造方式，全部在对齐后的 z 空间进行：
       a) 真实异常类内插值（SMOTE 式），缓解个位数样本的稀疏；
       b) 类内加性扰动，幅度按类内方差自适应；
       c) 缺陷方向迁移：把"异常相对良品的偏移"叠加到换型后良品基底上，
          解决换型后异常表现漂移、旧异常样本不覆盖新型号的问题。
    """
    if len(z_real) == 0:
        raise ValueError("没有真实异常样本，无法构造合成样本")
    out = []
    n_a = n_synth // 3
    n_b = n_synth // 3
    n_c = n_synth - n_a - n_b

    # a) 插值
    for _ in range(n_a):
        i, j = rng.integers(0, len(z_real), size=2)
        lam = rng.uniform(0.15, 0.85)
        out.append(z_real[i] + lam * (z_real[j] - z_real[i]))

    # b) 扰动：噪声按异常类内标准差取 15%
    within = np.maximum(z_real.std(axis=0, ddof=1) if len(z_real) > 1
                        else np.ones(z_real.shape[1]), 0.1)
    for _ in range(n_b):
        i = rng.integers(0, len(z_real))
        out.append(z_real[i] + rng.normal(0, 0.15 * within))

    # c) 缺陷方向迁移
    offset = z_real.mean(axis=0) - z_cal.mean(axis=0)
    gain = rng.uniform(0.85, 1.20, size=(n_c, 1))
    idx = rng.integers(0, len(z_cal), size=n_c)
    out.extend(z_cal[idx] + gain * offset + rng.normal(0, 0.10, size=(n_c, z_cal.shape[1])))

    return np.stack(out)


def synthesize_normals(z_cal: np.ndarray, n: int,
                       rng: np.random.Generator) -> np.ndarray:
    """仅用于阈值搜索时估计误检率：20 个良品直接估 5% 粒度太粗。"""
    idx = rng.integers(0, len(z_cal), size=n)
    return z_cal[idx] + rng.normal(0, 0.20, size=(n, z_cal.shape[1]))


# ---------------------------------------------------------------- 换型重标定
@dataclass
class CalibrationResult:
    mean: np.ndarray
    std: np.ndarray
    suggested_tau: float
    tau: float
    tau_source: str                 # "工艺员" 或 "模型建议"
    n_real_anom: int
    n_synth: int
    search_table: list[dict] = field(default_factory=list)

    def align(self, x: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(x) - self.mean) / np.maximum(self.std, 1e-6)


class ChangeoverAdapter:
    """少样本工况适配器：一次换型 = 一次 calibrate()。"""

    def __init__(self, config: dict, baseline: dict, seed: int = 7):
        self.cfg = config
        self.baseline = baseline
        self.rng = np.random.default_rng(seed)
        self.cal: CalibrationResult | None = None

    def calibrate(self, new_normal_cal: np.ndarray,
                  new_anom_real: np.ndarray) -> CalibrationResult:
        dec = self.cfg["工艺员决策"]
        con = self.cfg["标定约束"]
        n_cal = min(len(new_normal_cal), con["max_normal_cal_samples"])
        n_real = min(len(new_anom_real), con["max_real_anomaly_samples"])
        cal = np.asarray(new_normal_cal[:n_cal], dtype=float)
        real = np.asarray(new_anom_real[:n_real], dtype=float)
        if len(real) == 0:
            raise ValueError("异常样本为 0：不满足最小验证前提")

        # 1) 工况对齐：≤20 个良品估计新中心/尺度，用收缩估计防止小样本方差塌缩
        alpha = con["shrinkage_alpha"]
        mean = cal.mean(axis=0)
        std = alpha * cal.std(axis=0, ddof=1) + (1 - alpha) * self.baseline["std"]
        std = np.maximum(std, 0.3)

        z_cal = (cal - mean) / std
        z_real = (real - mean) / std

        # 2) 合成样本（只进阈值搜索，不进评估）
        z_synth = synthesize_anomalies(z_real, z_cal, con["n_synth"], self.rng)
        z_norm_synth = synthesize_normals(z_cal, con["n_synth"], self.rng)
        w = con["synth_weight"]

        s_norm = np.linalg.norm(z_norm_synth, axis=1)
        s_real = np.linalg.norm(z_real, axis=1)
        s_synth = np.linalg.norm(z_synth, axis=1)

        # 3) 阈值网格搜索：在工艺员给定范围内，按误检/漏检代价选建议值
        lo, hi = dec["alarm_threshold_range"]
        table = []
        for tau in np.linspace(lo, hi, 121):
            fp_rate = float(np.mean(s_norm >= tau))
            fn_rate = float((np.mean(s_real < tau) + w * np.mean(s_synth < tau)) / (1 + w))
            cost = dec["fp_cost"] * fp_rate + dec["fn_cost"] * fn_rate
            table.append({"tau": float(tau), "fp": fp_rate, "fn": fn_rate, "cost": cost})
        feasible = [t for t in table if t["fp"] <= dec["max_false_alarm_rate"]]
        pool = feasible or table
        best = min(pool, key=lambda t: (t["cost"], t["tau"]))
        if not feasible:
            best = min(table, key=lambda t: (t["fp"], t["cost"]))

        # 4) 工艺员最终拍板
        override = dec.get("alarm_threshold")
        tau = float(override) if override is not None else best["tau"]
        source = "工艺员" if override is not None else "模型建议"

        self.cal = CalibrationResult(mean=mean, std=std,
                                    suggested_tau=best["tau"], tau=tau,
                                    tau_source=source, n_real_anom=n_real,
                                    n_synth=len(z_synth), search_table=table)
        return self.cal

    # ------------------------------------------------------------ 推理与回退
    def infer_stream(self, x: np.ndarray) -> tuple[list[str], list[str]]:
        """返回 (决策, 原因)。三态：OK / ALARM / FALLBACK。"""
        if self.cal is None:
            raise RuntimeError("请先 calibrate()")
        dec = self.cfg["工艺员决策"]
        rt = self.cfg["回退与硬规则"]
        tau, margin, k = self.cal.tau, dec["fallback_margin"], dec["debounce_k"]
        rules = rt.get("hard_rules", [])

        decisions, reasons = [], []
        pending = 0
        for row in np.atleast_2d(x):
            # 硬规则优先：置信度不足时先交规则
            hit = None
            for r in rules:
                v = row[int(r["feature"])]
                if (r["op"] == ">" and v > r["value"]) or (r["op"] == "<" and v < r["value"]):
                    hit = r["desc"]
                    break
            s = float(np.linalg.norm((row - self.cal.mean) / np.maximum(self.cal.std, 1e-6)))

            if hit:
                decisions.append("ALARM")
                reasons.append("硬规则:" + hit)
                pending = 0
            elif s >= tau + margin:
                pending += 1
                if pending >= k:
                    decisions.append("ALARM")
                    reasons.append("模型连续k次判定")
                    pending = 0
                else:
                    decisions.append("FALLBACK")
                    reasons.append("防抖未满k次,转人工/规则")
            elif s >= tau - margin:
                decisions.append("FALLBACK")
                reasons.append("置信度灰色带,转人工/规则")
                pending = 0
            else:
                decisions.append("OK")
                reasons.append("正常")
                pending = 0
        return decisions, reasons
