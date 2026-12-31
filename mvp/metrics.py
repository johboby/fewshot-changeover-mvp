"""验证口径：误检率、漏检率、停线时长、人工工时。

停线时长是中小厂"不能停线"的核心指标，定义：
  ALARM + 真异常       → 必要停线 t_line_stop_true_min
  ALARM + 良品（误检） → 非必要停线 t_line_stop_false_min（排查耗时更长）
  FALLBACK + 真异常    → 人工复判后必要停线 t_line_stop_true_min
  FALLBACK + 良品      → 仅人工工时 t_manual_min，不停线
回退机制的价值就是把"误检导致的停线"降级为"人工复判不停线"。
"""
from __future__ import annotations

import numpy as np


def evaluate(decisions: list[str], labels: np.ndarray, config: dict) -> dict:
    rt = config["回退与硬规则"]
    d = np.array(decisions)
    y = np.asarray(labels, dtype=int)

    alarm = d == "ALARM"
    fallback = d == "FALLBACK"
    ok = d == "OK"

    tp = int(np.sum(alarm & (y == 1)))
    fp = int(np.sum(alarm & (y == 0)))
    fn = int(np.sum(ok & (y == 1)))              # 真正放过的异常才算漏检
    caught_human = int(np.sum(fallback & (y == 1)))
    n_anom = int(np.sum(y == 1))
    n_norm = int(np.sum(y == 0))

    t_true = rt["t_line_stop_true_min"]
    t_false = rt["t_line_stop_false_min"]
    t_manual = rt["t_manual_min"]

    line_stop = tp * t_true + fp * t_false + caught_human * t_true
    manual_min = int(np.sum(fallback)) * t_manual

    return {
        "误检数": fp,
        "误检率": fp / max(n_norm, 1),
        "漏检数": fn,
        "漏检率": fn / max(n_anom, 1),
        "人工拦截异常": caught_human,
        "回退次数": int(np.sum(fallback)),
        "报警次数": int(np.sum(alarm)),
        "停线时长_min": line_stop,
        "人工工时_min": manual_min,
        "样本数": len(y),
        "异常数": n_anom,
        "良品数": n_norm,
    }


def compare(base: dict, mvp: dict) -> dict:
    """相对基线改善（正数=改善）。"""
    def imp(key: str) -> float:
        b = base[key]
        return (b - mvp[key]) / b if b else 0.0
    return {
        "误检率改善": imp("误检率"),
        "漏检率改善": imp("漏检率"),
        "停线时长改善": imp("停线时长_min"),
    }


def fmt_table(rows: list[dict]) -> str:
    keys = ["误检率", "漏检率", "误检数", "漏检数", "回退次数", "停线时长_min", "人工工时_min"]
    head = "| 指标 | " + " | ".join(r["方案"] for r in rows) + " |"
    sep = "|---|" + "---|" * len(rows)
    lines = [head, sep]
    for k in keys:
        cells = []
        for r in rows:
            v = r[k]
            cells.append(f"{v:.3%}" if k.endswith("率") else (f"{v:.1f}" if isinstance(v, float) else str(v)))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
