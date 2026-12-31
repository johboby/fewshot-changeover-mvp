"""少样本工况适配工具链 MVP。

模块边界：
  data.py      —— 数据契约（模拟数据 / 真实 CSV 接入）
  pipeline.py  —— 合成、重标定、推理与回退
  metrics.py   —— 误检/漏检/停线时长口径
"""
from . import data, pipeline, metrics

__all__ = ["data", "pipeline", "metrics"]
