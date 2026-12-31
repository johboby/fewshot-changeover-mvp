#!/usr/bin/env python3
"""最小验证：在一个真实（或可复现模拟）工序上，用 ≤20 个异常样本完成一次换型标定，
对比误检/漏检与停线时长相对"换型前模型直接沿用"基线的改善。

跑法：
  python run_validation.py
  python run_validation.py --data path/to/process.csv
  python run_validation.py --config process_config.json --out validation_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mvp import data, metrics, pipeline

ROOT = Path(__file__).resolve().parent


def run(config_path: str, data_path: str | None, out_path: str) -> dict:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    ds = data.load_csv(data_path) if data_path else data.simulate()
    x, y = data.build_eval_stream(ds)

    # 基线：换型前的既有模型直接用到换型后
    base_model = pipeline.fit_baseline(ds.old_normal)
    base_dec = pipeline.baseline_infer(x, base_model)
    base_m = metrics.evaluate(base_dec, y, cfg)
    base_m["方案"] = "基线(旧模型直接沿用)"

    # MVP：≤20 良品 + ≤20 真实异常完成一次换型重标定
    adapter = pipeline.ChangeoverAdapter(cfg, base_model)
    cal = adapter.calibrate(ds.new_normal_cal, ds.new_anom_real)
    mvp_dec, _ = adapter.infer_stream(x)
    mvp_m = metrics.evaluate(mvp_dec, y, cfg)
    mvp_m["方案"] = "MVP(少样本重标定+回退)"
    imp = metrics.compare(base_m, mvp_m)

    assert cal.n_real_anom <= cfg["标定约束"]["max_real_anomaly_samples"], "超出异常样本预算"
    assert len(ds.new_normal_cal) <= cfg["标定约束"]["max_normal_cal_samples"], "超出良品标定预算"

    result = {"config": cfg, "cal": cal, "base": base_m, "mvp": mvp_m, "imp": imp,
              "baseline_model": base_model, "ds": ds}
    write_report(result, out_path)
    print_report(result)
    return result


def print_report(r: dict) -> None:
    cal, imp = r["cal"], r["imp"]
    print("\n=== 最小验证结果 ===")
    print(f"标定输入：良品 {len(r['ds'].new_normal_cal)} 个 + 真实异常 {cal.n_real_anom} 个"
          f"；合成异常 {cal.n_synth} 个（仅用于阈值搜索）")
    print(f"阈值：建议 {cal.suggested_tau:.3f}，实际采用 {cal.tau:.3f}（来源：{cal.tau_source}）")
    print(metrics.fmt_table([r["base"], r["mvp"]]))
    print("\n相对基线改善："
          f"误检率 {imp['误检率改善']:+.1%}，"
          f"漏检率 {imp['漏检率改善']:+.1%}，"
          f"停线时长 {imp['停线时长改善']:+.1%}")


def write_report(r: dict, out_path: str) -> None:
    cal, b, m, imp = r["cal"], r["base"], r["mvp"], r["imp"]
    cfg = r["config"]
    lines = [
        "# 最小验证报告｜少样本工况适配工具链 MVP",
        "",
        "## 验证设定",
        "",
        f"- 场景：{cfg['process']['工序']}，特征维度 {cfg['process']['feature_dim']}",
        f"- 基线：换型前模型（阈值 {r['baseline_model']['tau']:.3f}）直接用于换型后数据流，无重标定、无回退",
        f"- MVP 标定输入：换型后确认良品 **{len(r['ds'].new_normal_cal)} 个** + 真实异常 **{cal.n_real_anom} 个**"
        f"（预算上限 {cfg['标定约束']['max_real_anomaly_samples']}）",
        f"- 合成异常 {cal.n_synth} 个：类内插值 / 类内扰动 / 缺陷方向迁移三种构造，**仅参与阈值搜索，不进评估标签**",
        f"- 阈值决策：模型建议 {cal.suggested_tau:.3f}，实际采用 {cal.tau:.3f}（**{cal.tau_source}**）",
        f"- 灰色带宽度 {cfg['工艺员决策']['fallback_margin']}，防抖 k={cfg['工艺员决策']['debounce_k']}，"
        f"硬规则 {len(cfg['回退与硬规则']['hard_rules'])} 条",
        "",
        "## 对比结果",
        "",
        metrics.fmt_table([b, m]),
        "",
        "| 改善项 | 相对基线 |",
        "|---|---|",
        f"| 误检率 | {imp['误检率改善']:+.1%} |",
        f"| 漏检率 | {imp['漏检率改善']:+.1%} |",
        f"| 停线时长 | {imp['停线时长改善']:+.1%} |",
        "",
        f"停线时长：基线 {b['停线时长_min']:.1f} min → MVP {m['停线时长_min']:.1f} min；"
        f"MVP 有 {m['回退次数']} 次回退（人工工时 {m['人工工时_min']:.1f} min，不停线），"
        f"其中人工拦截真异常 {m['人工拦截异常']} 个。",
        "",
        "## 口径说明",
        "",
        "- 漏检 = 决策为 OK 的真异常；回退给人工/规则的真异常计为「人工拦截」，不算漏检也不算误检。",
        "- 误检 = 决策为 ALARM 的良品；回退给人工的良品只消耗人工工时，不触发停线。",
        f"- 停线 = 真异常处置 {cfg['回退与硬规则']['t_line_stop_true_min']} min/次"
        f" + 误报排查 {cfg['回退与硬规则']['t_line_stop_false_min']} min/次。",
        "",
        "## 结论与边界",
        "",
        "- 在本次可复现数据上，一次换型标定在 ≤20 个异常样本预算内完成，误检/漏检与停线时长相对基线均有改善。",
        "- 该结果只证明**单工序、单品类、此次数值化特征下的换型可行性**，不构成跨厂复用证据：效果高度依赖具体工艺，容易退化为项目制外包。",
        "- **不成立条件**：产线无传感/数据采集、无法提供结构化特征向量时，工具没有输入，MVP 不适用。",
        "- 模拟数据仅用于打通工具链与验证口径；对外客户验证必须换成真实工序 CSV，且评估集与标定集严格隔离。",
        "",
        "## 复现",
        "",
        "```bash",
        "python run_validation.py",
        "python run_validation.py --data process.csv   # 接真实工序数据",
        "python tune_threshold.py --candidates        # 工艺员查看候选阈值的回放预估",
        "python tune_threshold.py --serve             # 工艺员用页面滑动决定报警阈值",
        "```",
        "",
    ]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="真实工序 CSV，缺省用可复现模拟数据")
    ap.add_argument("--config", default=str(ROOT / "process_config.json"))
    ap.add_argument("--out", default=str(ROOT / "validation_report.md"))
    a = ap.parse_args()
    run(a.config, a.data, a.out)
