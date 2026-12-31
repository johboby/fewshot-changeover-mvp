# 少样本工况适配工具链 MVP

**在线阅读**：[GitHub](https://github.com/johboby/fewshot-changeover-mvp) ｜ [Gitee](https://gitee.com/deepcy/fewshot-changeover-mvp) ｜ [GitCode](https://gitcode.com/a313136031/fewshot-changeover-mvp)
**详细文档**：[docs/index.md](docs/index.md)

![GitHub](https://img.shields.io/badge/GitHub-johboby-181717?logo=github) ![Gitee](https://img.shields.io/badge/Gitee-deepcy-C71D23?logo=gitee) ![GitCode](https://img.shields.io/badge/GitCode-a313136031-0096FF) ![License](https://img.shields.io/badge/License-MIT-green)


> 面向**单一工序、单一品类、月换型 1–3 次的中小加工厂**：异常样本个位数到二十以内、换型后不能停线、没有大样本与稳定工况。

## 这个 MVP 做什么

行业大模型与视觉质检平台服务的是"大客户、大样本、稳定工况"；中小厂换一次型，旧模型就因工况漂移开始误报，而重新采集成百上千异常样本等于停线。本工具链把换型适配压缩成**一次离线标定**：

1. **异常样本构造与合成** —— ≤20 个真实异常，用类内插值、类内扰动、**缺陷方向迁移**（把异常相对良品的偏移叠加到换型后良品基底）扩充；合成样本只用于阈值搜索，绝不进评估标签。
2. **换型后快速重标定** —— 用换型后 ≤20 个确认良品估计新中心/尺度，方差做收缩估计防止小样本塌缩，把特征对齐到旧模型可复用的空间；阈值在工艺员给定范围内按误检/漏检代价网格搜索。
3. **置信度不足自动回退** —— 阈值附近的灰色带、连续 k 次防抖、工艺员硬规则兜底，未达置信度的样本转人工/规则，不擅自报警也不擅自放行。
4. **阈值决策交给工艺员** —— 模型只输出建议阈值 + 回放预估；`process_config.json` 是"何时该报警"的唯一决策入口，配置台可滑动调阈值并写回。

回退的业务价值直接体现在口径里：误报触发的**非必要停线**被降级成**人工复判（不停线）**。

## 快速开始

零外部依赖（仅 numpy + Python 标准库）：

```bash
python run_validation.py                  # 打通最小验证，生成 validation_report.md
python tune_threshold.py --candidates     # 看不同阈值的误检/漏检/停线回放
python tune_threshold.py --serve          # 工艺员决策台 http://127.0.0.1:8765
python run_validation.py --data sample_process.csv  # 用示例 CSV 试数据接入
python run_validation.py --data process.csv         # 接真实工序数据
```

仓库内 `sample_process.csv` 是模拟数据导出的接口示例，只用于演示 CSV 格式与接入路径。

工艺员修改 `process_config.json` 的 `alarm_threshold`（或页面滑动后写回），再跑 `run_validation.py` 即为按其取值重做验证。

## 输入契约（不成立条件在这里）

工具只接受**已落地数采**的结构化特征向量，不做传感与数采建设。若产线没有传感/数据采集、给不出 `feature_0..feature_{d-1}`，**工具没有输入，机会不成立**。

CSV 列：

| 列 | 含义 |
|---|---|
| `feature_0` … `feature_{d-1}` | 数值型，来自现有传感/视觉特征层 |
| `label` | 0=良品，1=异常（标定与评估需要） |
| `phase` | `old`=换型前，`new`=换型后 |

换型后只需 **≤20 个已确认良品 + ≤20 个真实异常**即可完成一次重标定；其余样本留作评估，与标定集严格隔离。

## 目录

```
process_config.json      工艺员决策入口（阈值、灰色带、防抖、硬规则、停线工时口径）
mvp/data.py              数据契约：可复现模拟数据 + 真实 CSV 接入
mvp/pipeline.py          合成 / 重标定 / 三态推理与回退
mvp/metrics.py           误检、漏检、停线时长、人工工时口径
run_validation.py        最小验证：基线 vs MVP
tune_threshold.py        工艺员阈值决策台（CLI + 本地页面）
validation_report.md     一次运行的验证报告
```

## 最小验证与结果

在一条可复现的换型产线流上（换型后均值漂移 + 方差放大 + 缺陷表现变化），用 20 个真实异常 + 20 个确认良品完成标定，与"换型前模型直接沿用"的基线对比：

| 指标 | 基线 | MVP | 改善 |
|---|---|---|---|
| 误检率 | 13.00% | 1.25% | +90.4% |
| 漏检率 | 2.50% | 0.00% | +100% |
| 停线时长 | 1716.0 min | 600.0 min | +65.0% |

MVP 产生 219 次回退（人工工时 328.5 min，**不停线**），其中真异常由人工/规则拦截而非漏放。候选阈值回放能看到真实权衡：阈值 4.00 → 5.00，误检 1.25%→0.38%、停线 600→492 min，但漏检 0%→5%，这正是必须由工艺员而非模型拍板的原因。

完整口径见 `validation_report.md`。

## 边界与风险（别把原型当效果证明）

- **模拟数据只用于打通工具链与验证口径**，不构成客户效果宣称；对外验证必须换真实工序 CSV。
- **跨厂复用差**：对齐参数、缺陷方向、硬规则都绑定具体工艺，效果高度依赖工艺理解，容易退化成项目制外包。产品化方向是把"工艺配置 + 标定流程"标准化，而不是把模型标准化。
- **合成样本有偏**：迁移构造依赖"异常相对良品的偏移在换型后方向不变"这一假设，仅用于阈值搜索，并用 `synth_weight=0.3` 降权；不得用于训练或作为评估标签。
- **部署成本与稳定性**：不新增采集硬件、不要求停线采集、单进程可跑，是对"63% 把部署成本列首要障碍、69% 把稳定性列首要考量"的原型级回应，尚未做长时稳定性验证。

## 接真实工序的下一步

1. 从现有质检/数采系统导出满足上述契约的 CSV，先跑一次 `--data` 验证口径是否成立；
2. 让工艺员用决策台定阈值与硬规则，把"何时报警"的权责落到人；
3. 在一次真实换型中记录**误检/漏检与停线时长相对基线的改善**，这才是机会卡要求的最小验证；
4. 若改善稳定，再考虑把标定流程封装成换型 SOP，而不是扩模型。

## 相关项目

- [roi-takt-simulator-mvp](https://github.com/johboby/roi-takt-simulator-mvp) — 按工位拆解节拍与投入产出，测算自动化 ROI
- [delta-v-diag-mvp](https://github.com/johboby/delta-v-diag-mvp) — GP-UCB 轨迹的 ΔV(t) 符号预警诊断工具
- [product-mvp](https://github.com/johboby/product-mvp) — 产品 MVP 定义、验收文档与构建工具包

## 联系与交流

- **公众号**：揽月界（企业介绍与产品动态）
- **邮箱**：samhoclub@163.com
- **微信**：cy321one
- **博客**：https://johboby.github.io/lanyuejie-blog/
- **问题反馈**：提交 [Issues](https://github.com/johboby/fewshot-changeover-mvp/issues)，或通过邮箱/微信联系
