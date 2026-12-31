#!/usr/bin/env python3
"""工艺员阈值决策台：'何时该报警'由客户工艺员拍板，模型只做回放预估。

  python tune_threshold.py --candidates          候选阈值的误检/漏检/停线回放
  python tune_threshold.py --threshold 4.2       指定阈值的回放预估
  python tune_threshold.py --serve               本地页面滑动调阈值并写回配置
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mvp import data, metrics, pipeline

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "process_config.json"


def build(data_path: str | None = None):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    ds = data.load_csv(data_path) if data_path else data.simulate()
    x, y = data.build_eval_stream(ds)
    base_model = pipeline.fit_baseline(ds.old_normal)
    adapter = pipeline.ChangeoverAdapter(cfg, base_model)
    cal = adapter.calibrate(ds.new_normal_cal, ds.new_anom_real)
    return cfg, ds, x, y, adapter, cal


def replay(adapter, cfg, x, y, tau: float) -> dict:
    adapter.cal.tau = float(tau)
    adapter.cal.tau_source = "工艺员"
    dec, _ = adapter.infer_stream(x)
    r = metrics.evaluate(dec, y, cfg)
    r["阈值"] = float(tau)
    return r


def show_row(r: dict) -> str:
    return (f"阈值 {r['阈值']:.2f} | 误检率 {r['误检率']:.2%} | 漏检率 {r['漏检率']:.2%} "
            f"| 停线 {r['停线时长_min']:.1f} min | 回退 {r['回退次数']} 次 "
            f"| 人工工时 {r['人工工时_min']:.1f} min")


# ------------------------------------------------------------------ 极简页面
PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>报警阈值决策台｜工艺员</title>
<style>
body{font-family:system-ui,"WenQuanYi Micro Hei",sans-serif;max-width:820px;margin:40px auto;padding:0 20px;color:#1b2430}
h1{font-size:22px} .hint{color:#5b6878;font-size:14px;line-height:1.7}
.card{border:1px solid #e3e8ee;border-radius:12px;padding:20px;margin:18px 0}
input[type=range]{width:100%} .big{font-size:30px;font-weight:600}
table{border-collapse:collapse;width:100%;margin-top:14px} td,th{border-bottom:1px solid #eef1f5;padding:9px;text-align:left}
button{background:#1668dc;color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer;font-size:14px}
#msg{color:#1668dc;font-size:14px;margin-left:10px}
</style></head><body>
<h1>报警阈值决策台</h1>
<p class="hint">模型只给建议值与回放预估，<b>何时报警由工艺员决定</b>。拖动滑块查看该阈值在换型后产线流上的误检、漏检与停线时长；满意后写回配置，验证脚本会按你的取值重跑。</p>
<div class="card">
  <div>报警阈值 <span class="big" id="tv">--</span> <span class="hint">（模型建议 __SUG__）</span></div>
  <input type="range" id="tau" min="__LO__" max="__HI__" step="0.05" value="__CUR__">
  <table><tr><th>指标</th><th>该阈值下的回放预估</th></tr>
  <tr><td>误检率</td><td id="fp">--</td></tr>
  <tr><td>漏检率</td><td id="fn">--</td></tr>
  <tr><td>停线时长</td><td id="stop">--</td></tr>
  <tr><td>回退次数 / 人工工时</td><td id="fb">--</td></tr></table>
</div>
<button onclick="apply()">写回 process_config.json</button><span id="msg"></span>
<script>
const $=id=>document.getElementById(id);
async function refresh(){const t=$('tau').value;$('tv').textContent=(+t).toFixed(2);
 const r=await fetch('/api?tau='+t).then(x=>x.json());
 $('fp').textContent=(r['误检率']*100).toFixed(2)+'% ('+r['误检数']+' 次)';
 $('fn').textContent=(r['漏检率']*100).toFixed(2)+'% ('+r['漏检数']+' 次)';
 $('stop').textContent=r['停线时长_min'].toFixed(1)+' min';
 $('fb').textContent=r['回退次数']+' 次 / '+r['人工工时_min'].toFixed(1)+' min';}
async function apply(){const t=$('tau').value;
 const r=await fetch('/apply?tau='+t).then(x=>x.json());$('msg').textContent=r.msg;}
$('tau').addEventListener('input',refresh);refresh();
</script></body></html>"""


def serve(ctx) -> None:
    cfg, _, x, y, adapter, cal = ctx
    lo, hi = cfg["工艺员决策"]["alarm_threshold_range"]
    cur = cal.tau
    page = (PAGE.replace("__SUG__", f"{cal.suggested_tau:.2f}")
                .replace("__LO__", str(lo)).replace("__HI__", str(hi))
                .replace("__CUR__", str(cur)))
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: str, ctype: str = "text/html; charset=utf-8"):
            b = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self._send(page)
            if u.path == "/api":
                with lock:
                    r = replay(adapter, cfg, x, y, float(q.get("tau", [cur])[0]))
                return self._send(json.dumps(r, ensure_ascii=False), "application/json")
            if u.path == "/apply":
                tau = float(q.get("tau", [cur])[0])
                with lock:
                    c = json.loads(CONFIG.read_text(encoding="utf-8"))
                    c["工艺员决策"]["alarm_threshold"] = tau
                    CONFIG.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
                return self._send(json.dumps({"msg": f"已写回阈值 {tau:.2f}，可重跑 run_validation.py"},
                                            ensure_ascii=False), "application/json")
            self._send("not found")

    print("工艺员决策台：http://127.0.0.1:8765  （Ctrl+C 退出）")
    HTTPServer(("127.0.0.1", 8765), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()
    ctx = build(a.data)
    cfg, _, x, y, adapter, cal = ctx
    print(f"模型建议阈值 {cal.suggested_tau:.2f}；工艺员当前取值 {cal.tau:.2f}（{cal.tau_source}）")
    if a.serve:
        return serve(ctx)
    if a.threshold is not None:
        print(show_row(replay(adapter, cfg, x, y, a.threshold)))
        return
    if a.candidates or True:
        cand = sorted({round(cal.suggested_tau + d, 2)
                       for d in (-1.0, -0.5, 0.0, 0.5, 1.0)} |
                      {round(cal.tau, 2)})
        for t in cand:
            if cfg["工艺员决策"]["alarm_threshold_range"][0] <= t <= cfg["工艺员决策"]["alarm_threshold_range"][1]:
                print(show_row(replay(adapter, cfg, x, y, t)))


if __name__ == "__main__":
    main()
