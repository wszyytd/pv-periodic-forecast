"""Self-contained Chinese report, generated from the same tables as the CSV export."""

from html import escape
from math import isfinite


STYLE = """
*{box-sizing:border-box} body{margin:0;background:#f3f6f8;color:#183443;font:15px/1.65
system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:24px auto;padding:36px 5%;max-width:1100px;background:white}
header{border-top:4px solid #067669;padding-top:18px} h1,h2,p{margin:0}
h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.03em;line-height:1.4;margin:8px 0}
h2{font-size:20px;margin:32px 0 10px} p,footer{color:#536979;font-size:14px}
strong{color:#006e62} section{break-inside:avoid} .scroll{overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;margin:4px 0 9px}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #e1e9ed}
th{color:#466173;font-size:13px;background:#f1f5f7} th:first-child,td:first-child{text-align:left}
.highlight{color:#006556;font-weight:700;background:#e5f6f0}
.meter{min-width:150px} .meter span{display:block;background:#e5eeef;width:100%}
.meter i{background:#0a8277;display:block;height:10px}
footer{margin-top:24px;border-top:1px solid #ccdce2;padding:16px 0}
@media(max-width:650px){main{margin:0;padding:20px 4%}td,th{padding:8px;font-size:13px}}
@media print{body,main{background:white;margin:0;font-size:12px}main{padding:0}
td,th{padding:4px 7px}.scroll{overflow:visible}*{print-color-adjust:exact}}
"""


def fmt(value, spec=",.0f", unit=""):
    return format(value, spec) + unit if isfinite(value) else "—"


def percent(value):
    return fmt(value, ".2f", "%")


def table(headers, rows, highlight=None):
    head = "".join(f"<th>{v}</th>" for v in headers)
    body = []
    for row in rows:
        marker = ' class="highlight"' if row[0] == highlight else ""
        cells = "".join(f"<td>{v}</td>" for v in row)
        body.append(f"<tr{marker}>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def render_report(tables, meta):
    summary = tables["comparison"].set_index("model")
    detail = tables["predictions"]
    ensemble = summary.loc["ensemble"]
    average = summary.loc["member_mean"]
    title = "铁心桥光伏预测误差分析"
    if average.MAE > 0:
        delta = 100 * (ensemble.MAE / average.MAE - 1)
        change = "下降" if delta < 0 else "上升"
        if abs(delta) >= .005:
            title = f"三次预测取平均后，平均绝对误差{change} {percent(abs(delta))}"
    labels = {"ensemble": "三模型集成", "member_mean": "单模型指标均值",
              "seed42": "种子 42", "seed43": "种子 43", "seed44": "种子 44", "yesterday": "前一天同一时刻"}
    rows = []
    for name, label in labels.items():
        r = summary.loc[name]
        rows.append([label, fmt(r.MAE), fmt(r.RMSE), percent(r.MAPE), percent(r.WAPE),
                     fmt(r.R2, ".4f"), fmt(r.bias, "+,.0f")])
    comparison = table(["预测方式", "MAE ↓", "RMSE ↓", "MAPE ↓", "WAPE ↓", "R² ↑", "平均偏差"],
                       rows, "三模型集成")
    horizons = tables["by_horizon"]
    horizons = horizons[horizons.model == "ensemble"]
    scale = max(1., horizons.MAPE.max())
    horizon_rows = []
    for r in horizons.itertuples():
        width = 100 * r.MAPE / scale if isfinite(r.MAPE) else 0
        bar = f'<div class="meter"><span><i style="width:{width:.2f}%"></i></span></div>'
        horizon_rows.append([f"提前 {r.horizon} 小时", r.n, fmt(r.MAE), fmt(r.RMSE),
                             percent(r.MAPE), bar, percent(r.WAPE)])
    by_lead = table(["预测时距", "条数", "MAE", "RMSE", "MAPE", "相对误差对比", "WAPE"], horizon_rows)

    def by_group(key, header, label):
        group = tables["by_" + key].set_index([key, "model"])
        result = []
        for k in group.index.get_level_values(0).unique():
            r, baseline = group.loc[(k, "ensemble")], group.loc[(k, "yesterday")]
            result.append([label(k), int(r.n), fmt(r.MAE), fmt(baseline.MAE), percent(r.MAPE),
                           percent(r.WAPE), fmt(r.bias, "+,.0f")])
        return table([header, "条数", "集成 MAE", "昨日同期 MAE", "MAPE", "WAPE", "平均偏差"], result)

    hour_table = by_group("hour", "目标时刻", lambda h: f"{h:02d}:00")
    bands = {"low": "低于 5%", "medium": "5% 至不足 20%", "high": "20% 及以上"}
    power_table = by_group("power_band", "实测值占训练峰值比例", bands.__getitem__)
    extremes = table(
        ["起报时间", "目标时刻", "实测值", "集成预测", "预测减实测", "绝对百分比误差"],
        [[r.origin.strftime("%Y-%m-%d %H:%M"), r.target_time.strftime("%H:%M"),
          fmt(r.actual), fmt(r.ensemble), fmt(r.error, "+,.0f"), percent(r.ape_pct)]
         for r in tables["largest_errors"].itertuples()],
    )
    note = "快速测试权重，仅用于验证流程。" if meta.get("quick") else ""
    if meta.get("weather_transform") == "provided_minmax":
        note += "气象表使用全时期极值归一化，仅用于对照。"
    start, end = detail.date.min(), detail.date.max()
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>铁心桥 · AMFA 集成回测</title><style>{STYLE}</style></head>
<body><main><header><strong>铁心桥光伏预测　/　AMFA 集成回测</strong>
<h1>{title}</h1><p>{start} 至 {end}　·　{detail.origin.nunique()} 个窗口　·　{len(detail)} 条预测
　·　{detail.target_time.nunique()} 个不同目标时刻</p>
<p>{escape(meta['weather_file'])}　{note}</p></header>
<section><h2>三次训练与集成结果</h2>{comparison}
<p>每条集成预测取三个模型输出的算术平均值。单模型指标均值是三次独立评分的平均值。
平均偏差为预测减实测，负值表示整体低估。R² 衡量拟合程度，不能当作准确率。</p></section>
<section><h2>提前多久预测</h2>{by_lead}
<p>每天在北京时间 12 点和 13 点预测接下来四小时。时距和目标时刻相互关联，提前四小时的目标均在下午 4 点或 5 点。</p></section>
<section><h2>一天中哪个时段误差较大</h2>{hour_table}
<p>昨日同期采用前一天相同时刻的实测值。两个起报窗口对同一时刻的预测分别计分。</p></section>
<section><h2>按实测功率分组</h2>{power_table}
<p>铁心桥训练期峰值为 {fmt(meta['pv_scale'][-1])}，沿用原表单位。分组仅用于事后分析。低功率时，较小的绝对偏差也可能对应较高的百分比误差。</p></section>
<section><h2>绝对误差最大的十条预测</h2>{extremes}</section>
<footer>MAE 为平均绝对误差，RMSE 为均方根误差。MAPE 为平均绝对百分比误差，
只计实测值为正的 {int(ensemble.MAPE_N)} 条预测。WAPE 为绝对误差总和除以实测值绝对值总和。
分母为零时显示“—”。本结果来自原测试期，仍需用独立时段检验。</footer></main></body></html>"""
