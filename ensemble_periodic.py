"""Equal-weight AMFA inference and held-out error analysis for train_cuda.sh runs."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ensemble_report import render_report
from predict_periodic import check_schema, forecast_at, load_model, prepare_test, select_weather
from pv_pipeline_periodic import (
    DEFAULT_PV, HORIZON, RECENT_STEPS, metrics, read_inputs, select_device, write_json,
)


SEEDS = (42, 43, 44)
MEMBERS = [f"seed{s}" for s in SEEDS]
PREDICTORS = [*MEMBERS, "ensemble", "yesterday"]


def read_metadata(root):
    """All members must use the same feature order, fitted transforms and test split."""
    reference = None
    for seed, name in zip(SEEDS, MEMBERS):
        path = root / name / "preprocess.json"
        if not path.is_file():
            raise ValueError(f"缺少 {path}，请指定包含 seed42、seed43、seed44 的实验根目录")
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.pop("seed", None) != seed:
            raise ValueError(f"{name} 目录与保存的随机种子不符")
        if reference is None:
            reference = current
        elif current != reference:
            keys = sorted(k for k in current.keys() | reference.keys() if current.get(k) != reference.get(k))
            raise ValueError(f"{name} 与 seed42 的预处理或实验设置不同：{', '.join(keys)}")
    return reference


def combine(frame):
    """Average the three nonnegative predictions before scoring, never the metrics."""
    values = frame[MEMBERS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("预测结果有缺失、负数或无穷值，已停止集成")
    return frame.assign(ensemble=values.mean(axis=1))


@torch.inference_mode()
def backtest(data, meta, models, device):
    test, times = prepare_test(data, meta)
    x, weather, labels = test.tensors
    inputs = x.to(device), weather.to(device)
    scale = meta["pv_scale"][-1]
    origin = times.repeat(HORIZON)
    horizon = np.tile(np.arange(1, HORIZON + 1), len(times))
    # The day-lag block contains yesterday's value at each of the four target hours.
    yesterday = x[:, RECENT_STEPS:RECENT_STEPS + HORIZON, -1]
    frame = pd.DataFrame({
        "origin": origin, "target_time": origin + pd.to_timedelta(horizon, unit="h"),
        "horizon": horizon, "actual": (labels.numpy() * scale).ravel(),
        "yesterday": (yesterday.numpy() * scale).ravel(),
    })
    for name, model in models.items():
        values = model(*inputs).cpu().numpy() * scale
        if values.shape != tuple(labels.shape):
            raise ValueError(f"{name} 的输出形状与测试窗口不符")
        frame[name] = np.maximum(values.ravel(), 0)
    return combine(frame)


def score(frame, column):
    actual = frame["actual"].to_numpy(dtype=float)
    predicted = frame[column].to_numpy(dtype=float)
    error = predicted - actual
    total = np.abs(actual).sum()
    return dict(n=len(frame), **metrics(actual, predicted), bias=error.mean(),
                WAPE=100 * np.abs(error).sum() / total if total else np.nan)


def analyze(frame, train_peak):
    if train_peak <= 0 or not np.isfinite(train_peak):
        raise ValueError("训练期功率峰值无效")
    detail = frame.copy()
    detail["error"] = detail.ensemble - detail.actual
    detail["abs_error"] = detail.error.abs()
    detail["ape_pct"] = 100 * detail.abs_error / detail.actual.where(detail.actual > 0)
    detail["hour"] = detail.target_time.dt.hour
    detail["date"] = detail.target_time.dt.strftime("%Y-%m-%d")
    detail["power_band"] = pd.cut(
        detail.actual / train_peak, [0, .05, .20, np.inf], right=False,
        labels=["low", "medium", "high"],
    )
    overall = pd.DataFrame([dict(model=name, **score(detail, name)) for name in PREDICTORS])
    summary = overall.set_index("model")
    # Counts are the same for each member. This row is for comparison only.
    summary.loc["member_mean"] = summary.loc[MEMBERS].mean()
    summary = summary.astype({"n": int, "MAPE_N": int})
    tables = {"comparison": summary.reset_index(), "predictions": detail}
    for key in ("horizon", "hour", "power_band", "date"):
        tables["by_" + key] = pd.DataFrame([
            {key: value, "model": name, **score(group, name)}
            for value, group in detail.groupby(key, observed=True, sort=True)
            for name in ("ensemble", "yesterday")
        ])
    tables["largest_errors"] = detail.nlargest(10, "abs_error")
    return tables


def run(args):
    meta = read_metadata(args.run)
    device = select_device(args.device)
    weather = select_weather(meta, args.weather)
    data, nodes, headers = read_inputs(args.pv, weather)
    check_schema(meta, nodes, headers, weather)
    models = {name: load_model(args.run / name, "AMFA", device) for name in MEMBERS}
    output = args.output or args.run / f"ensemble-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"输出目录非空，请指定新目录：{output}")
    print(f"Device: {device}. AMFA: {', '.join(MEMBERS)}. Weather: {weather.name}.")
    if meta.get("quick"):
        print("快速测试权重，仅用于验证流程。")
    if meta.get("weather_transform") == "provided_minmax":
        print("气象表使用全时期极值归一化，仅用于对照。")

    if args.origin:
        forecast = forecast_at(data, meta, models, pd.Timestamp(args.origin), device)
        tables = {"forecast": combine(forecast)}
        print(tables["forecast"].to_string(index=False))
    else:
        frame = backtest(data, meta, models, device)
        tables = analyze(frame, meta["pv_scale"][-1])
        print(tables["comparison"].round(5).to_string(index=False))
        print("按预测时距统计集成误差")
        horizons = tables["by_horizon"]
        print(horizons[horizons.model == "ensemble"].round(5).to_string(index=False))

    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_json(output / "run.json", dict(
        run=args.run.name, origin=args.origin, device=str(device), pv=args.pv.name,
        weather=weather.name, weights={k: 1 / len(models) for k in models}, preprocessing=meta,
    ))
    if not args.origin:
        report = output / "report.html"
        report.write_text(render_report(tables, meta), encoding="utf-8")
        print(f"Report: {report.resolve()}")
    print(f"Results: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="包含 seed42、seed43、seed44 的实验根目录")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pv", type=Path, default=DEFAULT_PV)
    parser.add_argument("--weather", type=Path, help="默认选择训练时使用的气象表")
    parser.add_argument("--origin", help="北京时间，如 '2025-02-19 13:00'。省略时回测测试集")
    parser.add_argument("--output", type=Path, help="空输出目录，默认在实验目录中创建带时间戳的新目录")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(1, f"集成失败：{error}\n")


if __name__ == "__main__":
    main()
