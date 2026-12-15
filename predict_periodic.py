"""用已训练的 AMFA 和 dynamic 权重回测，或从单个北京时间预测未来四小时。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pv_pipeline_periodic import (
    DEFAULT_PV, DEFAULT_WEATHER, NORMALIZED_WEATHER, HORIZON, TARGET_NODE,
    WEATHER_COLUMNS, create_model, history_timestamps, make_dataset, read_inputs,
    save_evaluation, select_device, transform_inputs, validate_observations,
)


GFS_FILE = Path("2024-2025铁心桥气象_GFS.xlsx")
GFS_HEADERS = ["北京时间", "2米相对湿度 (%)", "换算蒸散量 (mm)", "直接辐照度 (W/m²)", "紫外线指数"]


def select_weather(meta, override):
    if override is not None:
        return override
    # Only known filenames are resolved automatically. Old GFS runs had no weather_file.
    for path in (DEFAULT_WEATHER, NORMALIZED_WEATHER, GFS_FILE):
        if meta.get("weather_file", GFS_FILE.name) == path.name:
            return path
    raise ValueError("请用 --weather 指定与训练时单位及预处理一致的气象表")


def check_schema(meta, nodes, headers, weather_path):
    if nodes != meta["nodes"] or meta["target"] != TARGET_NODE or meta["weather_columns"] != WEATHER_COLUMNS:
        raise ValueError("站点顺序、预测目标或气象字段与训练时不一致")
    if headers != meta.get("weather_headers", GFS_HEADERS):
        raise ValueError("气象表列名或单位与训练时不一致。旧 GFS 权重不能直接用于新气象表，请重新训练")
    pre_scaled = meta.get("weather_transform", "train_standard") == "provided_minmax"
    if pre_scaled != (weather_path.name == NORMALIZED_WEATHER.name):
        raise ValueError("原始气象表与归一化表的权重不能混用，请使用对应的训练结果")


def load_model(folder, tag, device):
    config = json.loads((folder / f"{tag}_best.json").read_text(encoding="utf-8"))
    state = torch.load(folder / f"{tag}_best.pt", map_location="cpu", weights_only=True)
    model = create_model(state["adjacency"], config)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_models(folder, device):
    return {tag: load_model(folder, tag, device) for tag in ("AMFA", "dynamic")}


def prepare_test(data, meta):
    split = meta["splits"]["test"]
    data = data.loc[meta["splits"]["train"]["start"]:split["end"]]
    validate_observations(data, meta["nodes"], meta.get("weather_transform") == "provided_minmax")
    targets = data.loc[split["start"]:split["end"]].index
    test, times = make_dataset(*transform_inputs(data, meta), targets, "测试集")
    if len(test) != split["windows"]:
        raise ValueError("回测窗口数与训练记录不符，请检查两张输入表的时间范围")
    return test, times


def forecast_at(data, meta, models, origin, device):
    if origin.tzinfo is not None or origin != origin.floor("h") or origin.hour not in (12, 13):
        raise ValueError("--origin 请填写北京时间 12:00 或 13:00，不带时区")
    start = origin + pd.Timedelta(hours=1)
    history = history_timestamps(start)
    missing = history.difference(data.index)
    if len(missing):
        raise ValueError(f"缺少 {len(missing)} 个历史时刻，首个为 {missing[0]}")
    # Select only observations available at issue time. Future labels are optional.
    observed = data.loc[history]
    validate_observations(observed, meta["nodes"], meta.get("weather_transform") == "provided_minmax")
    frames = transform_inputs(observed, meta)
    inputs = [torch.tensor(frame.to_numpy(), dtype=torch.float32, device=device)[None] for frame in frames]
    result = pd.DataFrame({"target_time": pd.date_range(start, periods=HORIZON, freq="h")})
    result["origin"] = origin
    result["horizon"] = np.arange(1, HORIZON + 1)
    with torch.inference_mode():
        for tag, model in models.items():
            values = model(*inputs)[0].cpu().numpy() * meta["pv_scale"][-1]
            result[tag] = np.maximum(values, 0)
    return result


def predict(args):
    device = select_device(args.device)
    meta = json.loads((args.run / "preprocess.json").read_text(encoding="utf-8"))
    weather = select_weather(meta, args.weather)
    data, nodes, headers = read_inputs(args.pv, weather)
    check_schema(meta, nodes, headers, weather)
    models = load_models(args.run, device)
    output = args.output or args.run / f"inference-{datetime.now():%Y%m%d-%H%M%S}"
    if output.is_dir() and any(output.iterdir()):
        raise ValueError(f"输出目录非空，请指定新目录：{output}")
    print(f"Device: {device}. Weather: {weather.name}.")
    if meta.get("quick"):
        print("注意：正在使用快速测试权重，不能作为正式评估结果。")
    if args.origin:
        result = forecast_at(data, meta, models, pd.Timestamp(args.origin), device)
        output.mkdir(exist_ok=True, parents=True)
        result.to_csv(output / "forecast.csv", index=False)
    else:
        test, times = prepare_test(data, meta)
        output.mkdir(exist_ok=True, parents=True)
        result = pd.DataFrame([
            save_evaluation(model, test, times, meta["pv_scale"][-1], tag, output, device)
            for tag, model in models.items()
        ])
        result.to_csv(output / "comparison.csv", index=False)
    print(result.to_string(index=False))
    print(f"Results: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="训练结果目录，含 preprocess.json 和两套最优权重")
    parser.add_argument("--origin", help="例如 '2025-02-19 13:00'；省略时回测整个测试集")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pv", type=Path, default=DEFAULT_PV)
    parser.add_argument("--weather", type=Path, help="默认自动选择训练时使用的表")
    parser.add_argument("--output", type=Path, help="空结果目录，默认在训练目录下新建推理子目录")
    try:
        predict(parser.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(1, f"推理失败：{error}\n")


if __name__ == "__main__":
    main()
