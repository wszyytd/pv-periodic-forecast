"""Fit the multi-period W-DSTGNN for 1–4 hour Tiexinqiao PV forecasts."""

import argparse
from datetime import datetime
import json
import os
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
from matplotlib import pyplot as plt


TARGET_NODE = "铁心桥"
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PV = DATA_DIR / "2024-2025南京绕城高速各站点数据求和.xlsx"
DEFAULT_WEATHER = DATA_DIR / "2024-2025气象.xlsx"
NORMALIZED_WEATHER = DATA_DIR / "2024-2025气象（归一化后）.xlsx"
WEATHER_COLUMNS = ["RH", "E", "D", "UV"]
DAYLIGHT_HOURS = range(7, 18)
RECENT_STEPS = 6
HORIZON = 4
HISTORY_STEPS = RECENT_STEPS + 3 * HORIZON
SPLITS = (
    ("train", "2024-03-16", "2024-12-12"),
    ("validation", "2024-12-13", "2025-01-15"),
    ("test", "2025-01-16", "2025-02-19"),
)
BASE_CONFIG = dict(hidden=24, dropout=0.0, lr=0.001, batch_size=32, weight_decay=0.01)
PARAMETERS = dict(
    hidden=[16, 24, 32],
    dropout=[0.0, 0.1],
    lr=[0.0003, 0.001],
    batch_size=[16, 32],
    weight_decay=[0.001, 0.01],
)


def history_timestamps(first_target):
    """Get the recent, daily, weekly, and calendar-month blocks in model order."""
    hour = pd.Timedelta(hours=1)
    return pd.date_range(first_target - RECENT_STEPS * hour, periods=RECENT_STEPS, freq="h").append([
        pd.date_range(first_target - pd.Timedelta(days=1), periods=HORIZON, freq="h"),
        pd.date_range(first_target - pd.Timedelta(days=7), periods=HORIZON, freq="h"),
        pd.date_range(first_target - pd.DateOffset(months=1), periods=HORIZON, freq="h"),
    ])


def window_times(available, targets):
    """Allow prior observed history while keeping every label within its own split."""
    for day in targets.normalize().unique():
        for hour in range(DAYLIGHT_HOURS.start + RECENT_STEPS, DAYLIGHT_HOURS.stop - HORIZON + 1):
            start = day + pd.Timedelta(hours=hour)
            future = pd.date_range(start, periods=HORIZON, freq="h")
            history = history_timestamps(start)
            if future.isin(targets).all() and history.isin(available).all():
                yield history, future


def read_hourly_sheet(source, sheet, hours, name, filename):
    frame = pd.read_excel(source, sheet_name=sheet, usecols=range(len(hours) + 1))
    days = pd.to_datetime(frame.iloc[:, 0], errors="raise").dt.normalize()
    if days.isna().any():
        raise ValueError(f"{filename} / {sheet} 含空日期")
    timestamps = np.repeat(days.to_numpy(), len(hours))
    timestamps += pd.to_timedelta(np.tile(hours, len(days)), unit="h").to_numpy()
    values = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    result = pd.Series(values.reshape(-1), index=timestamps, name=name).sort_index()
    if not result.index.is_unique:
        raise ValueError(f"{filename} / {sheet} 含重复时间")
    return result


def read_inputs(pv_path, weather_path, target_path=None):
    with pd.ExcelFile(pv_path) as workbook:
        names = workbook.sheet_names
        if len(names) != 9 or TARGET_NODE not in names:
            raise ValueError(f"{pv_path.name} 应有 9 张站点工作表，其中一张为「{TARGET_NODE}」")
        nodes = [name for name in names if name != TARGET_NODE] + [TARGET_NODE]
        pv = pd.concat([
            read_hourly_sheet(workbook, node, range(24), node, pv_path.name) for node in nodes
        ], axis=1)
    weather = pd.read_excel(weather_path, usecols=range(5), na_values=["*"])
    headers = list(map(str, weather.columns))
    weather.columns = ["time", *WEATHER_COLUMNS]
    weather["time"] = pd.to_datetime(weather["time"], errors="raise")
    if weather["time"].isna().any() or weather["time"].duplicated().any():
        raise ValueError("气象表含空时间或重复时间")
    weather = weather.set_index("time").apply(pd.to_numeric, errors="raise")
    data = pv.join(weather, how="inner")
    if target_path is not None:
        target = read_hourly_sheet(target_path, 0, DAYLIGHT_HOURS, "label", target_path.name)
        data = data.join(target, how="inner")
    data = data.sort_index()
    data = data[data.index.hour.isin(DAYLIGHT_HOURS)]
    return data, nodes, headers


def validate_observations(data, nodes, normalized):
    if data.empty:
        raise ValueError("输入表在实验时段内没有匹配的白天整点数据")
    power = data[nodes].to_numpy()
    if not np.isfinite(power).all() or (power < 0).any():
        raise ValueError("对齐后的光伏功率包含缺失、非有限数值或负值")
    if "label" in data and not np.allclose(data[TARGET_NODE], data["label"]):
        raise ValueError("铁心桥校验表与多站光伏表的铁心桥序列不一致")
    weather = data[WEATHER_COLUMNS]
    if np.isinf(weather.to_numpy()).any():
        raise ValueError("气象表存在无穷值")
    if normalized and ((weather < 0) | (weather > 1)).any().any():
        raise ValueError("归一化表中的气象值应在 [0, 1] 之间")


def transform_inputs(data, meta):
    """Apply the fitted training statistics, including when only history is available."""
    normalized = data[meta["nodes"]] / np.asarray(meta["pv_scale"])
    weather = data[WEATHER_COLUMNS].fillna(meta["weather_median"]).to_numpy(dtype=float)
    weather = (weather - np.asarray(meta["weather_mean"])) / np.asarray(meta["weather_std"])
    angles = 2 * np.pi * data.index.hour.to_numpy() / 24
    features = np.column_stack([weather, np.sin(angles), np.cos(angles)])
    return normalized, pd.DataFrame(features, index=data.index)


def make_dataset(normalized, weather_features, targets, label):
    power_windows, weather_windows, labels, times = [], [], [], []
    for history, future in window_times(normalized.index, targets):
        power_windows.append(normalized.loc[history].to_numpy())
        weather_windows.append(weather_features.loc[history].to_numpy())
        labels.append(normalized.loc[future, TARGET_NODE].to_numpy())
        times.append(future[0] - pd.Timedelta(hours=1))
    if not times:
        raise ValueError(f"{label} 没有完整的 18 点历史和 4 点目标窗口")
    dataset = TensorDataset(*[
        torch.tensor(np.stack(values), dtype=torch.float32)
        for values in (power_windows, weather_windows, labels)
    ])
    return dataset, pd.DatetimeIndex(times)


def prepare(pv_path, weather_path, target_path=None):
    data, nodes, headers = read_inputs(pv_path, weather_path, target_path)
    data = data.loc[SPLITS[0][1]:SPLITS[-1][2]]
    pre_scaled = weather_path.name == NORMALIZED_WEATHER.name
    validate_observations(data, nodes, pre_scaled)

    parts = [data.loc[start:end] for _, start, end in SPLITS]
    train = parts[0]
    if train.empty:
        raise ValueError("训练时段内没有对齐后的观测")
    scale = train[nodes].max()
    if (scale <= 0).any():
        raise ValueError("每个站点在训练时段内都需要至少一个正功率值")
    train_weather = train[WEATHER_COLUMNS]
    median = train_weather.median()
    if median.isna().any():
        raise ValueError("训练集中至少一项气象变量全为空")
    if pre_scaled:
        # The supplied comparison file already uses full-period min/max.
        mean, std = np.zeros(len(WEATHER_COLUMNS)), np.ones(len(WEATHER_COLUMNS))
    else:
        scaler = StandardScaler().fit(train_weather.fillna(median))
        mean, std = scaler.mean_, scaler.scale_
    meta = dict(
        nodes=nodes, target=TARGET_NODE, pv_scale=scale.tolist(),
        timezone="Asia/Shanghai", weather_columns=WEATHER_COLUMNS,
        recent_hours=RECENT_STEPS, forecast_hours=HORIZON,
        lag_blocks=["recent", "day", "week", "calendar_month"],
        weather_file=weather_path.name, weather_headers=headers,
        weather_transform="provided_minmax" if pre_scaled else "train_standard",
        weather_missing=data[WEATHER_COLUMNS].isna().sum().to_dict(),
        weather_median=median.to_dict(), weather_mean=mean.tolist(), weather_std=std.tolist(),
    )
    normalized, weather_features = transform_inputs(data, meta)

    # Fit the static graph to training residuals after subtracting each hour's mean.
    residual = normalized.loc[train.index]
    residual = residual - residual.groupby(residual.index.hour).transform("mean")
    adjacency = np.maximum(np.nan_to_num(residual.corr().to_numpy(), nan=0.0), 0)
    np.fill_diagonal(adjacency, 1.0)
    adjacency /= adjacency.sum(axis=1, keepdims=True)

    datasets, origins = [], []
    for (name, start, end), part in zip(SPLITS, parts):
        dataset, times = make_dataset(normalized, weather_features, part.index, f"{name}（{start} 至 {end}）")
        datasets.append(dataset)
        origins.append(times)
    meta["splits"] = {name: dict(start=start, end=end, windows=len(dataset))
                      for (name, start, end), dataset in zip(SPLITS, datasets)}
    return datasets, origins, torch.tensor(adjacency, dtype=torch.float32), meta


class WDSTGNN(nn.Module):
    def __init__(self, adjacency, hidden, dropout, mode="dynamic", attention=False):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.mode = mode
        self.weather_attention = None
        if attention:
            self.weather_attention = nn.Sequential(
                nn.Linear(HISTORY_STEPS * 5, 16), nn.ReLU(), nn.Linear(16, 4),
            )
            nn.init.zeros_(self.weather_attention[-1].weight)
            nn.init.zeros_(self.weather_attention[-1].bias)
        self.weather = nn.Sequential(nn.Linear(HISTORY_STEPS * 6, hidden), nn.ReLU())
        self.node = nn.Linear(HISTORY_STEPS, hidden)
        self.query = nn.Linear(2 * hidden, 16)
        self.key = nn.Linear(2 * hidden, 16)
        self.gate = nn.Linear(hidden + 1, 1)
        self.embed = nn.Linear(1, hidden)
        self.graph = nn.Linear(hidden, hidden)
        self.recent_convs = nn.ModuleList([
            nn.Conv1d(hidden, hidden, 3, dilation=dilation) for dilation in (1, 2)
        ])
        self.period = nn.ModuleList([
            nn.Sequential(nn.Linear(HORIZON * hidden, hidden), nn.ReLU())
            for _ in range(3)
        ])
        self.head = nn.Sequential(
            nn.Linear(6 * hidden, 48), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, HORIZON),
        )

    def forward(self, x, m, explain=False):
        batch, _, nodes = x.shape
        if self.weather_attention is None:
            weights = x.new_full((batch, 4), 0.25)
        else:
            condition = torch.cat([m[:, :, :4].reshape(batch, -1), x[:, :, -1]], dim=1)
            weights = self.weather_attention(condition).softmax(dim=-1)
            m = torch.cat([4 * m[:, :, :4] * weights[:, None, :], m[:, :, 4:]], dim=-1)
        weather = self.weather(m.reshape(batch, -1))
        nodes_encoded = self.node(x.transpose(1, 2))
        combined = torch.cat([nodes_encoded, weather[:, None, :].expand(-1, nodes, -1)], dim=-1)
        dynamic = ((self.query(combined) @ self.key(combined).transpose(-1, -2)) / 4).softmax(dim=-1)
        ramp = x[:, :RECENT_STEPS, :].diff(dim=1).abs().mean((1, 2))[:, None]
        alpha = self.gate(torch.cat([weather, ramp], dim=1)).sigmoid()
        graph = alpha[:, :, None] * dynamic + (1 - alpha[:, :, None]) * self.adjacency
        if self.mode == "static":
            graph = self.adjacency.expand(batch, -1, -1)
        elif self.mode == "multi":
            graph = torch.ones_like(graph) / nodes
        elif self.mode == "single":
            graph = torch.eye(nodes, device=x.device, dtype=x.dtype).expand(batch, -1, -1)

        features = self.embed(x.unsqueeze(-1))
        if self.mode != "single":
            messages = torch.einsum("bij,btjd->btid", graph, features)
            features = features + self.graph(messages).relu()
        target = features[:, :, -1, :]
        recent = target[:, :RECENT_STEPS, :].transpose(1, 2)
        encoded = [conv(recent).relu()[:, :, -1] for conv in self.recent_convs]
        for i, layer in enumerate(self.period):
            start = RECENT_STEPS + i * HORIZON
            encoded.append(layer(target[:, start:start + HORIZON, :].reshape(batch, -1)))
        forecast = self.head(torch.cat([*encoded, weather], dim=1))
        return (forecast, weights, graph, alpha) if explain else forecast


def create_model(adjacency, config):
    return WDSTGNN(adjacency, config["hidden"], config["dropout"], config["mode"], config["attention"])


def train_one(train, validation, adjacency, config, device, epochs, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = create_model(adjacency, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    criterion = nn.MSELoss()
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    vx, vm, vy = (value.to(device) for value in validation.tensors)
    best_loss, best_epoch, state = float("inf"), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, m, y in loader:
            x, m, y = (value.to(device) for value in (x, m, y))
            optimizer.zero_grad()
            loss = criterion(model(x, m), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        model.eval()
        with torch.inference_mode():
            val_loss = criterion(model(vx, vm), vy).item()
        if not np.isfinite(val_loss):
            raise ValueError("验证损失出现非有限数值，请检查输入数据及训练参数")
        history.append((epoch, total / len(train), val_loss))
        if val_loss < best_loss - 1e-7:
            best_loss, best_epoch = val_loss, epoch
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= 15:
            break
    return state, best_loss, best_epoch, history


def metrics(actual, predicted):
    actual, predicted = np.ravel(actual), np.ravel(predicted)
    positive = actual > 0
    error = actual - predicted
    return dict(
        MAE=np.abs(error).mean(), RMSE=np.sqrt(np.square(error).mean()),
        MAPE=100 * np.abs(error[positive] / actual[positive]).mean() if positive.any() else np.nan,
        R2=r2_score(actual, predicted) if len(actual) > 1 and np.ptp(actual) > 0 else np.nan,
        MAPE_N=int(positive.sum()),
    )


def save_evaluation(model, test, origins, scale, tag, output, device):
    model.eval()
    x, m, y = (value.to(device) for value in test.tensors)
    with torch.inference_mode():
        forecast, weights, graph, alpha = model(x, m, explain=True)
    actual = y.cpu().numpy() * scale
    predicted = np.maximum(forecast.cpu().numpy() * scale, 0)
    rows = [dict(horizon=h + 1, **metrics(actual[:, h], predicted[:, h])) for h in range(HORIZON)]
    overall = metrics(actual, predicted)
    pd.DataFrame([*rows, dict(horizon="all", **overall)]).to_csv(output / f"{tag}_metrics.csv", index=False)
    origin = origins.repeat(HORIZON)
    horizon = np.tile(np.arange(1, HORIZON + 1), len(origins))
    pd.DataFrame(dict(
        origin=origin, target_time=origin + pd.to_timedelta(horizon, unit="h"),
        horizon=horizon, actual=actual.ravel(), predicted=predicted.ravel(),
    )).to_csv(output / f"{tag}_pred.csv", index=False)
    pd.DataFrame(weights.cpu().numpy(), columns=WEATHER_COLUMNS).assign(origin=origins).to_csv(
        output / f"{tag}_weather_weights.csv", index=False,
    )
    np.save(output / f"{tag}_adjacency.npy", graph.cpu().numpy())
    np.save(output / f"{tag}_alpha.npy", alpha.cpu().numpy())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(actual[:, 0], label="Observed")
    ax.plot(predicted[:, 0], label="Predicted")
    ax.set(xlabel="Forecast origin index", ylabel="PV output (original unit)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / f"{tag}_forecast.png", dpi=160)
    plt.close(fig)
    return dict(model=tag, **overall)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args, output, device):
    (train, validation, test), origins, adjacency, meta = prepare(args.pv, args.weather, args.target)
    print(f"Weather: {meta['weather_file']} ({meta['weather_transform']}). Missing: {meta['weather_missing']}", flush=True)
    if meta["weather_transform"] == "provided_minmax":
        print("注意：归一化表使用了全时期极值，仅供对照。正式评估建议使用原始气象表。", flush=True)
    print(f"Device: {device}. Windows: train={len(train)}, validation={len(validation)}, test={len(test)}", flush=True)
    if output.is_dir() and any(output.iterdir()):
        raise ValueError(f"输出目录非空，请用 --output 指定新目录：{output}")
    output.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs if args.epochs is not None else (1 if args.quick else 100)
    meta.update(seed=args.seed, max_epochs=epochs, quick=args.quick)
    write_json(output / "preprocess.json", meta)
    np.save(output / "static_graph.npy", adjacency.numpy())
    candidates = [BASE_CONFIG] if args.quick else list(ParameterGrid(PARAMETERS))
    log, selected = [], {}
    for tag, attention in [("dynamic", False), ("AMFA", True)]:
        best_loss = float("inf")
        for index, params in enumerate(candidates, 1):
            config = dict(**params, mode="dynamic", attention=attention)
            state, loss, epoch, history = train_one(train, validation, adjacency, config, device, epochs, args.seed)
            log.append(dict(model=tag, candidate=index, **config, val_mse=loss, best_epoch=epoch))
            print(f"{tag} {index}/{len(candidates)}: validation MSE={loss:.6g}", flush=True)
            if loss < best_loss:
                best_loss, best_config, best_state, best_epoch, best_history = loss, config, state, epoch, history
        selected[tag] = best_config
        torch.save(best_state, output / f"{tag}_best.pt")
        write_json(output / f"{tag}_best.json", dict(**best_config, val_mse=best_loss, best_epoch=best_epoch))
        pd.DataFrame(best_history, columns=["epoch", "train_mse", "val_mse"]).to_csv(
            output / f"{tag}_loss.csv", index=False,
        )
    pd.DataFrame(log).to_csv(output / "grid_search.csv", index=False)

    # Freeze all variants using validation only before evaluating the test split.
    models = {}
    for tag, config in selected.items():
        state = torch.load(output / f"{tag}_best.pt", map_location="cpu", weights_only=True)
        models[tag] = create_model(adjacency, config)
        models[tag].load_state_dict(state)
    for mode in ("single", "multi", "static"):
        config = dict(**BASE_CONFIG, mode=mode, attention=False)
        state, _, _, _ = train_one(train, validation, adjacency, config, device, epochs, args.seed)
        models[mode] = create_model(adjacency, config)
        models[mode].load_state_dict(state)

    scale = meta["pv_scale"][-1]
    comparison = [
        save_evaluation(model.to(device), test, origins[-1], scale, tag, output, device)
        for tag, model in models.items()
    ]
    x, _, y = test.tensors
    persistence = np.repeat(x[:, RECENT_STEPS - 1, -1].numpy()[:, None], HORIZON, axis=1) * scale
    comparison.append(dict(model="persistence", **metrics(y.numpy() * scale, persistence)))
    pd.DataFrame(comparison).to_csv(output / "comparison.csv", index=False)
    print(f"Results: {output.resolve()}")


def select_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("此环境未检测到可用的 CUDA，请使用 --device cpu")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, 4))
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pv", type=Path, default=DEFAULT_PV)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weather", type=Path, default=DEFAULT_WEATHER, help="原始气象表，默认读取 data 目录")
    group.add_argument("--normalized", dest="weather", action="store_const", const=NORMALIZED_WEATHER,
                       help="对照实验：使用随附全时期归一化表，不再标准化")
    parser.add_argument("--target", type=Path, help="可选的铁心桥校验表，训练目标取自九站表")
    parser.add_argument("--output", type=Path, help="空结果目录，默认在 results 中按时间和种子创建")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, help="每组最多训练轮数，完整模式默认 100，快速模式默认 1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="每种动态图各跑一组参数，保留全部对比与输出")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 须在 0 到 4294967295 之间")
    missing = [str(path) for path in (args.pv, args.weather, args.target)
               if path is not None and not path.is_file()]
    if missing:
        parser.error("找不到输入文件：" + "、".join(missing))
    tag = "normalized" if args.weather == NORMALIZED_WEATHER else "weather"
    if args.quick:
        tag += "-quick"
    output = args.output or Path("results") / f"{tag}-{datetime.now():%Y%m%d-%H%M%S}-seed{args.seed}"
    try:
        run(args, output, select_device(args.device))
    except (ValueError, OSError) as error:
        parser.exit(1, f"运行失败：{error}\n")


if __name__ == "__main__":
    main()
