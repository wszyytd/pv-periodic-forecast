# 铁心桥多周期光伏预测

用九站光伏记录和四项气象特征，预测铁心桥未来 1 至 4 小时的光伏功率。每天在北京时间 12 点和 13 点各做一次预测。输入包括最近 6 小时，以及前一天、前一周、前一个日历月对应时段各 4 小时的记录。

## 已有三次训练结果时直接做集成和误差分析

在 Linux 服务器的项目根目录打开 Bash。将 `run` 指向 `train_cuda.sh` 生成的实验根目录，下面以 2026 年 12 月 14 日的原始气象实验为例。代码和输入表随 Git 提供。权重从本机的实验目录读取，无需重新训练。

```bash
git pull --ff-only origin main
source .venv/bin/activate
run=results/raw-20261214-220205
DEVICE=cuda bash run_ensemble.sh "$run" '2025-02-19 13:00'
```

脚本对测试集做回测，再用指定时刻及之前的历史数据预测未来四小时。省略时间参数时只跑回测。省略 `DEVICE=cuda` 时自动选择可用设备。每次创建带时间戳的独立输出目录和同名 ZIP。打开终端末尾打印的 `report.html` 即可离线阅读报告。原始权重和训练文件保持不变。

每个 `seed42`、`seed43`、`seed44` 目录都需要 `AMFA_best.pt`、`AMFA_best.json`、`preprocess.json`。程序检查种子编号及预处理设置，用相同的历史窗口分别推理，将每个模型的输出还原为原始单位并将负值置零，最后按各三分之一的权重求平均。集成不使用测试标签选择权重。需要单独执行某个步骤时可用以下命令。

```bash
# 回测并生成报告
.venv/bin/python ensemble_periodic.py "$run" --device cuda
# 仅预测指定时刻之后的四个小时，无需未来观测值
.venv/bin/python ensemble_periodic.py "$run" --device cuda --origin '2025-02-19 13:00'
```

| 输出文件 | 内容 |
| --- | --- |
| `comparison.csv` | 三个成员、各自评分的均值、集成评分及前一天同一时刻基线 |
| `predictions.csv` | 每个起报时刻的实测值、三个成员的输出、集成预测和误差 |
| `by_horizon.csv`、`by_hour.csv` | 按提前时长和目标钟点分别统计集成与基线 |
| `by_power_band.csv`、`by_date.csv` | 按实测功率区间和目标日期分别统计 |
| `largest_errors.csv` | 绝对误差最大的十条预测 |
| `run.json` | 实验名称、集成权重、设备及预处理参数 |
| `single/forecast.csv` | 脚本带起报时间时生成，含三个成员及集成预测值 |

`ensemble` 表示先平均预测值再评分，`member_mean` 表示先评分再平均指标。误差和平均偏差的方向均为预测减实测。MAPE 排除实测为零的记录，WAPE 为绝对误差总和除以实测值绝对值总和，两者均按百分数输出。分母为零的相应指标留空。按功率分组时采用训练期铁心桥峰值的 5% 和 20% 作为边界，实测功率仅用于事后分组。时距与目标钟点有关，不能仅凭时距分组断定误差原因。

## Linux 服务器完整训练

已有仓库和可用的 CUDA 虚拟环境时，在仓库根目录执行下面的命令。三张 Excel 表随 Git 同步，无需另外下载 Release，也无需重装 PyTorch。

```bash
git pull --ff-only origin main
.venv/bin/python -m unittest discover -s tests
bash train_cuda.sh
```

脚本使用原始气象表，依次运行种子 42、43、44。每次对 dynamic 和 AMFA 各搜索 48 组参数，每组最多 200 轮，验证集连续 15 轮改善不足时提前停止。输出保存在 `results/raw-时间戳/`，包括每次训练的日志、`seed42/` 等结果目录、18 行指标明细 `all_seeds.csv` 和三次均值 `mean.csv`。只有三次都成功结束才会生成汇总表。

若需单独比较给定的归一化表，运行 `bash train_cuda.sh --normalized`。两组输出分开保存。请勿将该对照组作为严格的样本外评估。

## 单次训练和推理

新环境先执行 `python3 -m venv .venv` 和 `.venv/bin/python -m pip install -r requirements.txt`。GPU 训练需要虚拟环境中的 PyTorch 能使用 CUDA。只有 CPU 时可以把下面的 `--device cuda` 改成 `--device cpu`。在 Windows PowerShell 中将 `.venv/bin/python` 改为 `.\.venv\Scripts\python.exe`。

```bash
# 单次正式训练。重复运行时请使用新的输出目录。
.venv/bin/python -u pv_pipeline_periodic.py --device cuda --epochs 200 --seed 42 --output results/raw42

# 用刚保存的 AMFA 和 dynamic 权重回测全部 70 个测试窗口
.venv/bin/python predict_periodic.py results/raw42 --device cuda

# 仅使用截至 13 点的历史观测，预测当天 14、15、16、17 点
.venv/bin/python predict_periodic.py results/raw42 --device cuda --origin '2025-02-19 13:00'
```

运行三次训练脚本后，将示例中的 `results/raw42` 换成实际打印的 `results/raw-时间戳/seed42` 等目录。推理复用训练时保存的填补值、标准化参数、站点尺度和图权重。单时刻预测不要求未来功率标签，输出为 `forecast.csv`。默认在训练目录内新建带时间戳的推理子目录。

如果只需检查流程，执行 `.venv/bin/python pv_pipeline_periodic.py --quick`。这个选项只试一组参数，默认训练 1 轮，不适合评价模型效果。单次训练加 `--normalized` 可使用给定的归一化表。

## 输入数据与实验口径

| data 目录中的文件 | 用途 |
| --- | --- |
| 2024-2025南京绕城高速各站点数据求和.xlsx | 9 个站点，目标直接来自铁心桥工作表 |
| 2024-2025气象.xlsx | 默认正式实验。只用训练期拟合标准化参数 |
| 2024-2025气象（归一化后）.xlsx | 对照实验。按整个时段的极值缩放到 0 至 1，直接读取，不重复标准化 |

两张气象表的 3,751 条记录逐小时对应，范围为 2024-03-16 至 2025-02-19 每日北京时间 07 至 17 点。归一化表使用了验证和测试时段的信息。它与原表来自同一组记录，不能合并成两倍样本。两表在 2024-06-20 和 2024-09-11 上午 9 点各有一个湿度值标记为 `*`，按各自训练期中位数填补。原始表的湿度填充值为 68.855%。蒸发量保留原表正负号，直接辐射和紫外强度的单位均为 J/m²。仓库中的气象表副本去除了作者、最后编辑者及文档识别标记，单元格内容未改变。

| 数据集 | 日期 | 窗口数 |
| --- | --- | ---: |
| 训练 | 2024-03-16 至 2024-12-12 | 482 |
| 验证 | 2024-12-13 至 2025-01-15 | 68 |
| 测试 | 2025-01-16 至 2025-02-19 | 70 |

`comparison.csv` 比较 dynamic、AMFA、单站、多站均匀融合、静态图和持久性基线。每个模型共 280 条测试预测，覆盖 175 个不同目标时刻。MAE 和 RMSE 沿用光伏表单位，MAPE 的数值按百分数记录，仅计算实测值大于零的样本。前三项越小越好，R² 越接近 1 越好。

旧 GFS 表的辐照度和紫外线指标与本次气象表的定义和单位不同。新气象数据须先训练匹配的权重。旧版结果仍可用原 GFS 表复核，将原来的 `2024-2025铁心桥气象_GFS.xlsx` 放在当前工作目录，或为推理命令指定 `--weather`。推理时保留随仓库提供的归一化表文件名，以便识别对应的预处理方式。
