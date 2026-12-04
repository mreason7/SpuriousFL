# OpenLORIS 光照子集读取

`pilot_manifest.csv` 按物体实例划分训练、验证和测试。类别 `y=0/1` 分别表示瓶子和碗，属性 `a=0/1` 分别表示强光和弱光。标签依照图像路径的实例目录与原始 segment 编号生成。光照实验中 segment 1–3 为强光，7–9 为弱光。分段依据见[论文 Fig. 4(a)](https://qi-she.net/pdf/ICRA2020_obj.pdf#page=5)。

路径源于 Avalanche 发布的 `batches_filelists.zip`（MD5 为 `32baf71c525eb018d6912412763bda1d`）。原图由读取脚本从同一镜像的 `train.zip` 和 `test.zip` 分段取得，并逐张检查 ZIP 的 CRC-32。下载后的原图存放在本工作区的 `datasets/openloris_pilot/`，在 Git 之外。[发布文件及校验值](https://github.com/ContinualAI/avalanche/blob/master/avalanche/benchmarks/datasets/openloris/openloris_data.py)

在仓库根目录运行下列命令。第一次在新机器上准备图片时执行第一行，已有图片时可直接执行第二行。读取检查使用 PyTorch、torchvision 和 Pillow。

```shell
python tools/fetch_openloris_pilot.py conf/openloris/pilot_manifest.csv datasets/openloris_pilot
python -m tools.check_openloris_pilot
```

读取器返回 `index, x, (y, a)`。本次检查使用全幅等比缩放、黑边填充至 224×224 和取值范围 [0, 1] 的 RGB 张量。逐集合计数、实物编号、跨集合重复检查和批次形状保存在 `results/openloris_pilot_reading/reading_check.json`，同目录的 `four_groups.jpg` 是从该批张量生成的核验图。

## 第三步：三客户端划分

在仓库根目录执行 `python -m tools.check_openloris_clients` 可重建并核验两套划分。每套使用相同的 2,060 张训练帧。按完整的“实物实例 × 原始片段”分配，`client_segments.csv` 记录 30 个片段各自的去向。三个客户端均看到五个训练实物的不同片段。验证与测试继续按第二步留出的实物评估。

- `balanced` 用于对照。每个客户端内，瓶子和碗各自都有一半帧处于强光。
- `opposed` 用于观察方向相反的局部偏差。客户端 0 和 1 交换四个完整片段，共 276 帧。客户端 0 的瓶子更常见于强光，客户端 1 的碗更常见于强光。客户端 2 在两套划分中使用同一批图片。

每个客户端在两种条件下的帧数、每个实物的帧数和两档光照的总数均相同。全体训练图片合并后依然是两类各自强弱光各半。实验用公开素材模拟客户端，实物在训练客户端间共享，片段的视角与背景也可能有差异。

在 `results/openloris_pilot_clients/` 中，`client_counts.csv` 是实际加载得到的四组计数，`train_clients.csv` 逐帧给出两套条件下的归属，`partition_check.json` 记录交叉核对结果。训练代码后续可调用 `split_openloris_pilot(dataset, plan, scenario)` 取得按客户端 0、1、2 排列的三个 `SubsetDataset`。
