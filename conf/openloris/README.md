# OpenLORIS 光照子集读取

`pilot_manifest.csv` 按物体实例划分训练、验证和测试。类别 `y=0/1` 分别表示瓶子和碗，属性 `a=0/1` 分别表示强光和弱光。标签依照图像路径的实例目录与原始 segment 编号生成。光照实验中 segment 1–3 为强光，7–9 为弱光。分段依据见[论文 Fig. 4(a)](https://qi-she.net/pdf/ICRA2020_obj.pdf#page=5)。

路径源于 Avalanche 发布的 `batches_filelists.zip`（MD5 为 `32baf71c525eb018d6912412763bda1d`）。原图由读取脚本从同一镜像的 `train.zip` 和 `test.zip` 分段取得，并逐张检查 ZIP 的 CRC-32。下载后的原图存放在本工作区的 `datasets/openloris_pilot/`，在 Git 之外。[发布文件及校验值](https://github.com/ContinualAI/avalanche/blob/master/avalanche/benchmarks/datasets/openloris/openloris_data.py)

在仓库根目录运行下列命令。第一次在新机器上准备图片时执行第一行，已有图片时可直接执行第二行。读取检查使用 PyTorch、torchvision 和 Pillow。

```shell
python tools/fetch_openloris_pilot.py conf/openloris/pilot_manifest.csv datasets/openloris_pilot
python -m tools.check_openloris_pilot
```

读取器返回 `index, x, (y, a)`。本次检查使用全幅等比缩放、黑边填充至 224×224 和取值范围 [0, 1] 的 RGB 张量。逐集合计数、实物编号、跨集合重复检查和批次形状保存在 `results/openloris_pilot_reading/reading_check.json`，同目录的 `four_groups.jpg` 是从该批张量生成的核验图。
