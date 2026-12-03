# repro_1106：七组数据集统一复现及 WaterBirds 增强对照（48 次正式训练）

最近核验：2026-12-03。**离线恢复、实际训练提交和服务器材料核验见第 8 节。** 原结果于 2026-11-12 汇总。第 1–6 节记录原始无增强基线（42 次）；第 7 节记录独立 WaterBirds 增强条件（6 次）。两种条件分别统计，不合并或替换结果。

## 1. 版本与范围

- 仓库：<https://github.com/mreason7/SpuriousFL>
- 分支：`codex/email-four-datasets-42-3407`
- 协议：`email-four-v1`，按作者邮件的“首轮后估计 DHT”流程统一训练。
- 原始基线：七组数据集 × Random/FedDiverse × seeds **42、3407、2026**，共 **42 次正式训练**；另有第 7 节 WaterBirds 增强对照 **6 次**，总计 **48 次**，不包含 smoke test。
- 前 16 次提交：`d60e0f9f1f8fdf46480eb02ecf1f1f7f108de1ab`；新增 12 次提交：`23fa5a9016f197217e869c9826f9396430007625`。
- seed 2026 新增 14 次提交：`23fa5a9016f197217e869c9826f9396430007625`；计划文件：`extension_plan_20261109-032053-687510.json`。
- 服务器归档目录：`/root/SpuriousFL/run_logs/email-four-formal/`。原 16 次目录 `email-four-formal-20261105-131709-487820` 重命名后追加 12 次，再追加 seed 2026 的 14 次。
- 依据服务器导出的 summary 和三批 plan 更新；已核对 42 条唯一记录、计划覆盖、群体最小值和 21 组配对哈希，原 28 次记录未变。尚未独立读取服务器原始模型、日志及工作区差异。

## 2. 统一设置

| 项目 | 设置 |
|---|---|
| 模型 | ImageNet 预训练 MobileNetV2，GroupNorm |
| 本地训练 | ERM、SGD，学习率 0.001，动量 0.9，batch size 28，每次 1 epoch |
| 服务端 | 全程 FedAvgM，学习率 0.1，动量 0.95，客户端等权 |
| 首次模型更新 | 所有客户端参与 |
| 后续更新 | 199 次，每次选 9 个客户端；**GCI-100 每次选 12 个** |
| Random | 后续随机选择，不估计 DHT；200 个事件、200 次模型更新 |
| FedDiverse | 首轮聚合后全体估计一次 DHT，收集时不更新模型或动量；随后按 DHT 选择；201 个事件、200 次模型更新 |
| DHT | 预测矩阵，`triplets_stochasticmatrix`；biased steps=50、attribute steps=10、GCE q=0.3、ReSample；沿用 legacy 估计器和选择器 |
| seed | 每次一个主值：42、3407 或 2026；进程首次使用时设置 Python/NumPy/PyTorch seed，不逐轮重置；数据生成与划分也使用该值 |
| 数据与顺序 | Spawrious 文件排序；候选客户端及聚合结果按数字 ID 排序；不使用随机裁剪或翻转 |
| 评估 | 最终 checkpoint 的 test ACC、群体准确率和 WGA；二分类 4 群体，Spawrious 4 类为 8 群体；不选择中间最佳模型 |

保留原数据加载器的 test 副本作为逐轮评估集，不另建独立验证集。相同主 seed 不保证并行训练逐位一致。经 2026-11-11 核查，论文 §V-B 明确采用 ImageNet 预训练，启用预训练有论文及历史模型工厂默认值支持；作者附件仍为 `pretrained: ???`，尚未确认论文原运行是否使用完全相同的权重文件。

## 3. 数据与配置

| 数据集标识 | 客户端 | 后续每轮选取 | 联邦训练样本 | 输入尺寸 | split_mode |
|---|---:|---:|---:|---:|---|
| `cmnist_gsc` | 24 | 9 | 4800 | 28 | `spawrious2` |
| `spawrious_gsc` | 24 | 9 | 4800 | 224 | `spawrious2` |
| `spawrious_gci` | 24 | 9 | 4800 | 224 | `spawrious_GCI` |
| `spawrious_gai` | 25 | 9 | 4600 | 224 | `spawrious_GAI_2` |
| `waterbirds_dist` | 30 | 9 | 4795 | 224 | `waterbirds_dist` |
| `spawrious_4` | 25 | 9 | 8800 | 224 | `spawrious4` |
| `spawrious_gci_100` | 100 | 12 | 15600 | 224 | `spawrious_GCI_100` |

- 配置文件：`conf/email_<数据集标识>_random.yaml`、`conf/email_<数据集标识>_feddiverse.yaml`，共 14 份；共同继承 `conf/spawrious_gai_author.yaml`，正式命令覆盖 seed 和事件数。
- CMNIST：数字 0–4/5–9 二分类，红/绿属性；着色使用本次主 seed。
- Spawrious：beach/snow 背景，二分类为 labrador/dachshund，四分类另含 bulldog/corgi；每个群体按本次主 seed 留出 10% 测试，其余按配置矩阵抽取联邦训练样本。
- WaterBirds：95% 背景相关版本，沿用官方 train/val/test 划分（4795/1199/5794）；客户端划分使用主 seed，未重新随机划分官方测试集。
- GAI 采用公开仓库现有 25 客户端、4600 样本划分，与论文所述客户端数一致；作者附件及对应历史提交为另一套 24 客户端、5120 样本划分，尚未确认附件运行对应 Table I，不能据此认定当前划分错误。

## 4. 再次运行

服务器目录 `/root/SpuriousFL`，环境 `spurious`。三批 plan 记录的环境和预训练权重一致：RTX 4090、Python 3.10.14、torch 2.3.0、torchvision 0.18.0、flwr 1.8.0、ray 2.6.3、numpy 1.26.4、pandas 2.2.2、hydra-core 1.3.2、timm 1.0.3。

必备资源：

- `datasets/` 下的 MNIST 与 `spawrious224/0`、`spawrious224/1`。
- `datasets/waterbirds_v1.0/` 下的 `metadata.csv`、11788 张图片及 `RELEASE_v1.0.txt`。本次从 Stanford 的 `waterbird_complete95_forest2water2.tar.gz` 解压复制至此。
- `pretrained_ckpt/pt_mobilenetv2_100-4065ukrp/pretrained_imagenet.pth`。
- 权重 SHA-256：`79fd10a481f4ab00f84ab972193f3301019d515b71b0653628a2ef49e3b60c88`。

先创建 tmux：

```bash
tmux new -s repro_1106
```

在 tmux 内按三批记录的提交依次运行。下面新建时间戳批次，不覆盖已完成的 `email-four-formal`：

```bash
conda activate spurious
cd /root/SpuriousFL

git fetch origin &&
git switch --detach d60e0f9 &&
python tools/check_author_gai.py &&
python tools/check_email_four.py &&
python tools/run_email_four.py --stage preflight &&
python -u tools/run_email_four.py --stage formal --seeds 42,3407 &&
batch=$(python -c 'from pathlib import Path; print(max(Path("run_logs").glob("email-four-formal-*"), key=lambda p: p.stat().st_mtime))') &&
git switch --detach 23fa5a9 &&
python tools/check_email_remaining.py &&
python tools/run_email_remaining.py --stage preflight &&
python -u tools/run_email_remaining.py --stage formal --seeds 42,3407 --batch "$batch" &&
datasets=cmnist_gsc,spawrious_gsc,spawrious_gci,spawrious_gai,waterbirds_dist,spawrious_4,spawrious_gci_100 &&
python tools/run_email_four.py --stage preflight --datasets "$datasets" --seeds 2026 --batch "$batch" &&
python -u tools/run_email_four.py --stage formal --datasets "$datasets" --seeds 2026 --batch "$batch"
```

前两批先进行 smoke test；重新运行时可在各批 formal 前执行对应脚本的 `--stage smoke`，其结果另存，不计入正式统计。正式训练按“数据集 → seed → Random/FedDiverse”顺序执行，失败即停止，不自动重试。按 `Ctrl+B` 后按 `D` 离开；`tmux attach -t repro_1106` 恢复。再次运行需避免其他进程同时向同一仓库写入训练产物。

## 5. 本次结果

ACC 为总体准确率，WGA 为最差群体准确率，单位均为 %；差值为 FedDiverse − Random，单位为百分点。

| 数据集 | seed | Random ACC | FedDiverse ACC | Random WGA | FedDiverse WGA | WGA 差值 |
|---|---:|---:|---:|---:|---:|---:|
| CMNIST GSC | 42 | 95.6800 | 95.5900 | 92.9741 | 93.2535 | +0.2794 |
| CMNIST GSC | 3407 | 95.7200 | 95.6800 | 92.7873 | 93.1948 | +0.4075 |
| CMNIST GSC | 2026 | 96.0500 | 95.8200 | 94.0741 | 93.9095 | −0.1646 |
| Spawrious GSC | 42 | 93.8486 | 93.5726 | 87.8549 | 91.7981 | +3.9432 |
| Spawrious GSC | 3407 | 92.7445 | 92.8628 | 86.1199 | 86.7508 | +0.6309 |
| Spawrious GSC | 2026 | 93.1782 | 93.6120 | 88.3281 | 89.4322 | +1.1041 |
| Spawrious GCI | 42 | 93.8880 | 93.0994 | 90.6940 | 87.3817 | −3.3123 |
| Spawrious GCI | 3407 | 92.9416 | 93.4148 | 85.3312 | 86.9085 | +1.5773 |
| Spawrious GCI | 2026 | 92.4685 | 94.0063 | 83.9117 | 88.4858 | +4.5741 |
| Spawrious GAI | 42 | 92.2319 | 92.0347 | 85.3312 | 86.9085 | +1.5773 |
| Spawrious GAI | 3407 | 93.2571 | 93.3754 | 87.8549 | 89.5899 | +1.7350 |
| Spawrious GAI | 2026 | 93.4543 | 92.7445 | 90.5363 | 88.9590 | −1.5773 |
| WaterBirds | 42 | 80.8423 | 81.9296 | 39.2523 | 46.4174 | +7.1651 |
| WaterBirds | 3407 | 79.1854 | 82.4301 | 42.0561 | 46.8847 | +4.8287 |
| WaterBirds | 2026 | 80.2727 | 82.6890 | 41.2773 | 52.0249 | +10.7477 |
| Spawrious 4 类 | 42 | 92.6656 | 92.4290 | 85.8044 | 86.9085 | +1.1041 |
| Spawrious 4 类 | 3407 | 93.4345 | 92.8628 | 87.3817 | 86.7508 | −0.6309 |
| Spawrious 4 类 | 2026 | 92.8431 | 92.2319 | 84.3849 | 84.2271 | −0.1577 |
| Spawrious GCI-100 | 42 | 92.0347 | 93.1388 | 85.0158 | 89.9054 | +4.8896 |
| Spawrious GCI-100 | 3407 | 91.7587 | 93.6514 | 83.5962 | 92.2713 | +8.6751 |
| Spawrious GCI-100 | 2026 | 93.0994 | 93.7697 | 87.0662 | 89.4322 | +2.3659 |

以下为三个 seed 的 WGA 均值 ± 总体标准差（ddof=0），按最新 summary 完整精度重算：

| 数据集 | 本次 Random | 本次 FedDiverse | 本次提升 | 论文提升 |
|---|---:|---:|---:|---:|
| CMNIST GSC | 93.2785 ± 0.5677 | 93.4526 ± 0.3240 | +0.1741 | +2.01 |
| Spawrious GSC | 87.4343 ± 0.9493 | 89.3270 ± 2.0619 | +1.8927 | +1.74 |
| Spawrious GCI | 86.6456 ± 2.9207 | 87.5920 ± 0.6609 | +0.9464 | +2.32 |
| Spawrious GAI | 87.9075 ± 2.1253 | 88.4858 ± 1.1447 | +0.5783 | +1.42 |
| WaterBirds | 40.8619 ± 1.1817 | 48.4424 ± 2.5404 | +7.5805 | +11.68 |
| Spawrious 4 类 | 85.8570 ± 1.2240 | 85.9621 ± 1.2285 | +0.1052 | +2.04 |
| Spawrious GCI-100 | 85.2261 ± 1.4244 | 90.5363 ± 1.2420 | +5.3102 | +4.26 |

两列提升均为 FedDiverse − Uniform random 的平均 WGA 差值，单位为百分点。论文提升按用户提供的论文 Table I 截图中两位小数的均值计算，不涉及其他基线。

结论：七组平均 WGA 均提升，21 组配对中 16 组提升。GSC、WaterBirds、GCI-100 三个 seed 均提升；CMNIST、GCI、GAI 各两升一降；Spawrious 4 类一升两降，平均优势仅 +0.1052 个百分点。GCI 从两 seed 平均 −0.8675 变为三 seed 平均 +0.9464，说明结论对 seed 敏感。三 seed 仍不足以认定普遍稳定优势，不与旧协议混合求均值。

## 6. 产物与检查

- 批次目录：`run_logs/email-four-formal/`；日志名：`<数据集标识>_<random或feddiverse>_seed<42或3407或2026>.log`。
- `summary.json`：42 次逐次结果、checkpoint、日志路径及数据/初始化哈希；`aggregate.json`：14 条方法汇总，每条 n=3；`plan.json` 记录前 16 次，各 `extension_plan_*.json` 分别记录后续追加批次。
- 每份日志末尾有本次最终结果；配对完成后，两份日志追加 Random/FedDiverse 差值。
- `checkpoints/<时间>/`：配置、`final/torchmodel.pt`、`final_test_metrics.json`、`data_manifest*`、`initial_weights.sha256`、`schedule.jsonl`、`client_weights.csv`、`unified_protocol.json`、`run_summary.txt`。
- 运行器核对参与数、200 次模型更新、DHT 收集时机，以及同一数据集/seed 下两种方法的数据和初始权重哈希一致。
- 本地导出：`results/email_four_20261106/server_export/` 内的最新 `summary.json`（42 条）、重算的 `aggregate.json`（14 条），以及三批计划 `plan.json`、`extension_plan.json`、`extension_plan_20261109-032053-687510.json`。42 个 checkpoint 路径均已保存。

## 7. WaterBirds 数据增强配对对照（2026-11-11 运行）

### 7.1 范围与设置

- 独立条件：`waterbirds-augmentation`；Random/FedDiverse × seeds **42、3407、2026**，共 **6 次正式训练**。
- 代码准备提交：`5996f99`（`Add paired three-seed WaterBirds augmentation experiments`）。本次未独立读取服务器实际 plan、代码提交及环境记录。
- 服务器批次：`/root/SpuriousFL/run_logs/waterbirds-augmentation-formal-20261111-070921-904460/`。
- 配置：`conf/email_waterbirds_dist_random_aug.yaml`、`conf/email_waterbirds_dist_feddiverse_aug.yaml`，分别继承原方法配置，仅覆盖 `aug_crop: 24` 与 `aug_horizontal_flip: true`。
- 训练图像处理：缩放至 256×256、中心裁剪至 224×224，再随机裁剪（padding=24）和随机水平翻转，最后转为 Tensor 并按 ImageNet 均值/标准差归一化。测试处理保持无随机增强。
- 数据划分、预训练、优化器及训练预算沿用原条件：30 客户端、4795 训练样本；首轮全参与，后续每轮 9 客户端；两种方法均 200 次模型更新，FedDiverse 另有一次首轮后的 DHT-only 事件。
- 使用 `train_waterbirds_augmentation.py`。驱动进程划分及统计群体时会读取带增强的图像，入口在这一阶段保存并恢复 CPU PyTorch RNG，避免仅统计群体就改变初始分类头；实际客户端训练和 DHT 估计仍正常消耗随机数。
- 本次依据用户于 2026-11-12 粘贴的完整六次 summary 更新。已核对 6 条唯一记录、全部 WGA 与四群体最小值一致、3 组方法配对哈希一致，以及每条记录的数据/初始权重哈希均与原无增强基线匹配。尚未独立核验六份服务器原始日志、模型、调度及运行环境，哈希匹配不代表训练随机轨迹逐位相同。

### 7.2 逐 seed 最终结果

ACC/WGA 单位为 %，差值为 FedDiverse − Random，单位为百分点。

| seed | Random ACC | FedDiverse ACC | Random WGA | FedDiverse WGA | WGA 差值 |
|---|---:|---:|---:|---:|---:|
| 42 | 80.1519 | 82.6717 | 43.1464 | 55.4517 | +12.3053 |
| 3407 | 78.6331 | 80.8250 | 42.8349 | 55.9190 | +13.0841 |
| 2026 | 78.5123 | 81.3773 | 41.2773 | 49.6885 | +8.4112 |

六次运行的最差群体均为 `y1g0`，即陆地背景上的水鸟。

### 7.3 三 seed 汇总及原条件对照

均值 ± 总体标准差（ddof=0），按完整精度重算；论文数值来自此前用户提供的 Table I，论文标准差口径未独立确认。

| 条件 | Random WGA | FedDiverse WGA | 平均方法提升 |
|---|---:|---:|---:|
| 原无增强基线 | 40.8619 ± 1.1817 | 48.4424 ± 2.5404 | +7.5805 |
| 新增强条件 | 42.4195 ± 0.8177 | 53.6864 ± 2.8334 | +11.2669 |
| 论文 Table I | 42.42 ± 0.59 | 54.10 ± 2.03 | +11.68 |

| seed | 增强使 Random WGA 改变 | 增强使 FedDiverse WGA 改变 | 方法优势改变：增强后 − 增强前 |
|---|---:|---:|---:|
| 42 | +3.8941 | +9.0343 | +5.1402 |
| 3407 | +0.7788 | +9.0343 | +8.2555 |
| 2026 | 0.0000 | −2.3364 | −2.3364 |
| 三 seed 均值 | +1.5576 | +5.2440 | +3.6864 |

| 条件 | Random ACC | FedDiverse ACC |
|---|---:|---:|
| 原无增强基线 | 80.1001 ± 0.6873 | 82.3496 ± 0.3152 |
| 新增强条件 | 79.0991 ± 0.7461 | 81.6247 ± 0.7740 |
| 增强后 − 增强前（均值） | −1.0010 | −0.7249 |

结论：增强条件下 FedDiverse 三个 seed 的 WGA 均高于同条件 Random，平均优势为 **+11.2669** 点，比原条件扩大 **3.6864** 点。FedDiverse 平均 WGA 提高 **5.2440** 点，与论文均值的差距由约 5.6576 点缩小为 **0.4136** 点；Random 的均值四舍五入至两位小数后与论文相同（42.42%）。这支持数据增强对本次 WaterBirds 复现表现有重要影响，但未证实作者 Table I 实际采用了该增强配置，也不能仅凭均值接近认定严格复现成功。增强收益并非每个 seed 一致：seed 2026 的 FedDiverse WGA 下降 2.3364 点；两种方法的平均总体 ACC 均下降。保留两个条件，不以新结果覆盖原始 42 次基线。

### 7.4 产物与再次运行

- 本地独立记录：`results/waterbirds_augmentation_20261111/summary.json`（保留用户粘贴的六次结果）、`aggregate.json`、`augmentation_comparison.json`、`augmentation_comparison.csv`、`result_provenance.json`。
- 同目录 `plan.json` 是训练前本地准备的计划，不是服务器实际执行计划；实际来源与核查边界见 `result_provenance.json`。
- 六个 checkpoint 目录依次为：Random 42 `20261111-070927`、FedDiverse 42 `20261111-082846`、Random 3407 `20261111-094819`、FedDiverse 3407 `20261111-110621`、Random 2026 `20261111-122606`、FedDiverse 2026 `20261111-134416`，均位于服务器 `/root/SpuriousFL/checkpoints/`。
- 启动脚本依次执行检查、preflight、独立 smoke、六次 formal 和结果比较，失败即停止。重新执行会创建新时间戳批次，不覆盖本次结果；正式条件使用原 `run_logs/email-four-formal/summary.json` 校验数据与初始化。

```bash
conda activate spurious
cd /root/SpuriousFL
# 先确认无其他训练同时向该仓库写入产物，在 tmux 内运行：
bash tools/run_waterbirds_augmentation.sh
```

仅重算本批次比较，不重新训练：

```bash
python tools/compare_waterbirds_augmentation.py \
  --baseline-summary run_logs/email-four-formal/summary.json \
  --aug-batch run_logs/waterbirds-augmentation-formal-20261111-070921-904460
```

## 8. 本地恢复点与服务器核验（2026-12-03）

### 8.1 我应该打开哪个目录？

| 用途 | 位置或引用 |
|---|---|
| 原复现工作区 | `D:/federated/FedDiverse/SpuriousFL`，分支 `codex/email-four-datasets-42-3407` |
| 可查阅的复现快照 | `D:/federated/FedDiverse/SpuriousFL-repro-1106`，分支 `repro/1106-snapshot` |
| 新实验工作区 | `D:/federated/FedDiverse/SpuriousFL-openloris-pilot`，分支 `openloris-pilot` |
| 离线恢复包 | `D:/federated/FedDiverse/FedDiverse_backup/repro_1106_20261203/` |
| 已有的大型数据包 | `D:/federated/FedDiverse/FedDiverse_backup/datasets/spawrious224__without_domain_adaptation.tar.gz` |

快照的父提交是 `19f1ed5a2bc11131ff3de8b82c772631d803ebb7`，核验时本地与服务器都位于此提交，受 Git 跟踪的代码均无改动。快照收录了原本仅在本地的本说明、两批结果记录，以及此次从服务器核实的正式运行资料。该恢复点的范围是本文 48 次正式训练。独立工作区可同时打开。

### 8.2 哪些材料已从服务器补回？

| 材料 | 查阅与核验方式 |
|---|---|
| 两批实际执行计划、summary 与 aggregate | 快照的 `results/repro_1106_verified/` 保留服务器原始 JSON。基线为 16 + 12 + 14 次，增强为独立 6 次。每个 plan 的 jobs 记录了逐次启动参数 |
| 48 份原始训练日志、48 个最终模型，以及逐次配置、指标、调度、数据清单、初始权重哈希 | 离线恢复包中的 `formal48.tar.gz` 按服务器原路径保存 `run_logs/` 和对应 `checkpoints/`。共 616 个文件，每个文件均与服务器独立读取的 SHA-256 相符，清单为 `formal48.sha256` |
| 本次运行所用 MNIST 与 WaterBirds 数据目录 | `input_data.tar.gz` 含 `datasets/MNIST` 与 `datasets/waterbirds_v1.0`。11,798 个文件均已通过 `input_data.sha256` 逐文件校验，包含 WaterBirds 的划分元数据和版本标记 |
| 服务器环境 | 各实际 plan 的 environment 是运行当时记录，含 RTX 4090 和关键库版本。恢复包中的 `environment-current.txt` 是本次登录时的 Python 与包版本，用于补充排查。Linux 环境定义在代码根目录 `conda_env.yml` |

复用了本地已有的两项输入。MobileNetV2 预训练权重已在 Git 中，其 SHA-256 与服务器、实际计划及第 4 节一致。Spawrious 源压缩包在本地与服务器的 SHA-256 均为 `39f0cd94219e22860c737736a8761b2e7d71ba16f4c00d4e44153fdd9d57969d`。另对服务器实际展开的两个分区、两种背景及四个犬种核对了 50,688 张图片，路径和内容均与本地包一致，清单为 `spawrious_beach_snow.sha256`。

### 8.3 本次核实了哪些实验结论？

1. 前 16 次实际计划记录提交 `d60e0f9`，后 12 次及 seed 2026 的 14 次为 `23fa5a9`。WaterBirds 增强六次的实际提交为 `5996f99e8a964a0971979ee6690f2e92d8244b96`。48 次协议记录所列源码的哈希，均与各自提交中的文件相符。
2. 逐次读取 checkpoint 的最终指标，与服务器和原本地 summary 交叉核对。48 次均一致，所有 WGA 均等于该次最低群体准确率。24 组 Random/FedDiverse 配对的数据清单及初始权重哈希均匹配。
3. 根据调度记录，各次均有 200 次模型更新。每个 FedDiverse 运行均在第 2 个事件收集一次 DHT，每个 Random 运行的对应收集次数为 0。详细索引在 `results/repro_1106_verified/audit.json`。
4. 此次核验覆盖既有运行产物和输入文件。历史性能数据沿用第 5、7 节，未重新训练或重新推理。此前第 1、7 节所写的服务器材料待核验状态，以本节为准。

### 8.4 如何恢复？

日常查阅直接进入快照目录。需要一份可以展开数据和检查点的副本时，可在 PowerShell 中执行下列命令。示例的目标是一个尚不存在的新目录，请按需要选择路径。

```powershell
$backup = 'D:/federated/FedDiverse/FedDiverse_backup'
$archive = Join-Path $backup 'repro_1106_20261203'
$restore = 'D:/federated/FedDiverse/SpuriousFL-restored'
git clone --branch repro/1106-snapshot "$archive/repro_1106.bundle" "$restore"
tar -xzf "$archive/input_data.tar.gz" -C "$restore"
tar -xf "$backup/datasets/spawrious224__without_domain_adaptation.tar.gz" -C "$restore/datasets"
tar -xzf "$archive/formal48.tar.gz" -C "$restore"
```

只需要查看成绩时，打开快照中 `results/repro_1106_verified` 下各批次的 `summary.json`。要查看单次运行，按其中 checkpoint 路径去掉 `/root/SpuriousFL/` 前缀后，在恢复目录打开同名路径。模型文件为 `final/torchmodel.pt`，每轮选择记录为 `schedule.jsonl`。

要重新训练，使用 Linux 运行环境并按第 4、7 节选择对应的历史提交和参数。离线克隆已经包含这三个历史提交。使用新的训练输出目录，保留已归档的运行。迁移备份时同时携带本节列出的恢复包目录和同级 `datasets` 中的 Spawrious 压缩包。

| 归档文件 | SHA-256 |
|---|---|
| `formal48.tar.gz` | `41e0e6e1995e81aa79132f3d128900683b8545fdd6251bba347739348d85ecb3` |
| `input_data.tar.gz` | `e648fa6decfa16e4b357cf2fa79a688db4003b1f061eef01d5d1918ebc2ae54d` |
