# 开题预实验工作入口

建立日期：2026-12-10。

## 目录与版本

- 本地工作目录：`D:/SpuriousFL`。
- 活动分支：`codex/thesis-pilot`。
- 个人远程仓库：`origin`，https://github.com/mreason7/SpuriousFL.git 。
- 起点：`17e3510cc999f92cf4b2d9d1043cb5c09fd2c89e`（`repro/1106-snapshot`）。
- 原复现快照保留在 `D:/federated/FedDiverse/SpuriousFL-repro-1106`。
- OpenLORIS 分支 `openloris-pilot` 和原目录保留归档，本轮停止推进。
- 两个旧分支的离线 Git bundle：`C:/Users/zy/Documents/ChatGPT/毕业论文_开题/branch_archive_20261210/repro-openloris.bundle`。它仅保存 Git 管理的内容，不包含被忽略的数据或模型。

## 当前状态

服务器已完成 seed 42 数据清单、CLIP 特征缓存、FedAvg 与 Local Only 的正式训练及固定检查点测试。FedDiverse 的固定检查点测试已完成，seed 42 三条基线结果已齐；预实验 2 的子空间估计与独立背景对齐诊断已完成；预实验 3 的 seed 42 正式训练和固定检查点测试已完成。配对种子 42、3407、2026 均已核验，见[三种子报告与补充诊断](results/thesis_paired/README.md)。第 200 轮[训练集诊断](results/thesis_invariance/invariance_mechanism_v1.md)和[适配器、分类头交叉对照](results/thesis_invariance/invariance_swaps_v1.md)已完成。种子 42 的[分类头正则训练与验证](docs/thesis/invariance_head_protocol_v1.md)已完成，[第 46 轮选模记录](results/thesis_invariance/invariance_head_seed42_training.md)和[种子 42 测试结果及后续复验](results/thesis_invariance/invariance_head_seed42_test.md)已归档。[分类头正则三种子结果与消融计划](results/thesis_invariance/invariance_head_paired_v1.md)已归档。[仅分类头正则的三种子验证](results/thesis_invariance/head_only_training_v1.md)和[四组配对消融测试](results/thesis_invariance/head_only_paired_v1.md)已完成。现阶段整理开题材料，暂停扩展实验。继承的旧 README 仍描述 MobileNetV2 复现，本次以 docs/thesis 下的协议与 tools/thesis_* 入口为准。

本轮范围：WaterBirds + 冻结 CLIP ViT-B/16 + 轻量适配器与分类头。依次固定协议、缓存特征、运行 Local Only / FedAvg 随机选择 / FedDiverse 基线、诊断候选偏置方向、进行固定选择序列的去偏对照、补齐配对随机种子。

详见 [开题预实验计划](docs/thesis/硕士论文开题预实验计划.md)。旧复现采用 FedAvgM，新主协议采用 FedAvg；新流程必须使用独立验证集选模，不能用测试集调参。旧成绩仅作为历史研究基础。

## 本地更新

在本地 PowerShell 中：

```powershell
cd D:\SpuriousFL
git status --short --branch
git diff
# 仅添加本次需要提交的具体代码、配置或小型结果文件：
git add <具体文件路径>
git commit -m "说明本次修改"
git push -u origin codex/thesis-pilot
```

数据集、模型权重和特征缓存不通过 Git 传输。

## 服务器首次建立工作目录

确认本地新分支已成功推送后，在服务器执行。目标目录必须尚不存在；若已存在，应先检查其内容。

```bash
cd /root
git clone --single-branch --branch codex/thesis-pilot https://github.com/mreason7/SpuriousFL.git SpuriousFL-thesis-pilot
cd /root/SpuriousFL-thesis-pilot
conda activate spurious
git status --short --branch
git rev-parse --short HEAD
```

服务器原目录 `/root/SpuriousFL` 保留。后续核验原始 WaterBirds 数据和环境后，再配置新目录的数据路径与 CLIP 依赖；现在无需重装环境或复制整个数据集。

## 服务器后续更新

确认服务器工作区干净，且没有实验正在使用即将更新的代码，再执行：

```bash
cd /root/SpuriousFL-thesis-pilot
git status --short --branch
git pull --ff-only origin codex/thesis-pilot
git rev-parse HEAD
conda activate spurious
```

若工作区有修改或拉取失败，先检查差异，不使用强制重置。每次实验记录当前提交哈希。服务器训练命令将在实现并核验新流程后补充。

数据准备入口见 [WaterBirds 数据协议 v1](docs/thesis/waterbirds_protocol_v1.md)。

CLIP 环境已在服务器检查通过；下一步见 [冻结 CLIP 特征缓存协议](docs/thesis/clip_feature_cache_v1.md)。

下一步：[基线训练协议 v1](docs/thesis/baseline_protocol_v1.md)。

FedAvg seed 42 已完成 200 轮训练；当前步骤见 [独立测试评价](docs/thesis/fedavg_seed42_evaluation.md)。

FedAvg seed 42 测试已完成并保存小型记录；下一步见 [Local Only 计算量匹配协议](docs/thesis/local_only_protocol_v1.md)。

Local Only seed 42 已完成全部 30 个客户端训练；当前步骤见 [Local Only 独立测试评价](docs/thesis/local_seed42_evaluation.md)。

Local Only 与 FedAvg 的 seed 42 测试对照已保存；下一步见 [FedDiverse DHT 准备协议](docs/thesis/feddiverse_dht_protocol_v1.md)。

FedDiverse 全量 DHT 已完成；下一步见 [原选择器序列核验](docs/thesis/feddiverse_selection_audit_v1.md)。

FedDiverse 全部选择轮次核验通过；当前步骤见 [FedDiverse CLIP 主训练协议](docs/thesis/feddiverse_training_protocol_v1.md)。

FedDiverse seed 42 正式训练已完成；当前步骤见 [固定检查点测试评价](docs/thesis/feddiverse_seed42_evaluation.md)。

三条基线 seed 42 已完成，见 [结果表](results/thesis_baselines/seed42_comparison.md)；下一步见 [候选子空间估计与诊断协议](docs/thesis/subspace_protocol_v1.md)。

两类候选方向均通过估计与保存校验；当前步骤见 [独立背景对齐诊断](docs/thesis/subspace_alignment_v1.md)。

独立背景对齐诊断已完成，见 [逐类别结果](results/thesis_diagnostics/subspace_alignment_seed42_report.md)；当前步骤见 [最小不变性去偏对照](docs/thesis/invariance_protocol_v1.md)。

预实验 3 见 [seed 42 配对结果](results/thesis_invariance/invariance_seed42_comparison.md)。后续运行见 [配对复验协议](docs/thesis/paired_trials_v1.md)。
