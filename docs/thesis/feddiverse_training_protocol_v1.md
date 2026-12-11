# FedDiverse CLIP 主训练协议 v1

## 已完成的选择核验

用户服务器在 fdbc27a 下确认：seed 42 的 199 轮原选择器核验全部通过，每轮 9 个不同客户端，无回退或重抽。包含共同首轮时，总参与次数 1821，单客户端范围 16–195。该差异是当前选择序列的结果，不据此修改选择算法。

7 个客户端的 pivot 伪标签退化仍保留为方法诊断；选择序列有效不等于伪属性估计准确，也不预示测试成绩。

## 主训练与对照

- 方法名为 `FedDiverse_CLIP_legacy`：冻结 CLIP 特征上的适配版本，不宣称等同于旧 MobileNetV2/FedAvgM 的论文复现。
- 从配对 FedAvg 的 `initial.pt` 加载相同初始化，沿用其配置、训练/验证清单及特征缓存。
- 第 1 轮重算全部 30 客户端，逐个张量严格匹配 DHT 准备阶段保存的 `warmup.pt`，并复现 FedAvg 第 1 轮验证成绩。其后执行核验通过的选择序列。
- 共 200 轮；第 2–200 轮每轮 9 客户端。沿用 `train_block` 的本地 SGD、由 seed/round/client 派生的小批次种子，以及按样本数加权的 FedAvg 聚合。按客户端 ID 升序聚合。
- 共享验证集类别平衡准确率选模，包括第 0 轮；并列保留最早轮次。训练脚本不读取测试特征或背景标签。
- 配对相同初始化、数据、模型和更新规则；FedDiverse 的客户端序列与随机 FedAvg 不同，不宣称逐客户端计算量匹配。

## 计算与通信记账

主训练共 9105 次本地优化更新，与 FedAvg 总量相同。DHT 估计另有 1860 次更新，算法总计 10965 次。DHT 中分类器和主模型不同，因此更新次数不能代替 FLOPs；同时记录实测耗时。

全量 DHT 为先前生成的独立产物，smoke 只执行 5 轮主训练。其汇总中额外估计开销仍引用完整 DHT 的 1860 次更新，不表示 smoke 又执行了估计。

FP32 模型张量逻辑单播：上传、下载各 250117992 字节。DHT 三元组另按当前 NumPy FP64 表示计 30×3×8=720 字节理论上传载荷；控制信息、传输协议及序列化开销不计。实际为单机模拟，不是网络测量。

训练计时包括主循环、验证与检查点读回。先前 DHT 估计及用于准备的首轮重建耗时另列；主训练重算首轮用于严格一致性检查，算法轮数仍为 200。不同阶段时间不作为真实分布式端到端时间。

## 先运行 5 轮小规模测试

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_train_feddiverse.py --self-test &&
python -u tools/thesis_train_feddiverse.py \
  --reference-dir artifacts/thesis/fedavg_seed42_v1 \
  --dht-dir artifacts/thesis/feddiverse_dht_seed42 \
  --selection-dir artifacts/thesis/feddiverse_selection_seed42 \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/feddiverse_smoke_seed42 --smoke
```

须出现共同首轮张量/验证匹配及 smoke PASS。小规模测试通过后，再运行正式训练：

```bash
python -u tools/thesis_train_feddiverse.py \
  --reference-dir artifacts/thesis/fedavg_seed42_v1 \
  --dht-dir artifacts/thesis/feddiverse_dht_seed42 \
  --selection-dir artifacts/thesis/feddiverse_selection_seed42 \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/feddiverse_seed42_v1
```

输出配置、选择序列、初始/最优/最后检查点、逐轮验证记录和成本/哈希汇总；拒绝覆盖已有目录。正式训练完成后另行固定检查点测试。本提交尚未实现 FedDiverse 测试评价入口。

## 验证范围

本地检查 Python 3.10 语法、CLI、损坏选择序列的拒绝及最早验证并列规则。现有本地环境没有 PyTorch，GPU 数值行为需由上述服务器 smoke 验证，不将静态检查称作训练通过。
