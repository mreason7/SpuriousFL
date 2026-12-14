# 最小不变性去偏对照 v1

## 研究问题与已完成诊断

预实验 2 的 seed 42 诊断已完成：候选秩 1 方向与验证集背景均值差的平方投影比例，陆鸟为 0.8810112220，水鸟为 0.1693756507。两者均高于同秩随机参照的 97.5% 分位值，但水鸟对齐明显较弱。结果只支持方向包含背景相关信息，不证明纯背景分离或去偏收益。

预实验 3 检验：固定随机客户端选择，加入训练期表征不变性约束后，最差群体表现是否改善。E0 直接复用 `fedavg_seed42_v1`，不重复正式基线训练。

## 固定对照设置

- 从 E0 加载完全相同的 config、initial.pt 和完整客户端 schedule。200 轮、每次本地 5 步，模型结构、优化器、按样本数加权 FedAvg、批次派生种子、验证选模规则一致。
- 不使用 FedDiverse 的选择序列。两组主训练逐客户端、逐轮的抽样与 SGD 步数相同；新目标每步增加投影分支，不能称为 FLOPs 或耗时匹配。
- 使用已固定的无背景标签训练类均值子空间，每类秩 1、最小样本数 5。训练入口不读取 `alignment_results.json`、`diagnostic_tensors.pt` 或背景 CSV。
- 首版固定 `lambda_invariance=1`、`lambda_head_regularization=0`、归一化 epsilon=1e-8。系数 1 是单一未搜索的起点，不根据逐类别对齐值设权重，不宣称最优；失败也如实报告。保存独立 `method_config.json`，原配对配置保持不变。

## 目标与前向

训练时已知类别 y，从原始冻结特征构造 `h_perp = h - (h @ U_y) @ U_y.T`，不减去类中心。保存的 FP64 基底在训练时转为 FP32，原始和投影特征均为 FP32。由于输入及子空间固定，训练投影特征预计算一次；两个分支的适配器输出每次更新重新计算。

`z = LayerNorm(h + up(GELU(down(h))))`，`z_perp` 对应共享参数的投影分支。损失为原始分支交叉熵，加上有效样本的 `mean(||z/(||z||+eps) - z_perp/(||z_perp||+eps)||²)`。两个适配器分支均保留梯度；分类头只接原始分支的分类损失。本版本没有分类头正则，也没有投影分支分类损失。

某类缺少有效子空间时跳过该类不变性项；批内无有效样本时仅使用 CE。若整个估计无有效子空间，本入口停止，不将它称为去偏训练。

验证/测试一律 `model(h)`，不使用真实类别选方向，不加载子空间进行前向投影；真实类别只用于评价指标。可训练参数仍为 34338，推理结构与 E0 一致。

## 一致性检查与成本

CPU 自检比较新入口在正则系数为零时与原 SGD 的全部参数更新逐张量一致；检查投影几何、双分支梯度、零有效子空间退回 CE，以及正则不向分类头产生梯度。

真实数据先执行一次零系数全客户端首轮，要求精确复现 E0 首轮验证成绩；随即丢弃此核验模型，重置初始权重后才开始新目标训练。此项只证明首轮验证一致，不声称验证了全部 200 轮逐张量一致性。150 次额外核验更新及耗时单独报告，不计入主算法的 9105 次更新。

主训练每轮记录 CE、不变性损失、有效样本数、验证成绩与最优轮次；选择最早最大验证类别平衡准确率，包含第 0 轮。记录额外投影分支处理样本数和投影预计算耗时；子空间估计耗时引用既有产物。FP32 模型上传/下载与 E0 相同；阶段 0 均值 FP64、计数 INT64 的上传及 FP32 基底向全部 30 客户端下发的理论载荷单独计入。不是实际网络测量。

## 先运行自检和 5 轮试跑

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_train_invariance.py --self-test &&
python -u tools/thesis_train_invariance.py \
  --reference-dir artifacts/thesis/fedavg_seed42_v1 \
  --subspace-dir artifacts/thesis/subspace_equal_rank1_seed42 \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/invariance_smoke_seed42 --smoke
```

确认自检、零系数首轮复现及 5 轮 smoke 全部通过后，正式训练去掉 `--smoke`，改用输出 `artifacts/thesis/invariance_seed42_v1`。保存独立产物，不覆盖 E0 或 smoke。训练入口不读测试集。

服务器 7c54689 已通过自检、零系数首轮复现及 5 轮试跑。共 330 次主训练更新，投影分支处理 10560 个样本次。试跑的最佳验证类别平衡准确率为 75.81%，出现在第 3 轮。该项仅用于流程核验。

## 正式训练与固定检查点评价

在服务器仓库根目录激活 spurious 环境后，以下两步依次执行。正式训练从与 E0 相同的初始化开始。训练成功后，评价程序先检查与 E0 配对的初始化、配置、选择序列、主训练预算和子空间来源，再审计逐轮损失、有效样本数与选模历史。只有重新计算的验证成绩与记录一致，才评价固定 best.pt 在全部 5794 个测试样本上的表现。

```bash
python -u tools/thesis_train_invariance.py --reference-dir artifacts/thesis/fedavg_seed42_v1 --subspace-dir artifacts/thesis/subspace_equal_rank1_seed42 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/invariance_seed42_v1 &&
python -u tools/thesis_evaluate_invariance.py --run-dir artifacts/thesis/invariance_seed42_v1 --reference-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/invariance_seed42_v1_test
```

若正式训练已完成，只执行第二条命令。评价沿用 FedAvg 的测试流程，在单独的目录保存 test_results.json 和 predictions.csv。主对照为同种子随机 FedAvg，报告 AvgAcc、WGA、四组准确率及新增开销。
