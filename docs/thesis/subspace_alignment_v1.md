# 验证集背景方向对齐诊断 v1

## 已完成的无背景标签估计

用户服务器在 a8483c8 下完成 seed 42 的等权客户端类均值 PCA。两类均有 30 个有效客户端、0 个排除客户端，数值散度秩均为 29；按事先协议仅保留各自第一主方向。

| 类别 | 第一方向解释散度比例 | 相对特征值间隙 |
| --- | ---: | ---: |
| 陆鸟（0） | 36.8909% | 0.7828 |
| 水鸟（1） | 11.0596% | 0.1319 |

这些是训练类中心散度指标，不是背景对齐度。水鸟首方向相对第二方向的谱分离较弱；尚未做重采样稳定性检验，不能仅凭特征值间隙声称估计稳定或不稳定。

固定子空间 SHA256：`c240f2863e812d2ae5d7bda652f25b17160a24bdc520f0dd867b7c216b38fbfd`。小型服务器日志记录保存在 `results/thesis_diagnostics/subspace_equal_rank1_seed42_reported.json`。

## 诊断操作

严格沿用 `subspace_protocol_v1.md` 中已固定的秩 1、最少 5 样本和 1000 个随机方向。本阶段不重新估计或修改子空间，也不训练模型。

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_diagnose_subspace.py --self-test &&
python -u tools/thesis_diagnose_subspace.py \
  --subspace-dir artifacts/thesis/subspace_equal_rank1_seed42 \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/subspace_alignment_seed42_v1
```

脚本核对子空间、估计汇总、特征缓存与清单来源，确认估计阶段未读取背景/验证/测试特征。随后加载验证特征，按 img_id 对齐诊断背景标签，确认验证样本与估计所用训练样本互斥，并核对四组数量 467、466、133、133。

每个类别分别计算验证集水域背景均值减陆地背景均值 delta，报告 `||U^T delta||² / ||delta||²`。数值介于 0 与 1，秩 1 时为平方余弦；报告按比例输出，不混用百分数。

随机参照：CPU FP64 标准高斯向量归一化，每类 1000 个，种子为 `derived_seed(partition_seed, 'subspace-alignment-random', class)`。报告均值和经验 2.5%–97.5% 分位区间；各向同性秩 1 随机方向的期望投影比例为 1/512。此区间描述随机方向分布，不是方法效果置信区间。

缺失子空间或方向范数平方不超过 1e-24 时，该类记 `NOT_EVALUABLE`，不替换方向；汇总显式标记 `all_classes_evaluable`。本步不读取训练/测试特征，训练清单仅用于集合互斥检查。背景 CSV 的哈希涉及完整文件，但只有验证集记录进入方向计算。

输出：`alignment_results.json`、逐类别 `alignment_table.md`，以及仅供诊断追溯的 `diagnostic_tensors.pt`（背景差异向量和随机参照投影值）。诊断产物不能作为后续训练输入；训练只能读取先前的无背景标签子空间。

## 解释与验证边界

对齐较高可支持候选方向包含背景相关信息，不能证明纯背景识别、因果去偏或语义保留。保持固定训练参数，不根据背景诊断选择秩、阈值或正则强度；后续用固定随机客户端序列的最小去偏对照检验效果。

本地已验证 Python 3.10 语法、CLI、诊断 ID/类别/划分对齐及损坏标签拒绝。本地无 PyTorch；服务器 `--self-test` 验证已知平方投影比例、符号/尺度不变性、非法几何拒绝、随机参照可复现性与标签对齐，再执行真实数据诊断。
