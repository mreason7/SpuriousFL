# 候选偏置子空间估计与诊断协议 v1

## 当前阶段

预实验 1 已完成 seed 42 的三条基线，结果见 `results/thesis_baselines/seed42_comparison.md`。开始预实验 2，先估计候选方向，再单独读取背景标签诊断。基线成绩不用于修改本步骤参数。

采用核心框架允许的等权类均值对照，作为最小可解释版本；尚未实现逆冗余加权完整方法。以下参数在获得背景对齐结果前固定，不宣称为最优设置。

## 无背景标签估计

- 输入仅为训练集冻结 CLIP 原始 512 维特征、类别 y 与 client_id。不使用已训练的适配器，不逐样本 L2 归一化。
- 每个客户端类别至少 5 个样本才成为有效类均值；不满足者记录并跳过。按类别分别计算。
- 对有效客户端类均值等权求共同参考中心，得到中心化差异矩阵 D。不同客户端不按样本量加权。
- 由 Gram 矩阵 D D^T / K 的特征分解恢复特征空间主方向；每类固定请求秩 q=1。此处 K 为该类有效客户端数。
- 全部统计和基底保存为 CPU FP64。数值特征值阈值为 max(最大特征值×1e-10, 1e-12)。少于 2 个有效客户端或数值散度为零时，该类无有效方向，明确记录，不以随机方向补齐。
- 保存全部谱值、解释散度比例及相对特征值间隙，便于说明方向是否稳定；不据诊断表现更换秩。
- `subspaces.pt` 保存类均值、计数、参考中心和基底，`summary.json` 保存配置、有效/排除客户端、来源哈希及耗时。输出目录存在则停止。

## 服务器命令

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_prepare_subspace.py --self-test &&
python -u tools/thesis_prepare_subspace.py \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/subspace_equal_rank1_seed42
```

本步不训练模型，不加载验证/测试特征，也不读取 diagnostic_groups.csv 或 client_summary.csv。沿用固定划分；该划分本身曾在离线控制阶段使用背景标签，这一点仍需披露，不能宣称整个实验设置完全不接触属性。

## 随后的独立诊断

固定上述产物后，使用官方验证集冻结特征及其诊断背景标签，按鸟类分别计算水域均值减陆地均值的方向 delta_y。验证样本不参与训练集类均值估计；诊断不会改变验证集类别平衡准确率选模规则。

每类报告 ||U_y^T delta_y||^2 / ||delta_y||^2，即平方投影比例；q=1 时等于平方余弦。同秩随机参照固定为 1000 个独立标准高斯方向归一化所得的秩 1 子空间，随机种子从 partition seed 和独立诊断命名空间派生，报告均值及经验 2.5%–97.5% 分位区间。该区间描述随机方向分布，不是模型效果置信区间。delta 为零或子空间缺失时标记不可评价。

不读取测试集来选择秩、阈值或去偏强度。背景标签不反向决定训练参数。对齐较高只说明候选方向含背景相关信息，不证明它是纯背景方向、不损害语义或去偏必然有效。

## 验证边界

本地检查 Python 3.10 语法和 CLI。服务器自检用合成数据验证已知方向恢复、公共平移/样本顺序不变性、少客户端及零散度跳过。本地没有 PyTorch，数值自检和真实估计需在服务器运行后确认。

候选子空间已在服务器估计完成；诊断入口及操作见 [验证集背景方向对齐诊断](subspace_alignment_v1.md)。
