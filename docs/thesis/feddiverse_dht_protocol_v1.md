# FedDiverse 冻结 CLIP 适配：DHT 准备阶段

## 迁移边界

本轮方法记为 FedDiverse（冻结 CLIP 适配，legacy 估计/选择流程），不声称是旧 MobileNetV2 原配置的逐位复现。主模型、学习率、batch size、本地 SGD 步数、首轮全客户端参与、FedAvg 聚合和验证选模均沿用已经固定的 thesis-baseline-v1。

独立的属性估计阶段沿用旧复现的算法逻辑：

1. 所有客户端完成第一轮模型更新并聚合。
2. 每客户端从同一首轮模型出发，按真实类别逆频率重采样，以 GCE（q=0.3）训练偏置适配器/分类头。CLIP 主干已冻结成特征缓存，不参与更新。
3. 得到偏置模型的适配后特征，以及分类正确/错误的二元伪属性。
4. 使用仓库原 split_by_class、choose_pivot(mode=legacy)、train_left_right、estimate_interaction_matrix。
5. 使用原 src.corr 中 SC/AI/CI 计算三元组，后续由原选择器生成选择序列。

旧 matrix_inference.py 的训练循环是 range(steps+1)，因此配置 50/10 对应实际 51/11 步。本适配保留此行为，报告实际成本。完整 30 客户端属性估计额外执行 1860 个 SGD 步，不算入主任务的 200 轮/9105 步。

legacy pivot 按归一化采样权重的最大值选取，其值通常都为 1，于是按类迭代顺序取首类。这里明确保留 legacy 行为，不悄悄替换为更均衡的类，也不将其描述为已经修正的 pivot 选择。

## 不使用真实背景属性

只读取 train/val 清单及缓存。类别权重仅用 y 计算，不调用旧 ground_truth_matrix。为兼容原 TensorDataset 接口，属性位置使用恒定 0 占位；它不包含背景信息，且估计函数使用正确/错误伪标签完成统计。伪属性 0/1 不命名为陆地/水域。

不同客户端的偏置模型与属性分类器使用独立、确定的派生随机种子。属性估计的学习率/动量/batch size 与新主训练配置统一；这属于冻结 CLIP 适配设置，不是旧训练超参数。

## 首轮重建核验

原 FedAvg 未逐轮保存模型，因此本脚本从其 initial.pt、冻结配置和同一本地抽样规则重建首轮；聚合后要求验证指标与 FedAvg 原 metrics.jsonl 的第 1 轮完全一致。该检查验证首轮行为一致，但原日志没有首轮参数哈希，不能声称已与历史首轮参数做逐位比对。

重建的 warmup.pt 后续作为 FedDiverse 首轮检查点。重建只是准备工序，不应算作主训练额外一轮。其实际准备耗时单独报告。

## 先试跑 3 个客户端

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_prepare_feddiverse.py --self-test &&
python -u tools/thesis_prepare_feddiverse.py --reference-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/feddiverse_dht_smoke_seed42 --smoke
```

CPU 组件自检限制为 1 个线程并打印开始提示。检查适配器特征接口、类别重采样权重、GCE、原 pivot 行为和矩阵行计数。随后重建全部 30 客户端共同首轮，再仅对客户端 0/1/2 估计 DHT。试跑结果 complete=false，不能供正式选择器使用。

输出 warmup.pt、client_dht.json、summary.json，保存估计矩阵、正确/错误计数、pivot、DHT 三元组、额外步数、耗时、来源代码哈希等。

## 全量准备（试跑通过后）

```bash
python -u tools/thesis_prepare_feddiverse.py --reference-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/feddiverse_dht_seed42
```

若伪标签退化为一个取值，报告 degenerate_pivot_client_ids，不利用真实背景进行修正。若 DHT 三元组出现非有限值则停止；后续还需核验原选择器能否在实际 DHT 上产生合法的无重复选择序列。这里不提前替换选择器或隐瞒回退。

本阶段不评价测试集、不启动剩余 199 轮主训练。后续接入 legacy 客户端选择器及统一主训练，并单独记录估计成本和必要的通信开销。

## 当前验证边界

本地已检查 Python 3.10 语法、CLI，以及原函数的 51/11 实际循环次数。Local Only 保存记录的总体均值和群体均值算术核验通过。真实原组件、PyTorch 数值自检、首轮验证复现和 DHT 估计需要服务器执行。仅本阶段通过后继续全量准备和训练。
