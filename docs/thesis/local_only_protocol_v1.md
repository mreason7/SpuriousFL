# Local Only：计算量匹配协议 v1

## FedAvg seed 42 已完成测试评价

用户提供的服务器 test_results.json 确认 best.pt 验证成绩复现通过，并在固定的第 199 轮模型上完成测试：AvgAcc 84.0352%，WGA 59.3458%。四组结果为：陆鸟/陆地 2243/2255（99.4678%），陆鸟/水域 1644/2255（72.9047%），水鸟/陆地 381/642（59.3458%），水鸟/水域 601/642（93.6137%）。

小型结果记录保存在 results/thesis_baselines/fedavg_seed42_reported.json，明确标注来源为用户服务器输出；完整预测、检查点及原始评价 JSON 保留在服务器。本地核验了四组正确数、总正确率和 WGA 的算术一致性。

此单种子结果显示背景变化对应显著的群体性能差异，支持进一步诊断，但不能单独证明因果机制或去偏有效。

## 比较定义（在查看 Local Only 测试结果前固定）

- 方法标记 Local_Only_compute_matched，论文表中注明 Local Only（计算量匹配）。
- 全部 30 个客户端分别训练自己的模型，互不聚合、不交换训练模型；正式测试必须评价全部 30 个最佳验证模型。
- 直接读取正式 FedAvg 目录中冻结的 config.json、schedule.json、initial.pt 并验证哈希，不重新挑选参数。
- 每个客户端的参与次数与 FedAvg 实际序列一致。每次参与执行同样的 5 步 SGD，使用同一个 seed/原轮次/client 派生的 batch 随机流。
- 处理不同客户端的先后顺序不影响抽样；各客户端在自己的上次模型状态上继续更新，不回到初始状态，也不接收 FedAvg 的后续聚合模型。
- 正式运行总共 9105 个 SGD 步，每客户端 225–365 步。该设计对齐本地计算预算；不把它描述为每客户端都训练 200 轮，也不声称对齐 wall-clock 或验证次数。
- 模型、优化器、数据、初始化、每次本地训练步数均与 FedAvg 一致。每个客户端共享同一官方验证集以独立选模，相同 Balanced Accuracy 取最早本地更新块，初始化也纳入候选。报告中披露共享验证协议。
- 训练入口只读 train/val，不读测试缓存或背景诊断标签。
- Local Only 训练期无模型交换，因此训练上/下行模型载荷均为 0；共同初始模型分发不计入此训练期统计。

## 试跑

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python tools/thesis_train_local.py --self-test &&
python -u tools/thesis_train_local.py --reference-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/local_smoke_seed42 --smoke
```

自检验证相同初始化及 batch 重现更新，以及客户端状态跨更新块累计。试跑只使用 FedAvg 前 5 轮对应的工作量，覆盖全部 30 个客户端，总计 330 个 SGD 步。它不作为正式结果。

每个客户端生成 client_XX/best.pt、last.pt、history.json。clients.json 汇总全部客户端的步数、源轮次、最佳验证成绩和文件哈希；summary.json 汇总整体运行。摘要中的客户端间验证标准差是客户端差异，不是多随机种子的标准差。

## 正式训练（试跑通过后）

```bash
python -u tools/thesis_train_local.py --reference-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/local_seed42_v1
```

正式训练重新从同一初始化开始。只运行训练与验证选模；测试评价脚本后续加入。

## 预先固定的测试汇总方式

主报告是全部 30 个客户端模型的测试 AvgAcc 均值，以及各模型 WGA 的均值，并保留每个客户端、每个群体的完整明细。补充客户端间标准差（明确不是种子间方差）、最小/最大值。每个客户端模型都在同一官方测试集上评价。

平均 WGA=先对每个模型求最差组准确率，再对 30 个模型平均；不要将其与“先平均每组准确率再取最小值”混淆。后者可另作诊断，但不替代主指标。不构建模型集成，不选最佳客户端，不按测试成绩剔除客户端。

## 实现验证边界

本地已通过 Python 3.10 语法与 CLI 检查；核验全部 30 个客户端的逐客户端预算恰好匹配 FedAvg，正式总 9105 步、试跑总 330 步，且试跑对应正式序列前缀。实际 PyTorch 自检、GPU 训练、选模及检查点读回需要服务器执行。
