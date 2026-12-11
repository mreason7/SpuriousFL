# FedAvg seed 42：选模核验与独立测试评价

## 已收到的正式训练结果

服务器提交 074e8aa 下执行完整 200 轮，输出 artifacts/thesis/fedavg_seed42_v1。用户提供的 summary 显示：

- 最佳验证轮次：199。
- 验证 Balanced Accuracy：0.814574619829316；AvgAcc：0.8515429524603837。
- 验证类别召回率：[0.8810289389067524, 0.7481203007518797]。
- 34338 个可训练参数，单模型参数载荷 137352 字节。
- 上行和下行逻辑参数载荷各 250117992 字节（合计 500235984 字节，不含实际网络协议开销）。
- 累计客户端 SGD 步：9105；训练/验证/检查点保存计时 47.43705531209707 秒。
- test_evaluated=false；背景标签未被训练入口读取。
- best.pt SHA256：e93151cf4257d8f796fd0be53f841e000dd421d9e8d5ff11727cf2cac22a07d4。

正式运行与 5 轮试跑的 config、schedule、initial 哈希一致；这支持两次运行采用相同初始化与选择序列。本段是对用户服务器日志的记录；真实检查点与逐轮记录还需要下方脚本在服务器核验。

## 评价步骤

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_evaluate_fedavg.py --run-dir artifacts/thesis/fedavg_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/fedavg_seed42_v1_test
```

评价脚本使用训练目录中保存的 config.json，而非可能变化的默认配置。首先验证正式运行状态、配置/选择序列/初始化/最佳模型/缓存/协议哈希；审计 round 0–200 的全部验证记录与实际客户端选择；检查最佳轮次满足验证 Balanced Accuracy 最大且同分取最早轮次；加载 best.pt 重新计算验证成绩，要求与训练记录一致。

通过之后才读取 test.pt 与 diagnostic_groups.csv 的测试集部分。按 img_id 对齐背景标签，核对类别、完整样本集合及四组样本数，并只评价已选定的 best.pt。不遍历其他轮次，不使用测试成绩改选检查点。

输出目录包含：

- test_results.json：AvgAcc、类别 Balanced Accuracy、WGA、四组正确数/样本数/准确率，及评价溯源信息。
- predictions.csv：每个测试样本的 img_id、真实类别、背景、预测类别和是否正确。

y=鸟类标签、place=背景；0=陆地，1=水域。四组样本数固定为 y0_p0=2255、y0_p1=2255、y1_p0=642、y1_p1=642。AvgAcc 按全部样本数计算；WGA 取四组准确率的最小值，不能用类别召回率的最小值代替。

输出目录已存在时停止，避免覆盖已完成评价。训练目录 summary.json 保持为原训练阶段记录，其中 test_evaluated=false 反映训练阶段未测试；评价结果保存在独立 test_results.json，不篡改旧记录。

## 解释边界与验证

本次只产生 FedAvg_random 的一个 seed 测试结果，尚不是完整基线表或多随机种子结论。不能据此调整配置以追求测试提升；后续各方法保持统一协议。

本地已用手算样例验证 micro accuracy、Balanced Accuracy 和 WGA，测试乱序样本一致性、重复/缺失群体拒绝、验证选模同分最早规则及缺失轮次拒绝。已检查 Python 3.10 语法和 CLI。真实 checkpoint 加载、验证成绩复现和测试前向必须由服务器执行。
