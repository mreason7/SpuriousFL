# Local Only seed 42：独立测试评价

## 用户服务器提供的正式训练记录

提交 c41a55a 下完成 30 个客户端独立训练；预算对应 FedAvg 的全部 200 轮选择序列，总计 9105 个 SGD 步，每客户端 225–365 步。

- mean_best_validation_balanced_acc：0.7831501986477448。
- 客户端间验证 Balanced Accuracy 总体标准差：0.03136941688387638。这不是随机种子间波动。
- 训练、验证与检查点保存计时：49.809263952076435 秒。
- 训练期参数交换上下行均为 0。
- test_evaluated=false；正式测试尚待执行。
- clients.json SHA256：60f9762f044f1871f94ca51f5bb4d7d1dcfa3dd895547635e9e1ed9f28825335。
- 初始化、配置、选择序列哈希与 FedAvg 一致。

上述为用户提供日志的记录，不替代服务器上对每个模型文件的核验。

## 服务器执行

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_evaluate_local.py --run-dir artifacts/thesis/local_seed42_v1 --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/local_seed42_v1_test
```

首先核验完整正式运行、配置、初始化、选择序列、客户端记录、缓存和数据协议的哈希。逐客户端审计更新次数与来源轮次、验证历史、同分取最早的选模规则，重新加载每个 best.pt 并复现验证成绩。全部 30 个客户端通过后，才读取测试缓存与背景诊断标签。

每个模型均评价同一官方 5794 张测试图片，检查四组样本数及样本 ID 对齐。所有客户端必须评价，不遗漏、不挑选最佳客户端，也不构建集成。

## 输出

- test_results.json：全部 30 个客户端的汇总和溯源信息。
- client_test_results.json：每个客户端的 AvgAcc、Balanced Accuracy、WGA、四组明细、选中的本地更新块及哈希。
- client_00_predictions.csv 至 client_29_predictions.csv：每个模型的全部逐样本预测。

主报告使用 aggregate.avg_acc.mean 和 aggregate.wga.mean。后者是先对每个模型计算四组最差准确率，再平均 30 个 WGA。另列四组准确率各自的客户端均值；min_of_mean_group_accuracy_diagnostic_only 仅为诊断项，不替代平均 WGA。

所有标准差均为客户端间总体标准差，不得写作三随机种子标准差。保留全部客户端明细与最小/最大值。本轮仍只有 seed 42，不能据此宣称跨种子稳定或统计显著。

输出目录不允许覆盖。只有全部模型成功核验、评价与保存后，才生成最终汇总并打印 PASS: all 30 Local Only models evaluated; no client excluded。

## 验证范围

本地已检查 Python 3.10 语法、CLI，并测试：全部 30 客户端覆盖与去重、客户端顺序不改变汇总、平均 WGA 与最小平均组准确率的区别、验证同分最早规则及预算错误拒绝。实际模型读回、验证成绩复现和 GPU 测试前向由本次服务器执行完成。
