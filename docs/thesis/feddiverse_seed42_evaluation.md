# FedDiverse seed 42：固定检查点测试评价

## 已收到的训练结果

用户服务器在 bc58e84 下完成 `artifacts/thesis/feddiverse_seed42_v1`：200 轮训练，验证集类别平衡准确率的最早最大值出现在第 200 轮，为 0.8360591994455593；验证 AvgAcc 为 0.859883236030025。训练/验证/检查点计时 44.22227586898953 秒。

共同首轮张量和验证成绩复现通过。主训练 9105 次更新，DHT 估计额外 1860 次，总计 10965 次。测试尚未进行。此记录来源于用户提供的服务器日志；小型汇总保存在 `results/thesis_baselines/feddiverse_seed42_training_reported.json`。

固定 best.pt SHA256：`ed5cab62cec4dfe9a07addf64dc60891401bd056763b4cd342b81dcc76a258d5`。

最佳轮次位于预算末尾不等于已证明收敛；本轮保持预先固定的 200 轮预算，不因测试结果增减训练轮数。

## 执行命令

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_evaluate_feddiverse.py \
  --run-dir artifacts/thesis/feddiverse_seed42_v1 \
  --cache-dir artifacts/thesis/clip_features_seed42 \
  --manifest-dir artifacts/thesis/waterbirds_seed42 \
  --output artifacts/thesis/feddiverse_seed42_v1_test
```

## 核验与输出

入口复用 FedAvg 的评价流程和指标函数。FedAvg 默认入口仍要求原随机序列；FedDiverse 入口使用独立来源检查：

1. 要求正式训练完成、共同首轮严格匹配且没有选择回退。
2. 验证保存的 DHT/选择核验汇总、配置、初始化、完整选择序列、逐轮历史及最优检查点哈希；关联配对参考、DHT 和训练产物，核对参与次数与成本。
3. 审计 round 0–200 的验证记录及实际客户端列表，验证最大类别平衡准确率并列取最早；加载固定 best.pt，要求重新计算的验证成绩与训练记录一致。
4. 以上通过后才加载 test.pt 和测试集背景标签，按 img_id 对齐并核对四组样本数，评价全部 5794 个测试样本。

输出 `test_results.json` 和 `predictions.csv`，包括 AvgAcc、类别 Balanced Accuracy、WGA、各组样本数/正确数/准确率及溯源信息。WGA 是四组准确率的最小值，沿用已验证的公共函数。记录公共评价脚本和 FedDiverse 入口两个哈希。

拒绝覆盖已有输出目录；训练产物保持原样。只测试验证集选中的检查点，不搜索其他轮次。仍然是单 seed 结果，不作多随机种子稳定性或显著性结论。

## 验证边界

本地已检查 Python 3.10 语法及两个入口 CLI；用来源链样例检查正常输入通过，并拒绝 7 种损坏/不合规输入；手算样例核对 AvgAcc、Balanced Accuracy、WGA。AST 对比确认原指标函数和验证历史审计函数未变。真实检查点读回与 GPU 验证/测试前向需在服务器完成。
