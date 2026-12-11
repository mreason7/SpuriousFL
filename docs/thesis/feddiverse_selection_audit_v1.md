# FedDiverse legacy 选择序列核验

## 全量 DHT 准备结果

用户服务器日志确认：2180559 下 seed 42 的全部 30 客户端估计完成，首轮验证成绩复现通过。属性估计约 7.18 秒，额外 1860 个 SGD 步；首轮重建另约 1.56 秒。

7 个客户端（0、5、9、12、17、20、29）的 pivot 伪标签退化，最终估计矩阵第二列为空，占 23.33%。这不等于真实背景只有一种，也不是背景估计准确率。

SC/AI/CI 三行总和分别为 3.6341771778070777、22.22889389980948、7.8497709799137。行总和非零不保证逐步归一化、叉乘及去重始终有效。

原始汇总记录保存在 results/thesis_baselines/feddiverse_dht_seed42_reported.json，来源明确标注为用户服务器日志。

## 核验规则

- 核验 DHT、首轮模型和参考配置哈希，使用原 corr.SC/AI/CI 重算三元组。
- 从 src/optimizers/weighting_strategy.py 直接读取并编译 select_3_clients、select_noreplacement 两个原始 AST 函数体，不改算法；隔离同文件中无关算法的可选依赖。
- 使用 numpy 1.26.4。每轮随机种子为 derived_seed(seed, 'feddiverse-selection', round) mod 2**32；不宣称复现旧并行运行的全局 RNG 消耗序列。
- 第 1 轮全部 30 客户端，第 2–200 轮各选 9 个。逐轮检查数量、整数类型、范围、去重、数值警告及相同种子的重复性。
- 保留原选择顺序，主训练按客户端 ID 排序执行聚合。
- 不重抽失败轮次、不静默切换随机选择或 guarded 选择器。全部通过才发布完整 schedule.json。

## 服务器命令

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_check_feddiverse_selection.py --dht-dir artifacts/thesis/feddiverse_dht_seed42 --reference-dir artifacts/thesis/fedavg_seed42_v1 --output artifacts/thesis/feddiverse_selection_seed42
```

本步只做选择核验，不训练模型。每检查 25 轮打印进度。输出 round_audit.json 和 summary.json；只有全部 199 轮通过才生成完整 200 轮 schedule.json（含共同首轮）。失败时退出码为 2，不发布训练序列。

## 验证边界

本地已检查 Python 3.10 语法、CLI、原函数 AST 编译，以及选择列表长度、重复、非整数、布尔值和越界拒绝。也核对了用户提供的全部 30 条估计矩阵及 7 个退化客户端。实际 NumPy 数值选择与逐轮重复性仍需在服务器执行。
