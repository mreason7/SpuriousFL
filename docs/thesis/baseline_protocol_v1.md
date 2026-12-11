# 冻结 CLIP 基线训练协议 v1

## 已完成的前置工作

用户提供的服务器输出确认，fff6f04 下全量 CLIP 缓存完成：train [4795,512]、val [1199,512]、test [5794,512]，complete=true、smoke_only=false。提取及检查三集合共约 27.7 秒，权重加载另约 3.1 秒；这是该次运行记录，不是后续训练耗时承诺。

缓存位置：artifacts/thesis/clip_features_seed42。

- train.pt SHA256：7528388f8bda16bec2c4d7079c4983759b588796a5bc7294fd70d8d1ab53013e
- val.pt SHA256：3018edb7cf1ebf91314db74f328af9fe64a6e5727a2a2211ec186143c54f2a13
- test.pt SHA256：766cf1540123f38680ee3ecb333c353387e85fc56f2864f36548a24bc318a1ee

## 首版统一设置

这些是开始实验前选定的首版参数，不代表已调优或保证性能。若因数值问题或验证结果需要调整，应记录新配置版本并重跑相关对照；不根据测试成绩调参。

- 输入：已冻结的原始 512 维 CLIP 图像特征，不额外做 L2 归一化。
- 适配器：z=LayerNorm(h+Up(GELU(Down(h))))；Down 512→32，Up 32→512；两层均含 bias。
- LayerNorm 无可训练 affine 参数，对应框架列出的参数集合；分类头 512→2，含 bias。
- Up 的权重及偏置初始化为零；Down 和分类头使用 PyTorch 默认初始化，固定 seed。前向仅接收 h，不接收真实类别或背景。
- 可训练参数 34338，FP32 模型参数载荷 137352 字节。真实运行再次计算核验。
- 30 个客户端；200 次全局模型更新；首轮全部 30 个客户端参与（为后续 FedDiverse 首轮后估计流程提供共同起点），第 2–200 轮随机选 9 个。
- 每次本地更新固定 5 个 SGD 步，batch size 32，学习率 0.01、momentum 0、weight_decay 0。每次参与重新创建优化器。
- 每个 batch 在该客户端中均匀有放回抽样，避免各客户端样本数不同导致步数或 batch 大小不同。本协议不把 5 步称为一个 epoch。
- 标准交叉熵，无类别重加权、无去偏约束。
- FedAvg 按所选客户端的训练样本数加权；服务端无动量、无额外学习率缩放。与旧 FedAvgM 成绩分开。
- 用独立的哈希随机流生成固定客户端选择序列；客户端本地抽样使用 seed/round/client 派生的独立 CPU Generator。后续 E0 与去偏方法复用初始化及选择序列。
- 每轮计算共享官方验证集的类别 Balanced Accuracy；初始模型为候选 round 0；只有严格更优才替换最佳模型，同分取最早轮次。这里报告的是全局验证集选模协议，不声称服务端完全没有验证数据。
- 本训练入口只打开 train/val 清单与缓存，不打开 test.pt 或背景诊断文件。测试指标在协议确认、模型选定后单独评价。
- 通信量统计为向每个选中客户端单播模型和回传模型的逻辑 FP32 张量字节，不包含网络协议开销，不作为实测网络流量。

完整配置：conf/thesis_baseline_v1.json。此版本先实现 FedAvg_random；Local Only、FedDiverse 尚待接入同一模型与本地训练条件，不能提前宣称三组基线已完成。

## 先执行自检与 5 轮试跑

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python tools/thesis_train_fedavg.py --self-test &&
python -u tools/thesis_train_fedavg.py --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/fedavg_smoke_seed42 --smoke
```

自检验证参数量、不等客户端权重的聚合、合成数据可学习及模型状态恢复。试跑执行正式序列前 5 轮，总共 330 个客户端 SGD 步。它不计算测试指标，也不作为正式实验成绩。

输出：config.json、完整 schedule.json、initial.pt、best.pt、last.pt、metrics.jsonl、summary.json。记录代码版本、输入哈希、实际执行轮数、最佳轮次、验证成绩和通信载荷。若输出目录已存在则停止，不覆盖既有结果。

## 正式训练入口（试跑核验后执行）

```bash
python -u tools/thesis_train_fedavg.py --cache-dir artifacts/thesis/clip_features_seed42 --manifest-dir artifacts/thesis/waterbirds_seed42 --output artifacts/thesis/fedavg_seed42_v1
```

正式运行从相同 seed 重新初始化并使用完整 200 轮序列，不在 5 轮试跑检查点上接着训练。该入口完成训练和验证选模，测试评价另行执行。

## 验证边界

本地已检查 Python 3.10 语法、CLI、随机选择的客户端数与去重、种子隔离、确定性、试跑与正式序列前缀一致。当前本地 Python 没有 torch；张量运算自检、实际缓存加载、GPU 训练与读回检查须由服务器执行。尚无此模型的训练成绩。
