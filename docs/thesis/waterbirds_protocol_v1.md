# WaterBirds 开题数据协议 v1

日期：2026-12-11。状态：数据划分工具已完成本地合成数据核验，等待服务器真实数据执行；训练协议尚未全部冻结。

## 已收到的服务器核验

用户终端输出确认：提交 471664f；环境 spurious，Python 3.10.14、torch 2.3.0、torchvision 0.18.0、numpy 1.26.4、pandas 2.2.2；RTX 4090，CUDA 可用。CLIP 相关依赖尚未安装。

原始数据位于 /root/SpuriousFL/datasets/waterbirds_v1.0。官方 train/val/test 分别为 4795/1199/5794，图片路径无缺失。文件存在不代表图片可解码，后续提取特征时再检查。

## 本次固定内容

- 保持官方 train/val/test，不重新拆分验证集或测试集。
- 30 个客户端，采用旧 waterbirds_dist 的每客户端、每类别、每背景样本数量矩阵。全部 4795 张训练图片各归属一个客户端；客户端之间无样本重叠，每客户端 156–166 张。
- 首轮划分 seed 42；后续配对种子为 3407、2026。同一个 seed 的所有方法必须读取同一份清单。
- 为避免依赖训练栈或 RNG 版本，组内按 SHA256(protocol/seed/img_id) 排序并分配。与旧复现保持群体数量配置一致，不宣称具体图片归属与旧 NumPy 划分完全相同，也不直接混用旧成绩。
- 明确区分离线基准构造和算法可见信息：离线构造受控 Non-IID 划分需要使用背景属性；去偏训练和客户端选择不得读取真实背景属性。该实验不声称基准构造全程无属性标签。
- train.csv、val.csv、test.csv 仅包含 img_id、img_filename、类别 y 和 client_id；验证/测试的 client_id 留空。
- diagnostic_groups.csv 与 client_summary.csv 含背景信息，仅用于诊断和组指标计算，不作为训练输入。
- 用验证集的类别 Balanced Accuracy 选模，相同分数取更早轮次。测试集在选模后评价，不参与调参。

轻量模块、优化器、训练轮数、本地步数、参与客户端数、FedAvg 权重及随机选择序列将在训练配置建立时统一固定。本工具不启动训练，不安装依赖。

## 服务器执行

```bash
cd /root/SpuriousFL-thesis-pilot
conda activate spurious
git pull --ff-only
python tools/thesis_prepare_waterbirds.py --data-root /root/SpuriousFL/datasets/waterbirds_v1.0 --seed 42 --output artifacts/thesis/waterbirds_seed42
```

生成 train.csv、val.csv、test.csv、diagnostic_groups.csv、client_summary.csv 和 protocol.json。最后一份记录元数据哈希、清单哈希、代码提交、脚本哈希和划分规则。输出目录已存在时主动停止，避免覆盖实验协议。

artifacts/thesis/ 由 Git 忽略；保留在服务器，后续需要归档时单独导出。新工程直接通过显式路径读取旧数据，无需复制图片或改动原数据目录。
