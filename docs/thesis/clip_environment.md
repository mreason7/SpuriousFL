# 冻结 CLIP 环境准备

## 数据步骤已通过（2026-12-11）

用户提供的服务器日志确认：0c48e5f 下 seed 42 的真实数据清单已生成，30 个客户端，训练/验证/测试 4795/1199/5794，每客户端 156–166 张，全部训练图片恰好归属一次。

- 输出目录：artifacts/thesis/waterbirds_seed42
- metadata.csv SHA256：2f023b9dc371f6fbb82c7cb810ff0f03e19c54c8055a2e37517ae7bb56644362
- train.csv SHA256：56decc9d82c7b8fd1784a57570929582c3817d78b34167516e3032bfaf39b15a
- val.csv SHA256：6e4d75ad340f54c1d86cc357c6e487fb454869257499d947ad30398624a42555
- test.csv SHA256：38a69732e5d0f877b6bfcdd763b54fa6478b5680b4042a5ebd3b41551352b99d

这里完成的是数据协议，训练超参数尚未全部冻结。

## 本轮主干选择

固定 OpenAI 预训练 CLIP ViT-B/16，使用 open_clip_torch 2.24.0 作为加载实现，模型名 ViT-B-16、权重标签 openai，图像编码结果为 512 维。不能把 open_clip 包名理解为改用 LAION 权重。权重加载、冻结主干、统一验证预处理、图片前向与特征缓存将在下一步实现。

版本依据：https://github.com/mlfoundations/open_clip/tree/v2.24.0 。本阶段只检查依赖、模型注册和 CUDA 运算，不下载权重、不训练。PyTorch 2.3.0 等现有核心依赖通过 constraints 固定；不使用 pip --upgrade。

## 服务器命令

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
mkdir -p artifacts/thesis/environment &&
check_stamp=$(date +%Y%m%d-%H%M%S) &&
python -m pip freeze > "artifacts/thesis/environment/before-clip-$check_stamp.txt" &&
python -m pip install -r requirements/thesis-clip.txt -c requirements/thesis-constraints.txt &&
python tools/thesis_check_clip_env.py --output "artifacts/thesis/environment/clip-check-$check_stamp.json"
```

安装前保存环境清单；检查成功后再保存实际完整 pip freeze。检查报告明确区分依赖通过与真实 CLIP 前向通过。当前只做过本地 Python 3.10 语法与命令行检查；服务器实际安装和 GPU 检查待执行。
