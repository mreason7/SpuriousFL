# 冻结 CLIP 特征缓存协议 v1

## 环境检查已通过

2026-12-11 用户提供的服务器日志确认：cd76854 下依赖安装成功；open_clip_torch 2.24.0、timm 1.0.3、huggingface_hub 0.23.4；torch 2.3.0、torchvision 0.18.0、numpy 1.26.4、pandas 2.2.2 未改变。RTX 4090 上导入、模型注册、CUDA 矩阵运算通过。报告：artifacts/thesis/environment/clip-check-20261211-025547.json。

该检查尚未下载权重或进行真实图片前向。本步开始执行这些检查。

## 固定设置

- 模型：OpenAI CLIP ViT-B/16；open_clip 模型名 ViT-B-16，pretrained=openai。
- 权重 SHA256：5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f。
- 权重来源：https://github.com/mlfoundations/open_clip/blob/v2.24.0/src/open_clip/pretrained.py 。使用加载器的 OpenAI 分支，保持原始模型/QuickGELU 设置。
- 所有数据使用同一确定性验证预处理：CLIP 的 Resize/CenterCrop/RGB/Normalize，不做随机数据增强；实际变换及参数写入报告。
- 全主干 requires_grad=False、eval 模式、inference_mode；fp32 推理和保存，关闭 autocast 与 TF32。
- 缓存 h=encode_image(normalize=False)，即经过 CLIP 图像投影的原始 512 维向量，不做额外 L2 归一化。后续同类统计与适配器必须明确沿用此空间；若变更，应新建版本。
- 缓存包含 features、img_id、y、client_id；不读取 diagnostic_groups.csv 等背景标签文件。
- 特征提取不拟合数据，不计算测试集分类成绩。保存测试图片的固定主干特征不等于使用测试集选模。

## 先执行 48 张真实图片试跑

在服务器运行：

```bash
cd /root/SpuriousFL-thesis-pilot &&
conda activate spurious &&
git -c http.version=HTTP/1.1 pull --ff-only origin codex/thesis-pilot &&
python -u tools/thesis_cache_clip.py --manifest-dir artifacts/thesis/waterbirds_seed42 --data-root /root/SpuriousFL/datasets/waterbirds_v1.0 --output artifacts/thesis/clip_smoke_seed42 --batch-size 16 --workers 2 --smoke
```

默认将 OpenAI 权重下载并缓存到 model_cache/openai/。首次需联网，后续复用同一文件并验证哈希。数据、权重、缓存均不提交 Git。

试跑对 train/val/test 各处理前 16 张图片，验证真实图片可解码、前向特征维度和有限值、重复前向一致、img_id 对齐以及写入后逐张量读回一致。成功后输出 PASS: CLIP smoke test (not a full cache)。cache_meta.json 中 smoke_only=true、complete=false，严禁作为正式实验缓存。

## 试跑通过后生成全量缓存

```bash
python -u tools/thesis_cache_clip.py --manifest-dir artifacts/thesis/waterbirds_seed42 --data-root /root/SpuriousFL/datasets/waterbirds_v1.0 --output artifacts/thesis/clip_features_seed42 --batch-size 64 --workers 2
```

预期 train.pt 为 [4795,512]、val.pt 为 [1199,512]、test.pt 为 [5794,512]。只有所有检查通过后才生成 cache_meta.json，full 模式中 complete=true；缺少该文件或 complete=false 的目录不能作为正式输入。

脚本不覆盖已有输出目录。若运行中断，保留失败目录与日志，换新输出路径重跑；权重缓存可以复用。全量运行耗时根据实际输出记录，不预先承诺时长。时间包含一致性和读回校验，不作为训练性能比较。

后续 seed 3407/2026 的客户端归属需要按 img_id 与其各自清单重新关联；不能直接沿用本缓存中 seed 42 的 client_id。图像特征本身可在同样预处理/主干下复用。

本地验证：Python 3.10 语法、CLI、完整规模合成清单读取、篡改检测、跨集合重复检测、背景字段拒绝均通过。本地未安装 torch/open_clip，真实权重、GPU 前向、特征保存由服务器试跑验证。
