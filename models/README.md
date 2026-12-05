# 模型清单（Models Manifest）

> 本目录用于存放推理所需的模型权重文件（如 `.bin` / `.onnx`）。  
> 根据开发规范，**权重二进制文件不提交到 Git**，只在本清单登记模型来源、尺寸与校验值，方便复现与同步到 RDK X5。

## 同步模型到板子

```bash
./scripts/sync.sh --with-models
```

## 模型登记表（阶段 2：三路级联架构）

| 文件名 | 用途 | 适用后端 | 输入尺寸 & 预处理 | 来源 / 转换说明 | SHA256（前 12 位） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `det_500m.onnx` | 人脸检测 + 5 关键点（SCRFD-500M-KPS） | Mac / CPU (`onnx`) | `1x3x640x640` RGB `(x-127.5)/128.0` | InsightFace `buffalo_sc.zip` 官方发布包 | `5e4447f50245` |
| `2d106det.onnx` | 106 点稠密人脸关键点（测眼睑/眉心/唇部微动作） | Mac / CPU (`onnx`) | `1x3x192x192` RGB `[0..255]`（图内自带归一化） | InsightFace `buffalo_l / buffalo_s` 官方权重 | `f001b856447c` |
| `enet_b0_8_va_mtl.onnx` | 8 类表情 + 连续效价 Valence / 唤醒度 Arousal | Mac / CPU (`onnx`) | `1x3x224x224` RGB ImageNet mean/std | `sb-ai-lab/EmotiEffLib` 官方 ONNX | `c43e056ad388` |
| `det_500m_bayes.bin` | SCRFD-500M-KPS BPU 量化模型 | RDK X5 (`bpu`) | `1x3x640x640` (NV12) | 见 `training/bpu_convert/`（`march: bayes-e`，余弦相似度 0.986~0.995） | `d6bb9e013041` |
| `2d106det_bayes.bin` | 106 关键点 BPU 量化模型 | RDK X5 (`bpu`) | `1x3x192x192` (NV12) | 见 `training/bpu_convert/`（`march: bayes-e`，余弦相似度 0.999987） | `95d27133b5aa` |
| `enet_b0_8_va_mtl_bayes.bin` | EmotiEffNet 情绪效价 BPU 量化模型 | RDK X5 (`bpu`) | `1x3x224x224` (NV12) | 见 `training/bpu_convert/`（`march: bayes-e`，余弦相似度 0.975） | `7642094284a6` |

## 快速拉取 ONNX 模型（Mac 本地开发）

```bash
mkdir -p models
curl -fL -o models/enet_b0_8_va_mtl.onnx "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
curl -fL -o models/2d106det.onnx "https://huggingface.co/tonythethompson/insightface-buffalo-s-onnx/resolve/main/2d106det.onnx"
curl -fL -o /tmp/buffalo_sc.zip "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
unzip -o -j /tmp/buffalo_sc.zip det_500m.onnx -d models/ && rm -f /tmp/buffalo_sc.zip
```
