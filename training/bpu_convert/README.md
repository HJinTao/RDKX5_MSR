# RDK X5 BPU（Bayes-e）模型转换极简指南（Ubuntu x86_64 ThinkPad 版）

本目录打包了将三路 ONNX 模型转为 RDK X5 专用 `.bin` 格式的全部配置与一键脚本，无独显普通 CPU 即可在 **10 分钟内**完成转换。

---

## 1. 远端转换机连接配置（Mac `~/.ssh/config`）

本项目已约定局域网 Ubuntu ThinkPad 别名为 **`thinkpad`**（`xxfake@192.168.1.179`）：

```sshconfig
Host thinkpad
  HostName 192.168.1.179
  User xxfake
  IdentityFile ~/.ssh/id_ed25519
  IdentitiesOnly yes
  ServerAliveInterval 30
  ServerAliveCountMax 3
```

---

## 2. 一键同步源码与模型到 ThinkPad

在 Mac 仓库根目录执行：

```bash
rsync -avz --progress \
  --include='models/' --include='models/*.onnx' \
  --include='training/***' --exclude='*' \
  ./ thinkpad:~/rdkx5_convert/
```

---

## 3. 在 ThinkPad 运行 OpenExplorer 容器完成量化转换

使用的官方镜像为：**`openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`**（RDK X5 `bayes-e` 架构专用）。

```bash
ssh thinkpad
cd ~/rdkx5_convert

docker run --rm \
  -v "$(pwd)":/workspace \
  -w /workspace/training/bpu_convert \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 \
  bash -c "python3 prepare_calib_data.py --input /workspace/calib_faces --max-samples 100 && bash convert_all.sh"
```

> 说明：`--input` 既支持传入一段 10~15 秒人像视频（包含放松/微笑/皱眉/闭眼/打哈欠），也支持传入包含多张清晰人像图片的目录。

---

## 4. 拉回 `.bin` 到 Mac 并一键同步至 RDK X5

```bash
# 1. 从 ThinkPad 拉回 3 个量化好的 RDK X5 BPU 模型
scp thinkpad:~/rdkx5_convert/training/bpu_convert/output_bins/*_bayes.bin ./models/

# 2. 推送到 RDK X5 并重启板端看板服务
./scripts/sync.sh --with-models
./scripts/rdk_ctl.sh stop && ./scripts/rdk_ctl.sh start
```

看板会自动识别并切换到 **`RDK X5 BPU (Bayes-e 10 TOPS)`** 硬件加速模式。可在板端运行对比脚本验收加速比与精度保真度：

```bash
python -m training.bpu_convert.benchmark_compare --video /path/to/test_face.mp4
```
