# RDK X5 开启智能养生新时代：微表情里的健康密码

基于 **地瓜机器人 RDK X5（10 TOPS Bayes-e BPU）** 的端侧离线微表情感知与智能健康陪伴终端。

摄像头画面 **100% 在板端本地离线处理**（绝不上传云端），通过三路 BPU 量化模型与时序微动作解码，实时输出情绪压力、隐性疲劳（PERCLOS / 眨眼 / 打哈欠 / AU4 皱眉）、瞬态微表情闪现与离线养生处方。

- **实机性能（RDK X5 + MIPI 摄像头）**：`25+ FPS`｜单帧三模型 BPU 推理 `15 ~ 22 ms`
- **双端演示与防冷场**：支持板端 HDMI 全屏与局域网访问；顶部一键切换「实景镜头 / 演示视频 / 模拟场景」及双端语音陪伴提醒
- **隐私双保险**：核心感知与养生规则 100% 离线运行；可选联网大模型小结仅传脱敏数字统计，断网自动回退

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [产品需求与路线图（PRD）](docs/PRD.md) | 产品功能、硬件清单与分阶段里程碑进度 |
| [开发与部署规范（DEV_SPEC）](docs/DEV_SPEC.md) | 技术选型、三机协作（Mac / RDK X5 / ThinkPad）与前端构建流程 |
| [算法设计与验收标准](docs/ALGORITHM_DESIGN.md) | 三路级联 BPU 算法架构、量化精度实测与验收指标 |
| [AI 开发执行规范（AGENTS）](AGENTS.md) | 编码红线、纯源码 Git 约束与提交前检查命令 |
| [模型清单](models/README.md) · [BPU 转换指南](training/bpu_convert/README.md) | ONNX / BPU `.bin` 校验登记与 Ubuntu OpenExplorer 一键转换 |

---

## 目录速览

```text
├── configs/      # 统一配置（default.yaml；本地覆盖用 local.yaml）
├── docs/         # PRD、工程规范与算法验收文档
├── frontend/     # React 19 + TypeScript + Vite + Tailwind 前端源码（Mac 打包）
├── models/       # 模型校验清单（权重文件本地存放，不提交 Git）
├── scripts/      # sync.sh（智能打包+同步板端）、rdk_ctl.sh（远程启停）
├── src/          # 板端 Python 主程序（capture / runtime / pipeline / wellness / web / common）
├── tests/        # Mac 无板卡单元测试（pytest）
└── training/     # ThinkPad Ubuntu BPU 量化转换配置与对比基准脚本
```

---

## 常用命令

```bash
# 1. Mac 本地测试与质量检查
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q

# 2. Mac 本地启动（自动使用 ONNX 真实推理，或加 RDK_BACKEND=mock）
RDK_SOURCE_TYPE=usb RDK_CAMERA_ID=0 .venv/bin/python -m src.main

# 3. 前端热更新开发（Mac 浏览器访问 http://127.0.0.1:5173）
cd frontend && npm run dev

# 4. [可选] 录制本地 24 秒多表情演示视频包（保存在 data/demo_videos/，不入 Git）
./scripts/demo_video.sh record

# 5. 一键智能打包前端并同步到 RDK X5 + 重启板端服务（访问 http://192.168.1.10:8000）
./scripts/sync.sh                 # 若录制了演示视频，可加 --with-demos 一并上板
./scripts/rdk_ctl.sh restart
./scripts/rdk_ctl.sh enable-autostart  # [可选] 开启板端通电自动启动
```
