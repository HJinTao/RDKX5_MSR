# 项目工程与开发规范（DEV_SPEC）

> 本文档说明本项目的**技术架构、目录结构、三机协作工作流与测试方式**；不可违背的安全/隐私/Git 红线见 [AGENTS.md](../AGENTS.md)。

---

## 1. 技术栈选型

| 维度 | 方案 | 理由 |
| :--- | :--- | :--- |
| **板端主程序** | Python 3.10+（独立应用，不引入 ROS2） | 迭代快、排错直观；核心推理直调地瓜 C++ 底层 `hobot_dnn`，兼顾效率与性能。 |
| **推理抽象** | `BPU (hobot_dnn)` / `ONNX Runtime` / `Mock` | 三后端共用同一套前处理与时序微表情引擎，Mac 无板卡可调试，上板无缝切 BPU。 |
| **前端界面** | React 19 + TypeScript + Vite 6 + Tailwind CSS v4 + Lucide | Mac 编译为轻量离线静态产物（`src/web/static/dist/`）由 FastAPI 托管，板端零 Node.js 依赖。 |
| **依赖与质检** | `requirements.txt` + 板端 `.venv --system-site-packages` + `ruff` + `pytest` | 继承地瓜官方系统包且不污染全局环境；秒级代码检查与无板卡单元测试。 |

---

## 2. 仓库目录结构

```text
rdkx5_project/
├── AGENTS.md                   # AI 执行红线与提交前检查清单
├── README.md                   # 项目首页与常用命令速查
├── .env.example                # 环境变量模板（真实密钥放 .env，不入库）
├── ruff.toml                   # Python 代码风格与 lint 配置
├── requirements.txt            # 板端运行依赖
├── requirements-dev.txt        # Mac 本地开发与测试依赖（含 onnxruntime/ruff/pytest）
├── configs/default.yaml        # 统一默认配置（本机临时覆盖放 configs/local.yaml）
├── docs/
│   ├── PRD.md                  # 产品需求与分阶段里程碑
│   ├── DEV_SPEC.md             # 本文档：工程架构与三机工作流
│   └── ALGORITHM_DESIGN.md     # 算法设计方案与验收标准
├── frontend/                   # React 现代 Web 前端源码（仅在 Mac 开发，不同步板端）
│   └── src/                    # components / hooks / types / index.css
├── models/README.md            # ONNX 与 BPU .bin 模型校验登记表（权重不入库）
├── scripts/
│   ├── sync.sh                 # Mac -> RDK X5 单向同步（自动打包前端，支持 --with-models / --with-demos）
│   ├── rdk_ctl.sh              # 远程启停与开机自启管理（start / stop / restart / status / enable-autostart）
│   ├── demo_video.sh           # 多表情测试视频演示包录制与校验快捷入口
│   ├── record_demo_video.py    # 5 阶段引导录制与离线抽检实现
│   └── systemd/                # 板端 systemd 开机自启单元模板
├── src/                        # 板端 Python 源码（同步到 RDK X5）
│   ├── main.py                 # 统一启动入口
│   ├── common/                 # 配置加载、日志轮转、共享数据结构
│   ├── capture/                # 视频采集（MIPI / USB / 本地视频 / Mock）
│   ├── runtime/                # 推理后端（cascade_backend / bpu / onnx / mock）
│   ├── pipeline/               # 106 关键点几何特征、时序微表情引擎与热切换编排
│   ├── wellness/               # 健康评分、离线规则库、本地 TTS 语音与脱敏大模型润色
│   └── web/                    # FastAPI 服务（静态产物 dist/ 自动构建，不入 Git）
├── tests/                      # Mac 无板卡单元测试（stage1 + stage2 + stage3）
└── training/bpu_convert/       # ThinkPad Ubuntu OpenExplorer BPU 量化转换工具包
```

---

## 3. 三机协作工作流（Mac ↔ RDK X5 ↔ ThinkPad）

本地 `~/.ssh/config` 已配置两台局域网主机别名：
- **`rdk`（`sunrise@192.168.1.10`）**：RDK X5 开发板，配 `RemoteForward 127.0.0.1:7891 127.0.0.1:7890` 供板端按需借用 Mac 代理装包。
- **`thinkpad`（`xxfake@192.168.1.179`）**：Ubuntu x86_64 转换机（已装 Docker 与 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`），专门执行 `.onnx → .bin` 量化编译，详见 [training/bpu_convert/README.md](../training/bpu_convert/README.md)。

### 3.1 日常开发与部署（Mac → RDK X5）

```bash
# 1. 前端热更新联调（可选）
cd frontend && npm run dev

# 2. 预演同步（不打包、不改板子）
./scripts/sync.sh --dry-run

# 3. 常规同步（若 frontend 源码有改动或 dist 缺失，会自动在 Mac 打包前端再推板）
./scripts/sync.sh
#    可用附加参数：--with-models（连同模型同步）| --with-demos（同步演示视频包）| --skip-web

# 4. 远程重启、状态检查与开机自启
./scripts/rdk_ctl.sh restart
./scripts/rdk_ctl.sh status
./scripts/rdk_ctl.sh enable-autostart   # 可选：开启通电开机自动启动
./scripts/rdk_ctl.sh disable-autostart  # 可选：关闭开机自动启动
```

### 3.2 板端首次 Python 环境初始化

```bash
ssh rdk && cd ~/rdkx5_project
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
http_proxy=http://127.0.0.1:7891 https_proxy=http://127.0.0.1:7891 \
  pip install -r requirements.txt

# [可选] 若给板子接了 USB 小音箱/HDMI 带喇叭屏幕，安装离线中文语音合成引擎：
sudo apt update && sudo apt install -y espeak-ng alsa-utils
```

---

## 4. 配置、日志与测试约定

- **配置优先级**：环境变量（`.env`） > `configs/local.yaml`（忽略入库） > `configs/default.yaml`。
- **日志与存储**：统一通过 `src/common/logger.py` 初始化 `RotatingFileHandler`（≤ 5MB × 3 份），禁止业务代码散落 `print()`。
- **分层测试**：
  1. **Mac 无板卡回归**：`.venv/bin/pytest -v`（覆盖配置、SD 卡日志上限、健康评分、微表情捕获、打哈欠抗说话、BPU NV12 转换与 Web API）。
  2. **RDK X5 实机联调**：核对 `http://192.168.1.10:8000` 实时帧率、BPU 耗时、MIPI 画面及动作响应。
