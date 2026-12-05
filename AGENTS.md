# AGENTS.md — AI 开发执行规范

本项目由 **用户担任产品负责人与验收官**，由 **AI 担任主开发工程师**。所有参与开发的 AI 必须严格遵守本规范。工程细节见 [docs/DEV_SPEC.md](docs/DEV_SPEC.md)，产品路线见 [docs/PRD.md](docs/PRD.md)。

---

## 1. 协作与沟通原则

- **大白话汇报**：用户是嵌入式新手，汇报进展、解释方案或需要硬件配合时禁止堆砌术语，说清「做了什么、怎么看效果、需要点哪里/插哪根线」。
- **主动兜底**：工程实现细节默认自主决策；涉及产品方向、界面视觉、硬件接入或联网/付费（API Key）时先与用户确认。
- **验收导向**：每完成一个阶段必须给出明确验收步骤。

---

## 2. 核心红线（不可违背）

1. **Mac 是唯一代码真源**：所有代码编辑与 Git 提交只在 Mac `/Users/rye/rdkx5_project` 进行，**严禁在 RDK X5 上手工改 `src/`**，统一通过 `./scripts/sync.sh` 单向覆盖同步。
2. **隐私与密钥红线**：
   - **人脸原始图像/视频绝不上传云端**；可选大模型仅允许发送脱敏统计文字。
   - **严禁提交密钥/密码/Token**，一律放 `.env`（仓库仅留 `.env.example`）。
3. **纯源码 Git 仓库**：
   - 严禁提交模型权重（`.bin`/`.onnx`/`.pt`）、视频、日志、`node_modules/`、`*.tsbuildinfo` 及前端编译产物 `src/web/static/dist/`。
   - 模型清单统一登记在 [models/README.md](models/README.md)。
4. **RDK X5 硬件与存储保护**：
   - 板端依赖装在 `.venv` 且创建时**必须带 `--system-site-packages`**（继承 `hobot_dnn`/`hobot_vio`）；严禁污染板端系统 Python。
   - 日志强制轮转（单文件 ≤ 5MB，最多 3 份）；严禁默认把视频帧落盘。
   - 摄像头、BPU、音频与 Web 服务必须支持 `SIGINT`/`SIGTERM` 优雅释放。
5. **100% 离线兜底**：核心采集、BPU 推理、微表情健康评分、离线养生规则库与本地看板必须完全离线可用；联网增强超时（≤ 8s）或断网必须自动无感回退，绝不阻塞主循环。

---

## 3. 架构分层与代码规范

- **后端分层（Python 3.10+，独立应用，不引入 ROS2）**：
  - `src/capture/` 视频源（MIPI / USB / 视频 / Mock）
  - `src/runtime/` 推理后端（RDK X5 BPU / Mac ONNX / Mock，共用级联解码）
  - `src/pipeline/` 几何生理特征、时序微表情捕获与主循环编排
  - `src/wellness/` 健康评分、离线养生规则库、可选大模型与语音播报
  - `src/web/` FastAPI 服务（托管 `src/web/static/dist/`、WebSocket 状态流与 MJPEG）
  - `src/common/` 配置加载、日志轮转与共享数据模型
- **前端（`frontend/`，React 19 + TypeScript + Vite + Tailwind CSS v4）**：仅在 Mac 开发打包，`./scripts/sync.sh` 自动检测变更打包为 `src/web/static/dist/` 同步上板，**板端不装 Node.js**。
- **配置驱动与无板可跑**：所有参数收归 `configs/default.yaml`；保留 Mock/ONNX 后端确保 Mac 无板卡可完整跑通与单测。
- **提交前必跑检查**：
  ```bash
  .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q
  # 若改动了 frontend/：
  cd frontend && npm run build
  ```

---

## 4. Git 提交规范

- 默认在 `main` 小步提交；高风险实验开 `exp/<name>` 验证后合并。
- 前缀：`feat:` / `fix:` / `docs:` / `refactor:` / `chore:`（中文简明描述），提交前核对 `git status` 无大文件、构建缓存或 `.env`。
