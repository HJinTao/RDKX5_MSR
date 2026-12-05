# RDK X5 开启智能养生新时代：微表情里的健康密码

基于 **地瓜机器人 RDK X5** 端侧算力开发的智能健康陪伴与微表情分析系统。

摄像头画面完全在 RDK X5 **本地离线**处理（保护个人隐私），实时捕捉面部表情与细微状态变化，将其解读为直观的情绪压力、疲劳度与变化曲线，并结合离线养生规则库（及可选联网大模型润色）提供个性化的健康建议与语音提醒。

## 项目文档

- [产品需求与开发路线（PRD）](docs/PRD.md)：项目要做什么、演示闭环、分阶段验收目标
- [完整开发规范（DEV_SPEC）](docs/DEV_SPEC.md)：目录结构、Mac ↔ RDK X5 同步流程、板端避坑与安全规范
- [AI 开发执行规范（AGENTS）](AGENTS.md)：AI 主开发时必须遵守的工程红线与协作约定

## 目录速览

```text
├── configs/      # 统一配置文件（default.yaml）
├── docs/         # 产品需求与工程规范文档
├── models/       # 模型说明清单（权重文件本地存放，不提交 Git）
├── scripts/      # 一键同步与部署脚本（sync.sh）
├── src/          # 板端主程序（capture / runtime / pipeline / wellness / web / common）
├── tests/        # Mac 本地可运行的单元测试
└── training/     # [预留] 离线训练与模型转换脚本（不同步到板子）
```

## 快速同步到 RDK X5

确保板子已开机且可通过 `ssh rdk` 连通后，在 Mac 终端执行：

```bash
# 预演同步（只看不改）
./scripts/sync.sh --dry-run

# 一键同步代码与配置到板端
./scripts/sync.sh
```
