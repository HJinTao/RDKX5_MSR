"""项目统一启动入口：python -m src.main。"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from src.common.config import load_config
from src.common.logger import setup_logging
from src.web.server import create_app


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持临时覆盖配置文件与监听地址。"""
    parser = argparse.ArgumentParser(description="RDK X5 智能养生：微表情里的健康密码")
    parser.add_argument("--config", type=str, default=None, help="自定义 YAML 配置文件路径")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        choices=["auto", "mipi", "usb", "video", "mock"],
        help="临时指定视频输入源类型",
    )
    parser.add_argument("--host", type=str, default=None, help="临时覆盖 Web 服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="临时覆盖 Web 服务监听端口")
    return parser.parse_args()


def main() -> None:
    """加载配置、初始化轮转日志并启动板端本地网页看板服务。"""
    args = parse_args()
    cfg = load_config(config_path=args.config)
    if args.source:
        cfg.capture.source_type = args.source
    if args.host:
        cfg.web.host = args.host
    if args.port:
        cfg.web.port = args.port

    logger = setup_logging(cfg.logging)
    logger.info(
        "启动服务: %s | http://%s:%d | 视频源=%s | 推理=%s",
        cfg.name,
        cfg.web.host,
        cfg.web.port,
        cfg.capture.source_type,
        cfg.runtime.backend,
    )

    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.web.host,
        port=cfg.web.port,
        log_level="warning",
    )
    logging.getLogger("rdk_wellness").info("服务已退出。")


if __name__ == "__main__":
    main()
