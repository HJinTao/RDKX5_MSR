"""日志初始化模块：强制启用轮转上限，防止写满 RDK X5 SD 卡。"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.common.config import PROJECT_ROOT, LoggingConfig

MAX_ALLOWED_LOG_BYTES = 5 * 1024 * 1024
MAX_ALLOWED_BACKUPS = 3


def setup_logging(cfg: LoggingConfig) -> logging.Logger:
    """初始化全局日志器，同时输出到终端与大小受限的轮转日志文件。"""
    log_dir = Path(cfg.dir)
    if not log_dir.is_absolute():
        log_dir = PROJECT_ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "wellness.log"
    max_bytes = min(max(cfg.max_bytes, 64 * 1024), MAX_ALLOWED_LOG_BYTES)
    backup_count = min(max(cfg.backup_count, 1), MAX_ALLOWED_BACKUPS)

    level = getattr(logging, cfg.level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # 清理旧 handler，避免重复打印
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # 降低第三方 Web 框架刷屏日志
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    return logging.getLogger("rdk_wellness")
