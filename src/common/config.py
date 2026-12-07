"""统一配置加载模块：支持 default.yaml + 可选 local.yaml + .env 环境变量。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "local.yaml"


@dataclass
class CaptureConfig:
    """视频采集配置。"""

    source_type: str = "mock"
    device_id: int = 0
    video_path: str = ""
    demo_video_dir: str = "data/demo_videos"
    width: int = 640
    height: int = 480
    fps: int = 30
    sensor_width: int = 1632
    sensor_height: int = 1232
    mirror_camera: bool = True


@dataclass
class RuntimeConfig:
    """推理后端配置。"""

    backend: str = "mock"
    model_dir: str = "models"
    det_input_size: int = 640
    det_score_thresh: float = 0.45
    det_interval: int = 2
    calibration_frames: int = 45
    ema_alpha: float = 0.35
    draw_landmarks: bool = True


@dataclass
class WellnessConfig:
    """健康评分与养生建议配置。"""

    window_seconds: int = 60
    tts_enabled: bool = False
    tts_cooldown_seconds: int = 120
    llm_enabled: bool = False
    llm_timeout_seconds: int = 8
    llm_api_base: str = ""
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = ""


@dataclass
class WebConfig:
    """板端网页看板服务配置。"""

    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class LoggingConfig:
    """日志与 SD 卡保护配置。"""

    level: str = "INFO"
    dir: str = "logs"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3


@dataclass
class AppConfig:
    """项目完整配置对象。"""

    name: str = "RDK X5 智能养生：微表情里的健康密码"
    demo_mode: bool = False
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    wellness: WellnessConfig = field(default_factory=WellnessConfig)
    web: WebConfig = field(default_factory=WebConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置字典。"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    return data if isinstance(data, dict) else {}


def load_config(
    config_path: Path | str | None = None,
    local_override_path: Path | str | None = None,
) -> AppConfig:
    """加载项目配置，合并 default.yaml、local.yaml 与环境变量。"""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    base_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    override_path = Path(local_override_path) if local_override_path else LOCAL_CONFIG_PATH

    raw = _deep_merge(_load_yaml_file(base_path), _load_yaml_file(override_path))

    app_sec = raw.get("app", {})
    cap_sec = raw.get("capture", {})
    rt_sec = raw.get("runtime", {})
    well_sec = raw.get("wellness", {})
    web_sec = raw.get("web", {})
    log_sec = raw.get("logging", {})

    cfg = AppConfig(
        name=str(app_sec.get("name", AppConfig.name)),
        demo_mode=bool(app_sec.get("demo_mode", False)),
        capture=CaptureConfig(
            source_type=str(os.getenv("RDK_SOURCE_TYPE", cap_sec.get("source_type", "mock"))),
            device_id=int(os.getenv("RDK_CAMERA_ID", cap_sec.get("device_id", 0))),
            video_path=str(os.getenv("RDK_VIDEO_PATH", cap_sec.get("video_path", ""))),
            demo_video_dir=str(
                os.getenv("RDK_DEMO_VIDEO_DIR", cap_sec.get("demo_video_dir", "data/demo_videos"))
            ),
            width=int(cap_sec.get("width", 640)),
            height=int(cap_sec.get("height", 480)),
            fps=int(cap_sec.get("fps", 30)),
            sensor_width=int(os.getenv("RDK_SENSOR_WIDTH", cap_sec.get("sensor_width", 1632))),
            sensor_height=int(os.getenv("RDK_SENSOR_HEIGHT", cap_sec.get("sensor_height", 1232))),
            mirror_camera=str(
                os.getenv("RDK_MIRROR_CAMERA", cap_sec.get("mirror_camera", True))
            ).lower()
            in {"1", "true", "yes", "on"},
        ),
        runtime=RuntimeConfig(
            backend=str(os.getenv("RDK_BACKEND", rt_sec.get("backend", "mock"))),
            model_dir=str(rt_sec.get("model_dir", "models")),
            det_input_size=int(rt_sec.get("det_input_size", 640)),
            det_score_thresh=float(rt_sec.get("det_score_thresh", 0.45)),
            det_interval=int(rt_sec.get("det_interval", 2)),
            calibration_frames=int(rt_sec.get("calibration_frames", 45)),
            ema_alpha=float(rt_sec.get("ema_alpha", 0.35)),
            draw_landmarks=bool(rt_sec.get("draw_landmarks", True)),
        ),
        wellness=WellnessConfig(
            window_seconds=int(well_sec.get("window_seconds", 60)),
            tts_enabled=str(
                os.getenv("RDK_TTS_ENABLED", well_sec.get("tts_enabled", False))
            ).lower()
            in {"1", "true", "yes", "on"},
            tts_cooldown_seconds=int(well_sec.get("tts_cooldown_seconds", 120)),
            llm_enabled=str(os.getenv("LLM_ENABLED", well_sec.get("llm_enabled", False))).lower()
            in {"1", "true", "yes", "on"},
            llm_timeout_seconds=min(8, max(1, int(well_sec.get("llm_timeout_seconds", 8)))),
            llm_api_base=str(os.getenv("LLM_API_BASE", well_sec.get("llm_api_base", ""))).strip(),
            llm_api_key=str(os.getenv("LLM_API_KEY", "")).strip(),
            llm_model=str(os.getenv("LLM_MODEL", well_sec.get("llm_model", ""))).strip(),
        ),
        web=WebConfig(
            host=str(os.getenv("RDK_WEB_HOST", web_sec.get("host", "0.0.0.0"))),
            port=int(os.getenv("RDK_WEB_PORT", web_sec.get("port", 8000))),
        ),
        logging=LoggingConfig(
            level=str(os.getenv("RDK_LOG_LEVEL", log_sec.get("level", "INFO"))).upper(),
            dir=str(log_sec.get("dir", "logs")),
            max_bytes=int(log_sec.get("max_bytes", 5 * 1024 * 1024)),
            backup_count=int(log_sec.get("backup_count", 3)),
        ),
    )
    return cfg
