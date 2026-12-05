"""可选联网大模型健康小结润色模块：严格仅上传脱敏统计文字，超时或断网自动无感回退离线规则库。"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

from src.common.config import WellnessConfig
from src.common.models import HealthReport

logger = logging.getLogger(__name__)

MAX_HARD_TIMEOUT_SECONDS = 8.0


@dataclass(frozen=True)
class SanitizedStatsPayload:
    """100% 脱敏的阶段性统计摘要（绝不包含图像、视频帧、人脸框坐标或个人身份信息）。"""

    duration_seconds: int
    sample_count: int
    wellness_score: int
    stress_score: int
    fatigue_score: int
    fatigue_level: str
    mood_state: str
    dominant_emotion_cn: str
    micro_expression_tag: str
    emotion_distribution_cn: dict[str, float]
    perclos_pct: float
    blink_rate: float
    yawn_count: int
    brow_tension_pct: int
    micro_events_per_min: int


def build_chat_completions_url(api_base: str) -> str:
    """将 OpenAI 兼容的 Base URL 规范化为 /chat/completions 端点。"""
    base = api_base.strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    # 已包含版本路径（如 /v1、/v3、/v4）时直接拼接
    tail = base.rsplit("/", 1)[-1]
    if tail in {"v1", "v2", "v3", "v4"}:
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """从模型回复文本中稳健提取 JSON 对象（兼容偶发 Markdown 代码块包裹）。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("大模型返回内容不是 JSON 对象")
    return parsed


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url=url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        resp_bytes = resp.read()
    parsed = json.loads(resp_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("HTTP 响应不是合法 JSON 对象")
    return parsed


def polish_report_with_llm(
    *,
    baseline_report: HealthReport,
    stats: SanitizedStatsPayload,
    cfg: WellnessConfig,
    transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
) -> HealthReport:
    """使用可选联网大模型润色健康小结；未启用、超时（≤8s）或断网均立即无感回退离线报告。"""
    if not cfg.llm_enabled:
        return baseline_report

    endpoint = build_chat_completions_url(cfg.llm_api_base)
    if not endpoint or not cfg.llm_api_key or not cfg.llm_model:
        logger.info("已开启 LLM_ENABLED 但未填写完整 API 配置，自动使用本地离线养生规则库。")
        return baseline_report

    timeout_sec = min(MAX_HARD_TIMEOUT_SECONDS, max(1.0, float(cfg.llm_timeout_seconds)))
    stats_json = json.dumps(asdict(stats), ensure_ascii=False)

    system_prompt = (
        "你是一位温和、专业的中西医结合身心健康管理顾问。"
        "你将收到端侧设备在本地完成微表情分析后的脱敏数字统计（不含任何图像或身份信息）。"
        "请基于这些统计指标，输出温和、可立即执行的放松调理建议，不要做医疗诊断。"
        "必须严格只输出一个 JSON 对象，包含三个字段："
        '{"headline": "18字内状态标题", "summary": "80到140字的温和解读与中医情志养生贴士", '
        '"recommendations": ["具体动作建议1", "具体动作建议2", "具体动作建议3"]}'
    )
    user_prompt = f"以下是最近时间窗的本地脱敏微表情统计数据：\n{stats_json}"

    request_body: dict[str, Any] = {
        "model": cfg.llm_model,
        "temperature": 0.4,
        "max_tokens": 420,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.llm_api_key}",
    }

    sender = transport or _default_http_transport
    try:
        raw_resp = sender(endpoint, headers, request_body, timeout_sec)
        choices = raw_resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("响应缺少 choices 字段")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("响应文本为空")

        obj = _extract_json_object(content)
        headline = str(obj.get("headline", "")).strip() or baseline_report.headline
        summary = str(obj.get("summary", "")).strip()
        recs_raw = obj.get("recommendations", [])
        recs = (
            [str(x).strip() for x in recs_raw if str(x).strip()]
            if isinstance(recs_raw, list)
            else []
        )

        if not summary or len(recs) < 2:
            raise ValueError("返回字段不完整")

        return replace(
            baseline_report,
            mode="llm_enhanced",
            mode_label="大模型润色（仅脱敏统计）",
            headline=headline[:28],
            summary=summary,
            recommendations=recs[:4],
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
        logger.warning(
            "联网大模型润色不可用或超时（%s），已自动无感回退本地离线规则库。",
            type(exc).__name__,
        )
        return replace(
            baseline_report,
            mode="offline_fallback",
            mode_label="本地离线规则库（断网自动回退）",
        )
