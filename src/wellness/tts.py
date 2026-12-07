"""端侧离线语音陪伴引擎：支持板端音箱播报、网页双端同步事件与冷却防打扰策略。"""

from __future__ import annotations

import logging
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from src.common.config import PROJECT_ROOT
from src.common.models import AdviceCard
from src.wellness.rules import OFFLINE_VOICE_PRESETS

logger = logging.getLogger(__name__)

# 状态持续满 3 秒才自动播报，避免单帧波动误触发
AUTO_DEBOUNCE_SECONDS = 3.0
MIN_SAMPLES_FOR_AUTO_TTS = 10
DEFAULT_TTS_CLIPS_DIR = PROJECT_ROOT / "data" / "tts_clips"


def resolve_preset_wav(
    text: str,
    voice_key: str = "",
    clips_dir: Path | None = None,
) -> tuple[str, Path | None]:
    """根据语音键或文案匹配本地预置自然语音 WAV 文件。"""
    clean_key = voice_key.strip()
    if clean_key not in OFFLINE_VOICE_PRESETS:
        clean_text = text.strip()
        clean_key = ""
        for k, preset_text in OFFLINE_VOICE_PRESETS.items():
            if clean_text == preset_text:
                clean_key = k
                break

    if not clean_key:
        return "", None

    base_dir = clips_dir or DEFAULT_TTS_CLIPS_DIR
    wav_path = base_dir / f"{clean_key}.wav"
    return clean_key, (wav_path if wav_path.is_file() else None)


def _has_linux_soundcard() -> bool:
    """快速检查 Linux 板端是否接入了 USB 音箱、HDMI 音频或板载声卡。"""
    cards_path = Path("/proc/asound/cards")
    if not cards_path.exists():
        return False
    try:
        text = cards_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return False
    return bool(text) and "no soundcards" not in text.lower()


def _build_gentle_chime_pcm(sample_rate: int = 16000) -> bytes:
    """在内存中合成一段 0.42 秒温和双音木鱼/风铃提示音（S16_LE PCM，零磁盘写入）。"""
    notes = [(523.25, 0.18), (659.25, 0.24)]  # C5 -> E5 柔和双音
    buf = bytearray()
    for freq, dur in notes:
        total = int(sample_rate * dur)
        for i in range(total):
            t = i / sample_rate
            env = math.sin(math.pi * min(1.0, i / max(1, int(sample_rate * 0.02)))) * math.exp(
                -4.5 * t
            )
            sample = int(max(-32767, min(32767, 9500.0 * env * math.sin(2.0 * math.pi * freq * t))))
            buf.extend(struct.pack("<h", sample))
    return bytes(buf)


def detect_local_tts_backend(clips_dir: Path | None = None) -> str:
    """探测当前系统可用的本地离线发声后端名称。"""
    base_dir = clips_dir or DEFAULT_TTS_CLIPS_DIR
    has_clips = base_dir.is_dir() and any(base_dir.glob("*.wav"))
    if sys.platform.startswith("linux"):
        if shutil.which("aplay") and has_clips:
            return "alsa-natural-wav"
        if shutil.which("espeak-ng"):
            return "espeak-ng"
        if shutil.which("espeak"):
            return "espeak"
        if shutil.which("aplay"):
            return "alsa-chime"
        return "browser"
    if sys.platform == "darwin":
        if os.getenv("RDK_LOCAL_SPEAKER", "").lower() in {"1", "true", "yes"} and shutil.which(
            "say"
        ):
            return "macos-say"
        return "browser-natural-wav" if has_clips else "browser"
    return "browser-natural-wav" if has_clips else "browser"


class VoiceCompanion:
    """非阻塞语音提醒管理器：兼顾 RDK X5 本地音箱与浏览器语音合成。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        cooldown_seconds: int = 120,
        speaker_fn: Callable[[str], None] | None = None,
        clips_dir: Path | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._cooldown_seconds = max(15.0, float(cooldown_seconds))
        self._speaker_fn = speaker_fn
        self._clips_dir = clips_dir or DEFAULT_TTS_CLIPS_DIR
        self._backend_name = (
            "custom" if speaker_fn is not None else detect_local_tts_backend(self._clips_dir)
        )

        self._lock = threading.Lock()
        self._last_auto_ts: float = 0.0
        self._last_auto_level: str = "good"
        self._candidate_level: str = "good"
        self._candidate_since: float = 0.0
        self._voice_event_id: int = 0
        self._voice_event_text: str = ""
        self._voice_key: str = ""
        self._voice_local_played: bool = False

        self._queue: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._worker: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def _can_play_on_host_speaker(self) -> bool:
        """判断当前主机/板端是否已接入物理发声设备并由后端直接播放。"""
        if self._speaker_fn is not None:
            return True
        if sys.platform.startswith("linux"):
            if not _has_linux_soundcard():
                return False
            return bool(
                shutil.which("aplay") or shutil.which("espeak-ng") or shutil.which("espeak")
            )
        if sys.platform == "darwin" and self._backend_name == "macos-say":
            return bool(shutil.which("say"))
        return False

    def get_voice_state(self) -> tuple[bool, str, int, str, str, bool]:
        """返回 (tts_enabled, tts_backend, voice_event_id, voice_event_text, voice_key, voice_local_played)。"""
        with self._lock:
            return (
                self._enabled,
                self._backend_name,
                self._voice_event_id,
                self._voice_event_text,
                self._voice_key,
                self._voice_local_played,
            )

    def start(self) -> None:
        """启动后台异步播报线程。"""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="wellness-tts-worker",
            daemon=True,
        )
        self._worker.start()

    def stop(self) -> None:
        """优雅终止后台播报线程与正在发声的子进程。"""
        self._stop_event.set()
        with self._proc_lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                try:
                    self._active_proc.terminate()
                    self._active_proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._active_proc.kill()
                    except Exception:
                        pass
                self._active_proc = None
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None

    def set_enabled(self, enabled: bool) -> bool:
        """动态开启或静音自动语音陪伴。"""
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._candidate_level = "good"
                self._candidate_since = 0.0
            state = self._enabled
        logger.info(
            "语音陪伴状态已切换: %s (后端=%s)", "开启" if state else "静音", self._backend_name
        )
        return state

    def speak_now(
        self,
        text: str,
        *,
        voice_key: str = "",
        now_ts: float | None = None,
    ) -> int:
        """手动立即触发一次语音播报（不受冷却限制，但刷新自动播报冷却计时）。"""
        clean = text.strip()
        if not clean:
            with self._lock:
                return self._voice_event_id

        resolved_key, _ = resolve_preset_wav(clean, voice_key, self._clips_dir)
        local_will_play = self._can_play_on_host_speaker()
        ts = time.time() if now_ts is None else now_ts
        with self._lock:
            self._voice_event_id += 1
            self._voice_event_text = clean
            self._voice_key = resolved_key
            self._voice_local_played = local_will_play
            self._last_auto_ts = ts
            event_id = self._voice_event_id

        self._enqueue_local_audio(clean, resolved_key)
        return event_id

    def observe(
        self,
        *,
        face_detected: bool,
        sample_count: int,
        advice: AdviceCard,
        now_ts: float | None = None,
    ) -> bool:
        """根据实时健康建议评估是否触发自动语音提醒（含防抖与冷却防打扰）。"""
        ts = time.time() if now_ts is None else now_ts
        should_fire = False
        voice_text = advice.voice_text.strip()

        with self._lock:
            if (
                not self._enabled
                or not face_detected
                or sample_count < MIN_SAMPLES_FOR_AUTO_TTS
                or not voice_text
            ):
                self._candidate_level = "good"
                self._candidate_since = 0.0
                return False

            # 仅在轻度紧张（notice）或疲劳/压力预警（warning）时主动提醒，平和状态不打扰
            if advice.level not in {"notice", "warning"}:
                self._candidate_level = "good"
                self._candidate_since = 0.0
                self._last_auto_level = "good"
                return False

            if advice.level != self._candidate_level:
                self._candidate_level = advice.level
                self._candidate_since = ts
                return False

            if ts - self._candidate_since < AUTO_DEBOUNCE_SECONDS:
                return False

            elapsed = ts - self._last_auto_ts
            # 若从轻度提醒升级为重度预警，允许在半程冷却后提前提醒一次
            effective_cooldown = (
                max(15.0, self._cooldown_seconds * 0.5)
                if (advice.level == "warning" and self._last_auto_level != "warning")
                else self._cooldown_seconds
            )

            if self._last_auto_ts == 0.0 or elapsed >= effective_cooldown:
                resolved_key, _ = resolve_preset_wav(
                    voice_text,
                    advice.voice_key,
                    self._clips_dir,
                )
                local_will_play = self._can_play_on_host_speaker()
                self._last_auto_ts = ts
                self._last_auto_level = advice.level
                self._voice_event_id += 1
                self._voice_event_text = voice_text
                self._voice_key = resolved_key
                self._voice_local_played = local_will_play
                should_fire = True

        if should_fire:
            logger.info("触发自动语音陪伴提醒 [%s]: %s", advice.badge, voice_text)
            self._enqueue_local_audio(voice_text, resolved_key)
        return should_fire

    def _enqueue_local_audio(self, text: str, voice_key: str = "") -> None:
        if self._stop_event.is_set():
            return
        # 若队列已满，丢弃尚未播放的旧提示，确保语音绝不积压滞后
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait((text, voice_key))
        except queue.Full:
            pass

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text, voice_key = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if self._stop_event.is_set():
                break
            try:
                self._play_local_blocking(text, voice_key)
            except Exception as exc:
                logger.debug("本地音频设备播报跳过: %s", exc)

    def _play_local_blocking(self, text: str, voice_key: str = "") -> None:
        if self._speaker_fn is not None:
            self._speaker_fn(text)
            return

        if sys.platform.startswith("linux"):
            if not _has_linux_soundcard():
                return
            aplay_bin = shutil.which("aplay")
            _, wav_path = resolve_preset_wav(text, voice_key, self._clips_dir)
            if wav_path is not None and aplay_bin:
                self._run_subproc([aplay_bin, "-q", str(wav_path)])
                return
            espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
            if espeak_bin:
                voice_flag = "cmn" if espeak_bin.endswith("espeak-ng") else "zh"
                self._run_subproc([espeak_bin, "-v", voice_flag, "-s", "158", text])
                return
            if aplay_bin:
                pcm = _build_gentle_chime_pcm()
                self._run_subproc(
                    [aplay_bin, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1"],
                    stdin_bytes=pcm,
                )
            return

        if sys.platform == "darwin" and self._backend_name == "macos-say":
            say_bin = shutil.which("say")
            if say_bin:
                self._run_subproc([say_bin, "-r", "185", text])

    def _run_subproc(self, cmd: list[str], stdin_bytes: bytes | None = None) -> None:
        with self._proc_lock:
            if self._stop_event.is_set():
                return
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._active_proc = proc

        try:
            proc.communicate(input=stdin_bytes, timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None
