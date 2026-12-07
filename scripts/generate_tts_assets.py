"""在 Mac 开发端离线预生成温和中文语音包（data/tts_clips/*.wav，不入 Git，随 sync.sh 上板）。"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.wellness.rules import OFFLINE_VOICE_PRESETS  # noqa: E402

PREFERRED_MAC_VOICES = ("Tingting", "Ting-Ting", "Meijia", "Sinji")


def _detect_mac_zh_voice() -> str | None:
    if sys.platform != "darwin" or not shutil.which("say") or not shutil.which("afconvert"):
        return None
    try:
        proc = subprocess.run(
            ["say", "-v", "?"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return None

    available: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if parts:
            available.add(parts[0])

    for candidate in PREFERRED_MAC_VOICES:
        if candidate in available:
            return candidate
    return None


def _compute_manifest(voice_name: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, text in sorted(OFFLINE_VOICE_PRESETS.items()):
        digest = hashlib.sha256(f"{voice_name}|{text}".encode()).hexdigest()[:16]
        result[key] = digest
    return result


def generate_clips(out_dir: Path | None = None) -> int:
    target_dir = out_dir or (PROJECT_ROOT / "data" / "tts_clips")
    voice = _detect_mac_zh_voice()
    if voice is None:
        print(
            "[离线语音包] 当前环境无 macOS 中文语音合成工具，跳过预生成（运行时自动使用兜底语音）。"
        )
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "manifest.json"
    expected_manifest = _compute_manifest(voice)

    existing_manifest: dict[str, str] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            existing_manifest = {}

    all_up_to_date = existing_manifest == expected_manifest and all(
        (target_dir / f"{key}.wav").is_file() for key in expected_manifest
    )
    if all_up_to_date:
        print(f"[离线语音包] {len(expected_manifest)} 条温和中文语音已是最新，跳过生成。")
        return 0

    print(
        f"[离线语音包] 正在使用 macOS 语音 [{voice}] 合成 {len(OFFLINE_VOICE_PRESETS)} 条离线提示音..."
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for key, text in sorted(OFFLINE_VOICE_PRESETS.items()):
            aiff_path = tmp_dir / f"{key}.aiff"
            wav_path = target_dir / f"{key}.wav"
            subprocess.run(
                ["say", "-v", voice, "-r", "180", "-o", str(aiff_path), text],
                check=True,
                timeout=15.0,
            )
            subprocess.run(
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(aiff_path),
                    str(wav_path),
                ],
                check=True,
                timeout=15.0,
            )

    manifest_path.write_text(
        json.dumps(expected_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    total_kb = sum((target_dir / f"{k}.wav").stat().st_size for k in expected_manifest) / 1024.0
    print(f"[离线语音包] 生成完成 -> {target_dir}（共 {total_kb:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(generate_clips())
