from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    stt_api_key: str
    tts_api_key: str
    log_dir: Path
    allowed_test_numbers: tuple[str, ...]


def load_settings(base_dir: Path = Path(__file__).resolve().parent) -> Settings:
    raw_nums = os.getenv("ALLOWED_TEST_NUMBERS", "")
    allowed = tuple(n.strip() for n in raw_nums.split(",") if n.strip())
    log_dir = base_dir / os.getenv("LOG_DIR", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        stt_api_key=os.getenv("STT_API_KEY", ""),
        tts_api_key=os.getenv("TTS_API_KEY", ""),
        log_dir=log_dir,
        allowed_test_numbers=allowed,
    )
