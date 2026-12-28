# -*- coding: utf-8 -*-
"""
统一配置管理
ASR语音识别配置选项
"""

import math
import os
import sys
from typing import Optional
from pathlib import Path


OFFLINE_MAX_SECONDS = 60


class Settings:
    """统一应用配置类"""

    # 应用信息
    APP_NAME: str = "AsrServe"
    APP_VERSION: str = "1.0.5"
    APP_DESCRIPTION: str = "R2T2 offline and realtime speech recognition"

    # 服务器配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # 鉴权配置
    API_KEY: Optional[str] = None  # 从环境变量API_KEY读取，如果为None则鉴权可选
    API_KEYS: dict[str, str] = {}  # 多租户鉴权，格式: tenant_a:token_a,tenant_b:token_b

    # 设备配置
    DEVICE: str = "cpu" if sys.platform == "darwin" else "cuda:0"
    R2T2_CPU_THREADS: int = 8
    ALIGNMENT_MODE: str = "forced"
    # 可选显存上限（GB），0 表示不限制；在 48G L20 上设为 24 可精确模拟 24G A5000 显存预算
    GPU_VRAM_BUDGET_GB: float = 0.0

    # 路径配置
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    TEMP_DIR: str = "temp"
    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = str(BASE_DIR / "logs" / "asrserve.log")
    LOG_MAX_BYTES: int = 20 * 1024 * 1024  # 20MB
    LOG_BACKUP_COUNT: int = 50  # 保留50个备份文件

    NEMOTRON_MODEL_PATH: str = str(BASE_DIR / "models/nemotron-3-diarization")
    PUNCTUATION_MODEL_PATH: str = str(
        BASE_DIR / "models/modelscope/hub/models/iic"
        / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
    )
    R2T2_URL: str = ""
    R2T2_INTERNAL_TOKEN: str = ""
    # 实时语音配置
    REALTIME_VAD_MODE: str = "auto"  # auto | silero | rms
    REALTIME_VAD_MODEL_PATH: str = str(BASE_DIR / "models/vad/silero_vad.jit")
    REALTIME_VAD_THRESHOLD: float = 0.5
    REALTIME_VAD_MIN_SILENCE_MS: int = 320
    REALTIME_MAX_SESSION_SECONDS: int = 3600  # 0 表示不限制单连接时长
    ASR_DEFAULT_HOTWORDS: str = ""  # 可选全局默认热词（逗号分隔，实时+离线自动生效）

    # 音频处理配置
    MAX_AUDIO_SIZE: int = 2048 * 1024 * 1024  # 2GB

    # 音频分段配置
    MAX_SEGMENT_SEC: float = float(OFFLINE_MAX_SECONDS)
    OFFLINE_MAX_CONCURRENT_REQUESTS: int = 1 if sys.platform == "darwin" else 2
    OFFLINE_NO_DIARIZATION_SEGMENTER: str = "nemotron"

    # 离线异步任务配置（内置 SQLite + 定时清理）
    JOB_DB_PATH: str = str(BASE_DIR / "data" / "asr_jobs.db")
    JOB_STORAGE_DIR: str = str(BASE_DIR / "data" / "job_files")
    JOB_MAX_WORKERS: int = 1 if sys.platform == "darwin" else 2
    JOB_RETENTION_HOURS: float = 168.0  # 默认保留 7 天（168 小时）
    JOB_MAX_COMPLETED_RECORDS: int = 1000000
    JOB_CLEANUP_INTERVAL_SECONDS: int = 300
    JOB_WEBHOOK_TIMEOUT_SECONDS: float = 10.0
    JOB_WEBHOOK_SECRET: str = ""

    # 翻译模块配置（默认 OpenAI 兼容协议直连内网外部大模型，如 Qwen4-25B-A3B）
    TRANSLATION_ENABLED: bool = True
    TRANSLATION_API_BASE: str = ""  # 例如 http://192.168.2.xxx:8000/v1
    TRANSLATION_API_KEY: str = ""
    TRANSLATION_MODEL: str = "qwen4-25b-a3b"
    TRANSLATION_TIMEOUT_SECONDS: float = 30.0
    TRANSLATION_DISABLE_THINKING: bool = True
    TRANSLATION_MAX_CONCURRENCY: int = 8

    # TTS 模块配置（单容器双 venv 子进程 Fun-CosyVoice3-0.5B-2512）
    ENABLE_TTS: bool = False
    TTS_URL: str = ""  # 单容器内默认由 entrypoint 注入 http://127.0.0.1:8003
    TTS_INTERNAL_TOKEN: str = ""
    TTS_MODEL_PATH: str = str(BASE_DIR / "models/tts/Fun-CosyVoice3-0.5B-2512")
    TTS_GPU_MEMORY_FRACTION: float = 0.22
    TTS_DEFAULT_VOICE: str = ""
    TTS_TIMEOUT_SECONDS: float = 120.0
    TTS_MAX_CONCURRENT_REQUESTS: int = 2
    TTS_AUTO_PROSODY_DEFAULT: bool = False

    # 音色库与双人谈话音色提取配置
    VOICE_DB_PATH: str = str(BASE_DIR / "data" / "voices.db")
    VOICE_STORAGE_DIR: str = str(BASE_DIR / "data" / "voices")
    VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD: float = 0.85
    VOICE_EXTRACT_STAGING_TTL_HOURS: float = 24.0

    # Jev 音频研判模块配置（单容器隔离 venv 子进程 Qwen-Audio-3.1-Jev-Tiny，或外接独立服务）
    ENABLE_JEV: bool = False
    JEV_URL: str = ""  # 单容器内默认由 entrypoint 注入 http://127.0.0.1:8004
    JEV_INTERNAL_TOKEN: str = ""
    JEV_MODEL_PATH: str = str(BASE_DIR / "models/jev/Qwen-Audio-3.1-Jev-Tiny")
    JEV_MODEL_VARIANT: str = "qwen-audio-3.1-jev-tiny"
    JEV_GPU_MEMORY_FRACTION: float = 0.14
    JEV_TIMEOUT_SECONDS: float = 30.0
    JEV_MAX_CONCURRENT_REQUESTS: int = 4

    # 智能语音监测与风险研判配置（SQLite + 证据片段留存 + 异步 Webhook 联动）
    MONITOR_DB_PATH: str = str(BASE_DIR / "data" / "monitor.db")
    MONITOR_STORAGE_DIR: str = str(BASE_DIR / "data" / "monitor_alerts")
    MONITOR_SEED_DEFAULT_KEYWORDS: bool = True
    MONITOR_WEBHOOK_URL: str = ""
    MONITOR_WEBHOOK_SECRET: str = ""
    MONITOR_WEBHOOK_TIMEOUT_SECONDS: float = 10.0
    MONITOR_ALERT_COOLDOWN_SECONDS: float = 15.0
    MONITOR_ALERT_RETENTION_HOURS: float = 720.0  # 默认留存 30 天
    MONITOR_MAX_ALERTS: int = 100000

    def __init__(self) -> None:
        """从环境变量读取配置"""
        self._load_from_env()
        self._ensure_directories()

    def _load_from_env(self) -> None:
        """从环境变量加载配置"""
        # 服务器配置
        self.HOST = os.getenv("HOST", self.HOST)
        self.PORT = int(os.getenv("PORT", str(self.PORT)))
        self.DEBUG = os.getenv("DEBUG", "false").lower() == "true"

        # 日志配置
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", self.LOG_LEVEL)
        self.LOG_FILE = os.getenv("LOG_FILE", self.LOG_FILE)
        self.LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", str(self.LOG_MAX_BYTES)))
        self.LOG_BACKUP_COUNT = int(
            os.getenv("LOG_BACKUP_COUNT", str(self.LOG_BACKUP_COUNT))
        )

        # 鉴权配置：空值/空白统一视为未配置
        self.API_KEY = (os.getenv("API_KEY") or "").strip() or None
        self.API_KEYS = self._parse_api_keys(os.getenv("API_KEYS", ""))

        # 设备配置
        self.DEVICE = os.getenv("DEVICE", self.DEVICE)
        self.ALIGNMENT_MODE = os.getenv("ALIGNMENT_MODE", self.ALIGNMENT_MODE)
        if self.ALIGNMENT_MODE not in {"uniform", "forced"}:
            raise ValueError("ALIGNMENT_MODE must be uniform or forced")
        self.R2T2_CPU_THREADS = int(
            os.getenv("R2T2_CPU_THREADS", str(self.R2T2_CPU_THREADS))
        )
        if self.R2T2_CPU_THREADS < 1:
            raise ValueError("R2T2_CPU_THREADS must be greater than zero")

        self.GPU_VRAM_BUDGET_GB = float(
            os.getenv("GPU_VRAM_BUDGET_GB", str(self.GPU_VRAM_BUDGET_GB))
        )
        if (
            not math.isfinite(self.GPU_VRAM_BUDGET_GB)
            or self.GPU_VRAM_BUDGET_GB < 0
        ):
            raise ValueError("GPU_VRAM_BUDGET_GB must be non-negative")

        self.NEMOTRON_MODEL_PATH = os.path.expanduser(
            os.getenv("NEMOTRON_MODEL_PATH", self.NEMOTRON_MODEL_PATH)
        )
        self.R2T2_URL = os.getenv("R2T2_URL", "").strip().rstrip("/")
        self.R2T2_INTERNAL_TOKEN = os.getenv("R2T2_INTERNAL_TOKEN", "").strip()
        self.ASR_DEFAULT_HOTWORDS = os.getenv(
            "ASR_DEFAULT_HOTWORDS", self.ASR_DEFAULT_HOTWORDS
        ).strip()

        # 音频处理配置
        # 支持简化格式：纯数字表示MB，或带单位（如 2048MB, 2GB）
        max_audio_size_str = os.getenv("MAX_AUDIO_SIZE")
        if max_audio_size_str:
            self.MAX_AUDIO_SIZE = self._parse_size(max_audio_size_str)

        self.MAX_SEGMENT_SEC = float(
            os.getenv("MAX_SEGMENT_SEC", str(self.MAX_SEGMENT_SEC))
        )
        if (
            not math.isfinite(self.MAX_SEGMENT_SEC)
            or not 0 < self.MAX_SEGMENT_SEC <= OFFLINE_MAX_SECONDS
        ):
            raise ValueError(
                f"MAX_SEGMENT_SEC must be greater than zero and at most {OFFLINE_MAX_SECONDS}"
            )

        default_offline_concurrency = 1 if self.DEVICE == "cpu" else 2
        self.OFFLINE_MAX_CONCURRENT_REQUESTS = int(
            os.getenv(
                "OFFLINE_MAX_CONCURRENT_REQUESTS", str(default_offline_concurrency)
            )
        )
        if not 1 <= self.OFFLINE_MAX_CONCURRENT_REQUESTS <= 16:
            raise ValueError(
                "OFFLINE_MAX_CONCURRENT_REQUESTS must be between 1 and 16"
            )

        self.OFFLINE_NO_DIARIZATION_SEGMENTER = (
            os.getenv(
                "OFFLINE_NO_DIARIZATION_SEGMENTER",
                self.OFFLINE_NO_DIARIZATION_SEGMENTER,
            )
            .strip()
            .lower()
        )
        if self.OFFLINE_NO_DIARIZATION_SEGMENTER not in {"nemotron", "vad"}:
            raise ValueError(
                "OFFLINE_NO_DIARIZATION_SEGMENTER must be nemotron or vad"
            )

        self.JOB_DB_PATH = os.path.expanduser(
            os.getenv("JOB_DB_PATH", self.JOB_DB_PATH)
        )
        self.JOB_STORAGE_DIR = os.path.expanduser(
            os.getenv("JOB_STORAGE_DIR", self.JOB_STORAGE_DIR)
        )
        self.JOB_MAX_WORKERS = int(
            os.getenv("JOB_MAX_WORKERS", str(self.OFFLINE_MAX_CONCURRENT_REQUESTS))
        )
        if not 1 <= self.JOB_MAX_WORKERS <= 16:
            raise ValueError("JOB_MAX_WORKERS must be between 1 and 16")
        self.JOB_RETENTION_HOURS = float(
            os.getenv("JOB_RETENTION_HOURS", str(self.JOB_RETENTION_HOURS))
        )
        if not math.isfinite(self.JOB_RETENTION_HOURS) or self.JOB_RETENTION_HOURS < 0:
            raise ValueError("JOB_RETENTION_HOURS must be non-negative")
        self.JOB_MAX_COMPLETED_RECORDS = int(
            os.getenv(
                "JOB_MAX_COMPLETED_RECORDS", str(self.JOB_MAX_COMPLETED_RECORDS)
            )
        )
        if self.JOB_MAX_COMPLETED_RECORDS < 0:
            raise ValueError("JOB_MAX_COMPLETED_RECORDS must be non-negative")
        self.JOB_CLEANUP_INTERVAL_SECONDS = int(
            os.getenv(
                "JOB_CLEANUP_INTERVAL_SECONDS",
                str(self.JOB_CLEANUP_INTERVAL_SECONDS),
            )
        )
        if self.JOB_CLEANUP_INTERVAL_SECONDS < 5:
            raise ValueError("JOB_CLEANUP_INTERVAL_SECONDS must be at least 5")
        self.JOB_WEBHOOK_TIMEOUT_SECONDS = float(
            os.getenv(
                "JOB_WEBHOOK_TIMEOUT_SECONDS",
                str(self.JOB_WEBHOOK_TIMEOUT_SECONDS),
            )
        )
        self.JOB_WEBHOOK_SECRET = os.getenv(
            "JOB_WEBHOOK_SECRET", self.JOB_WEBHOOK_SECRET
        ).strip()

        self.REALTIME_VAD_MODE = (
            os.getenv("REALTIME_VAD_MODE", self.REALTIME_VAD_MODE).strip().lower()
        )
        if self.REALTIME_VAD_MODE not in {"auto", "silero", "rms"}:
            raise ValueError("REALTIME_VAD_MODE must be auto, silero, or rms")
        self.REALTIME_VAD_MODEL_PATH = os.path.expanduser(
            os.getenv("REALTIME_VAD_MODEL_PATH", self.REALTIME_VAD_MODEL_PATH)
        )
        self.REALTIME_VAD_THRESHOLD = float(
            os.getenv("REALTIME_VAD_THRESHOLD", str(self.REALTIME_VAD_THRESHOLD))
        )
        if not 0.05 <= self.REALTIME_VAD_THRESHOLD <= 0.95:
            raise ValueError("REALTIME_VAD_THRESHOLD must be between 0.05 and 0.95")
        self.REALTIME_VAD_MIN_SILENCE_MS = int(
            os.getenv(
                "REALTIME_VAD_MIN_SILENCE_MS", str(self.REALTIME_VAD_MIN_SILENCE_MS)
            )
        )
        if not 100 <= self.REALTIME_VAD_MIN_SILENCE_MS <= 10000:
            raise ValueError(
                "REALTIME_VAD_MIN_SILENCE_MS must be between 100 and 10000"
            )
        self.REALTIME_MAX_SESSION_SECONDS = int(
            os.getenv(
                "REALTIME_MAX_SESSION_SECONDS",
                str(self.REALTIME_MAX_SESSION_SECONDS),
            )
        )
        if self.REALTIME_MAX_SESSION_SECONDS < 0:
            raise ValueError("REALTIME_MAX_SESSION_SECONDS must be non-negative")

        # 翻译模块配置
        self.TRANSLATION_ENABLED = (
            os.getenv("TRANSLATION_ENABLED", "true").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self.TRANSLATION_API_BASE = (
            os.getenv("TRANSLATION_API_BASE", self.TRANSLATION_API_BASE)
            .strip()
            .rstrip("/")
        )
        self.TRANSLATION_API_KEY = os.getenv(
            "TRANSLATION_API_KEY", self.TRANSLATION_API_KEY
        ).strip()
        self.TRANSLATION_MODEL = (
            os.getenv("TRANSLATION_MODEL", self.TRANSLATION_MODEL).strip()
            or "qwen4-25b-a3b"
        )
        self.TRANSLATION_TIMEOUT_SECONDS = float(
            os.getenv(
                "TRANSLATION_TIMEOUT_SECONDS", str(self.TRANSLATION_TIMEOUT_SECONDS)
            )
        )
        self.TRANSLATION_DISABLE_THINKING = (
            os.getenv("TRANSLATION_DISABLE_THINKING", "true").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self.TRANSLATION_MAX_CONCURRENCY = int(
            os.getenv(
                "TRANSLATION_MAX_CONCURRENCY", str(self.TRANSLATION_MAX_CONCURRENCY)
            )
        )
        if not 1 <= self.TRANSLATION_MAX_CONCURRENCY <= 64:
            raise ValueError("TRANSLATION_MAX_CONCURRENCY must be between 1 and 64")

        # TTS 模块配置
        self.ENABLE_TTS = (
            os.getenv("ENABLE_TTS", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self.TTS_URL = os.getenv("TTS_URL", self.TTS_URL).strip().rstrip("/")
        self.TTS_INTERNAL_TOKEN = os.getenv(
            "TTS_INTERNAL_TOKEN", self.TTS_INTERNAL_TOKEN
        ).strip()
        self.TTS_MODEL_PATH = os.path.expanduser(
            os.getenv("TTS_MODEL_PATH", self.TTS_MODEL_PATH)
        )
        self.TTS_GPU_MEMORY_FRACTION = float(
            os.getenv("TTS_GPU_MEMORY_FRACTION", str(self.TTS_GPU_MEMORY_FRACTION))
        )
        if not 0.05 <= self.TTS_GPU_MEMORY_FRACTION <= 0.95:
            raise ValueError("TTS_GPU_MEMORY_FRACTION must be between 0.05 and 0.95")
        self.TTS_DEFAULT_VOICE = os.getenv(
            "TTS_DEFAULT_VOICE", self.TTS_DEFAULT_VOICE
        ).strip()
        self.TTS_TIMEOUT_SECONDS = float(
            os.getenv("TTS_TIMEOUT_SECONDS", str(self.TTS_TIMEOUT_SECONDS))
        )
        self.TTS_MAX_CONCURRENT_REQUESTS = int(
            os.getenv(
                "TTS_MAX_CONCURRENT_REQUESTS", str(self.TTS_MAX_CONCURRENT_REQUESTS)
            )
        )
        if not 1 <= self.TTS_MAX_CONCURRENT_REQUESTS <= 16:
            raise ValueError("TTS_MAX_CONCURRENT_REQUESTS must be between 1 and 16")
        self.TTS_AUTO_PROSODY_DEFAULT = (
            os.getenv("TTS_AUTO_PROSODY_DEFAULT", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )

        # 音色库配置
        self.VOICE_DB_PATH = os.path.expanduser(
            os.getenv("VOICE_DB_PATH", self.VOICE_DB_PATH)
        )
        self.VOICE_STORAGE_DIR = os.path.expanduser(
            os.getenv("VOICE_STORAGE_DIR", self.VOICE_STORAGE_DIR)
        )
        self.VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD = float(
            os.getenv(
                "VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD",
                str(self.VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD),
            )
        )
        if not 0.5 <= self.VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD <= 1.0:
            raise ValueError(
                "VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD must be between 0.5 and 1.0"
            )
        self.VOICE_EXTRACT_STAGING_TTL_HOURS = float(
            os.getenv(
                "VOICE_EXTRACT_STAGING_TTL_HOURS",
                str(self.VOICE_EXTRACT_STAGING_TTL_HOURS),
            )
        )

        # Jev 音频研判模块配置
        self.ENABLE_JEV = (
            os.getenv("ENABLE_JEV", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self.JEV_URL = os.getenv("JEV_URL", self.JEV_URL).strip().rstrip("/")
        self.JEV_INTERNAL_TOKEN = os.getenv(
            "JEV_INTERNAL_TOKEN", self.JEV_INTERNAL_TOKEN
        ).strip()
        self.JEV_MODEL_PATH = os.path.expanduser(
            os.getenv("JEV_MODEL_PATH", self.JEV_MODEL_PATH)
        )
        self.JEV_MODEL_VARIANT = (
            os.getenv("JEV_MODEL_VARIANT", self.JEV_MODEL_VARIANT).strip()
            or "qwen-audio-3.1-jev-tiny"
        )
        self.JEV_GPU_MEMORY_FRACTION = float(
            os.getenv("JEV_GPU_MEMORY_FRACTION", str(self.JEV_GPU_MEMORY_FRACTION))
        )
        if not 0.05 <= self.JEV_GPU_MEMORY_FRACTION <= 0.95:
            raise ValueError("JEV_GPU_MEMORY_FRACTION must be between 0.05 and 0.95")
        self.JEV_TIMEOUT_SECONDS = float(
            os.getenv("JEV_TIMEOUT_SECONDS", str(self.JEV_TIMEOUT_SECONDS))
        )
        if not math.isfinite(self.JEV_TIMEOUT_SECONDS) or self.JEV_TIMEOUT_SECONDS <= 0:
            raise ValueError("JEV_TIMEOUT_SECONDS must be positive")
        self.JEV_MAX_CONCURRENT_REQUESTS = int(
            os.getenv(
                "JEV_MAX_CONCURRENT_REQUESTS", str(self.JEV_MAX_CONCURRENT_REQUESTS)
            )
        )
        if not 1 <= self.JEV_MAX_CONCURRENT_REQUESTS <= 32:
            raise ValueError("JEV_MAX_CONCURRENT_REQUESTS must be between 1 and 32")

        # 智能语音监测与风险研判配置
        self.MONITOR_DB_PATH = os.path.expanduser(
            os.getenv("MONITOR_DB_PATH", self.MONITOR_DB_PATH)
        )
        self.MONITOR_STORAGE_DIR = os.path.expanduser(
            os.getenv("MONITOR_STORAGE_DIR", self.MONITOR_STORAGE_DIR)
        )
        self.MONITOR_SEED_DEFAULT_KEYWORDS = (
            os.getenv("MONITOR_SEED_DEFAULT_KEYWORDS", "true").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self.MONITOR_WEBHOOK_URL = os.getenv(
            "MONITOR_WEBHOOK_URL", self.MONITOR_WEBHOOK_URL
        ).strip()
        self.MONITOR_WEBHOOK_SECRET = os.getenv(
            "MONITOR_WEBHOOK_SECRET", self.MONITOR_WEBHOOK_SECRET
        ).strip()
        self.MONITOR_WEBHOOK_TIMEOUT_SECONDS = float(
            os.getenv(
                "MONITOR_WEBHOOK_TIMEOUT_SECONDS",
                str(self.MONITOR_WEBHOOK_TIMEOUT_SECONDS),
            )
        )
        self.MONITOR_ALERT_COOLDOWN_SECONDS = float(
            os.getenv(
                "MONITOR_ALERT_COOLDOWN_SECONDS",
                str(self.MONITOR_ALERT_COOLDOWN_SECONDS),
            )
        )
        if (
            not math.isfinite(self.MONITOR_ALERT_COOLDOWN_SECONDS)
            or self.MONITOR_ALERT_COOLDOWN_SECONDS < 0
        ):
            raise ValueError("MONITOR_ALERT_COOLDOWN_SECONDS must be non-negative")
        self.MONITOR_ALERT_RETENTION_HOURS = float(
            os.getenv(
                "MONITOR_ALERT_RETENTION_HOURS",
                str(self.MONITOR_ALERT_RETENTION_HOURS),
            )
        )
        if (
            not math.isfinite(self.MONITOR_ALERT_RETENTION_HOURS)
            or self.MONITOR_ALERT_RETENTION_HOURS < 0
        ):
            raise ValueError("MONITOR_ALERT_RETENTION_HOURS must be non-negative")
        self.MONITOR_MAX_ALERTS = int(
            os.getenv("MONITOR_MAX_ALERTS", str(self.MONITOR_MAX_ALERTS))
        )
        if self.MONITOR_MAX_ALERTS < 0:
            raise ValueError("MONITOR_MAX_ALERTS must be non-negative")

    @staticmethod
    def _parse_api_keys(raw: str) -> dict[str, str]:
        """解析多租户 API_KEYS，支持 'tenant:token,tenant2:token2' 或 'token1,token2'。"""
        result: dict[str, str] = {}
        if not raw or not raw.strip():
            return result
        for idx, entry in enumerate(raw.split(","), 1):
            item = entry.strip()
            if not item:
                continue
            if ":" in item:
                tenant, token = item.split(":", 1)
                tenant = tenant.strip() or f"tenant_{idx}"
                token = token.strip()
            else:
                tenant, token = f"tenant_{idx}", item
            if token:
                result[token] = tenant
        return result

    def _parse_size(self, size_str: str) -> int:
        """解析带单位的大小字符串

        支持格式：
        - 纯数字：视为 MB（如 2048 = 2048MB = 2147483648 bytes）
        - 带单位：如 2GB, 2048MB, 1.5GB
        """
        size_str = size_str.strip().upper()

        # 如果纯数字，视为 MB
        if size_str.isdigit():
            return int(size_str) * 1024 * 1024

        # 带单位的处理
        if size_str.endswith("GB"):
            return int(float(size_str[:-2]) * 1024 * 1024 * 1024)
        elif size_str.endswith("MB"):
            return int(float(size_str[:-2]) * 1024 * 1024)
        elif size_str.endswith("KB"):
            return int(float(size_str[:-2]) * 1024)
        else:
            # 默认视为字节
            return int(size_str)

    def _ensure_directories(self) -> None:
        """确保必需的目录存在"""
        os.makedirs(self.TEMP_DIR, exist_ok=True)

    @property
    def docs_url(self) -> Optional[str]:
        """获取文档URL"""
        return "/docs"

    @property
    def redoc_url(self) -> Optional[str]:
        """获取ReDoc URL"""
        return "/redoc"


# 全局配置实例
settings = Settings()
