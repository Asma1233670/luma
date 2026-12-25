"""Runtime settings, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

load_dotenv()

TZ_FILE = Path("/etc/timezone")
LOCALTIME_FILE = Path("/etc/localtime")
ZONEINFO_DIR = Path("/usr/share/zoneinfo")

# Image/Detection use CLIP-style 512-dim vectors; text entities use 384-dim text embeddings.
# LUMA_EMBED_DIM, if set, overrides every label with one size (legacy mode).
DEFAULT_EMBED_DIMS = {"Image": 512, "Detection": 512, "TextBlock": 384, "Entity": 384}


def _embed_dims() -> dict[str, int]:
    raw = os.getenv("LUMA_EMBED_DIM")
    if raw:
        return {label: int(raw) for label in DEFAULT_EMBED_DIMS}
    return dict(DEFAULT_EMBED_DIMS)


def _known_zone(name: str) -> str | None:
    """An IANA name Python can actually load, or None."""
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return name


def detect_timezone() -> str:
    """The user's timezone: explicit override, then the machine's setting.

    An IANA name (e.g. Africa/Tunis) is used rather than a fixed offset so that
    daylight-saving rules still apply to times like "tomorrow at 3pm".
    """
    for name in (os.getenv("LUMA_TZ"), os.getenv("TZ")):
        if name and (zone := _known_zone(name.lstrip(":"))):
            return zone

    # Debian/WSL normally record the zone in one of these two places.
    if TZ_FILE.is_file():
        if zone := _known_zone(TZ_FILE.read_text(encoding="utf-8").strip()):
            return zone
    if LOCALTIME_FILE.is_symlink():
        try:
            name = LOCALTIME_FILE.resolve().relative_to(ZONEINFO_DIR).as_posix()
        except ValueError:  # symlink points somewhere else
            name = ""
        if zone := _known_zone(name):
            return zone

    return "UTC"  # no usable zone information: at least be consistent


# Tavily accepts a country name to boost local sources. Derive it from the
# detected timezone instead of hardcoding one country.
_TIMEZONE_COUNTRIES = {
    "Africa/Tunis": "tunisia",
    "Africa/Cairo": "egypt",
    "Africa/Casablanca": "morocco",
    "Africa/Algiers": "algeria",
    "Africa/Lagos": "nigeria",
    "Africa/Nairobi": "kenya",
    "Africa/Johannesburg": "south africa",
    "Africa/Accra": "ghana",
    "Africa/Addis_Ababa": "ethiopia",
    "Africa/Dar_es_Salaam": "tanzania",
    "Africa/Kampala": "uganda",
    "Africa/Maputo": "mozambique",
    "Africa/Tripoli": "libya",
    "Africa/Khartoum": "sudan",
    "Africa/Dakar": "senegal",
    "America/New_York": "united states",
    "America/Chicago": "united states",
    "America/Denver": "united states",
    "America/Phoenix": "united states",
    "America/Los_Angeles": "united states",
    "America/Anchorage": "united states",
    "America/Toronto": "canada",
    "America/Vancouver": "canada",
    "America/Halifax": "canada",
    "America/Mexico_City": "mexico",
    "America/Bogota": "colombia",
    "America/Lima": "peru",
    "America/Santiago": "chile",
    "America/Caracas": "venezuela",
    "America/Sao_Paulo": "brazil",
    "America/Argentina/Buenos_Aires": "argentina",
    "Asia/Dubai": "united arab emirates",
    "Asia/Riyadh": "saudi arabia",
    "Asia/Qatar": "qatar",
    "Asia/Kuwait": "kuwait",
    "Asia/Muscat": "oman",
    "Asia/Beirut": "lebanon",
    "Asia/Amman": "jordan",
    "Asia/Baghdad": "iraq",
    "Asia/Tehran": "iran",
    "Asia/Jerusalem": "israel",
    "Asia/Tel_Aviv": "israel",
    "Asia/Istanbul": "turkey",
    "Asia/Tokyo": "japan",
    "Asia/Seoul": "south korea",
    "Asia/Shanghai": "china",
    "Asia/Hong_Kong": "china",
    "Asia/Taipei": "taiwan",
    "Asia/Singapore": "singapore",
    "Asia/Bangkok": "thailand",
    "Asia/Jakarta": "indonesia",
    "Asia/Kolkata": "india",
    "Asia/Calcutta": "india",
    "Asia/Karachi": "pakistan",
    "Asia/Colombo": "sri lanka",
    "Asia/Kathmandu": "nepal",
    "Asia/Dhaka": "bangladesh",
    "Asia/Tashkent": "uzbekistan",
    "Asia/Almaty": "kazakhstan",
    "Asia/Bishkek": "kyrgyzstan",
    "Asia/Dushanbe": "tajikistan",
    "Asia/Ulaanbaatar": "mongolia",
    "Australia/Sydney": "australia",
    "Australia/Melbourne": "australia",
    "Australia/Brisbane": "australia",
    "Australia/Perth": "australia",
    "Pacific/Auckland": "new zealand",
    "Europe/London": "united kingdom",
    "Europe/Dublin": "ireland",
    "Europe/Paris": "france",
    "Europe/Madrid": "spain",
    "Europe/Lisbon": "portugal",
    "Europe/Berlin": "germany",
    "Europe/Rome": "italy",
    "Europe/Amsterdam": "netherlands",
    "Europe/Brussels": "belgium",
    "Europe/Zurich": "switzerland",
    "Europe/Vienna": "austria",
    "Europe/Stockholm": "sweden",
    "Europe/Oslo": "norway",
    "Europe/Copenhagen": "denmark",
    "Europe/Helsinki": "finland",
    "Europe/Warsaw": "poland",
    "Europe/Prague": "czech republic",
    "Europe/Budapest": "hungary",
    "Europe/Bucharest": "romania",
    "Europe/Sofia": "bulgaria",
    "Europe/Zagreb": "croatia",
    "Europe/Belgrade": "serbia",
    "Europe/Athens": "greece",
}


def country_for_timezone(timezone: str) -> str:
    """A Tavily country name for the detected timezone, or empty for no boost."""
    if not timezone:
        return ""
    return _TIMEZONE_COUNTRIES.get(timezone, "")


@dataclass(frozen=True)
class Settings:
    # Zone used to interpret times the user gives without an offset ("tomorrow 3pm").
    timezone: str = field(default_factory=detect_timezone)

    # One model client serves both conversation turns and frame analysis.
    # The omni model hears voice directly, so there is no separate transcription model.
    api_key: str = os.getenv("NVIDIA_API_KEY")
    base_url: str = os.getenv("BASE_URL", "https://integrate.api.nvidia.com/v1")
    model: str = os.getenv("MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
    # Thinking is off by default: it is much faster and picks tools more reliably.
    enable_thinking: bool = os.getenv("LUMA_ENABLE_THINKING", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    db_path: str = os.getenv("LUMA_DB_PATH", "data/luma.relate")
    # Changing these means recreating the vector indexes; bootstrap handles that.
    embed_dims: dict[str, int] = field(default_factory=_embed_dims)

    # ---- visual perception ----
    frames_dir: str = os.getenv("LUMA_FRAMES_DIR", "data/frames")
    detector_model: str = os.getenv(
        "LUMA_DETECTOR_MODEL",
        str(Path(__file__).resolve().parents[1] / "data" / "models" / "yolo11s.onnx"),
    )
    detector_url: str = os.getenv(
        "LUMA_DETECTOR_URL",
        "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11s.onnx",
    )
    detector_size: int = int(os.getenv("LUMA_DETECTOR_SIZE", "640"))
    detector_confidence: float = float(os.getenv("LUMA_DETECTOR_CONFIDENCE", "0.35"))
    detector_iou: float = float(os.getenv("LUMA_DETECTOR_IOU", "0.5"))
    # Live frame stream: how old the newest frame may be before Luma says it cannot see.
    stream_frame_ttl: float = float(os.getenv("LUMA_STREAM_TTL_SECONDS", "8"))

    # ---- spoken answers: local neural TTS (optional) ----
    # Piper runs on the CPU with no API key. The browser and phone fall back to
    # the system voice when the model is missing or speech is disabled.
    tts_enabled: bool = os.getenv("LUMA_TTS_ENABLED", "1").strip().lower() not in {
        "0", "false", "no", "off"
    }
    tts_dir: str = os.getenv("LUMA_TTS_DIR", "data/tts")
    # lessac-medium is the fast compromise on a small CPU; lessac-high is
    # warmer but about twice as slow. Both ship in data/tts when downloaded.
    tts_voice: str = os.getenv("LUMA_TTS_VOICE", "en_US-lessac-medium")
    tts_length_scale: float = float(os.getenv("LUMA_TTS_LENGTH_SCALE", "1.0"))

    # ---- live web search (Tavily) ----
    # One free key, no card. The tool is only added to the agent when a key is
    # configured, so a missing key leaves Luma's behavior unchanged.
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    web_search_enabled: bool = bool(tavily_api_key.strip())
    web_search_timeout: float = float(os.getenv("LUMA_WEB_SEARCH_TIMEOUT", "8"))
    web_search_max_results: int = int(os.getenv("LUMA_WEB_SEARCH_MAX_RESULTS", "5"))
    web_search_cache_seconds: float = float(os.getenv("LUMA_WEB_SEARCH_CACHE_SECONDS", "600"))
    # Derived from the detected timezone when empty; set a Tavily country name
    # (e.g. "tunisia") only if you want to override the automatic choice.
    web_search_country: str = os.getenv("LUMA_WEB_SEARCH_COUNTRY", "").strip().lower()

    # ---- saved identities (local biometrics only) ----
    # Small reference crops live here separately from expiring camera frames.
    identities_dir: str = os.getenv("LUMA_IDENTITIES_DIR", "data/identities")
    face_detector_model: str = os.getenv(
        "LUMA_FACE_DETECTOR_MODEL",
        str(Path(__file__).resolve().parents[1] / "data" / "models" / "face_detection_yunet_2023mar.onnx"),
    )
    face_detector_url: str = os.getenv(
        "LUMA_FACE_DETECTOR_URL",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    )
    face_recognizer_model: str = os.getenv(
        "LUMA_FACE_RECOGNIZER_MODEL",
        str(Path(__file__).resolve().parents[1] / "data" / "models" / "face_recognition_sface_2021dec.onnx"),
    )
    face_recognizer_url: str = os.getenv(
        "LUMA_FACE_RECOGNIZER_URL",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    )
    pet_embedder_model: str = os.getenv(
        "LUMA_PET_EMBEDDER_MODEL",
        str(Path(__file__).resolve().parents[1] / "data" / "models" / "clip_vision_quantized.onnx"),
    )
    pet_embedder_url: str = os.getenv(
        "LUMA_PET_EMBEDDER_URL",
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
    )
    face_confidence: float = float(os.getenv("LUMA_FACE_CONFIDENCE", "0.6"))
    identity_min_face_px: int = int(os.getenv("LUMA_IDENTITY_MIN_FACE_PX", "48"))
    identity_min_pet_px: int = int(os.getenv("LUMA_IDENTITY_MIN_PET_PX", "64"))


settings = Settings()
