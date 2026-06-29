
import os
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Загрузка .env
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass

# ============================================================================
# HuggingFace
# ============================================================================
HF_TOKEN: Optional[str] = os.getenv("HF_TOKEN")

FLORENCE_SPACE = os.getenv("FLORENCE_SPACE", "gokaygokay/Florence-2")
QWEN_SPACE = os.getenv("QWEN_SPACE", "multimodalart/Qwen-Image-Edit-Fast")

# ============================================================================
# PII Model (OpenAI Privacy Filter)
# ============================================================================
PII_MODEL_REPO = os.getenv("PII_MODEL_REPO", "dzanozin/traciora-opf-ru-pii-v6")
PII_CHECKPOINT_DIR = os.getenv(
    "OPF_CHECKPOINT",
    str(Path.home() / ".cache" / "opf" / "traciora-opf-ru-pii-v6")
)
PII_DEVICE = os.getenv("PII_DEVICE", "cpu")
PII_SCORE_THRESHOLD = float(os.getenv("PII_SCORE_THRESHOLD", "0.5"))

QWEN_STEPS = int(os.getenv("QWEN_STEPS", "8"))

# ============================================================================
# Теги PII → Русские названия
# ============================================================================
TAG_TRANSLATION = {
    "PRIVATE_PERSON": "ФИО",
    "PERSON": "ФИО",
    "PER": "ФИО",
    "NAME": "ФИО",
    "PRIVATE_PHONE": "ТЕЛЕФОН",
    "PHONE": "ТЕЛЕФОН",
    "TEL": "ТЕЛЕФОН",
    "PRIVATE_EMAIL": "EMAIL",
    "EMAIL": "EMAIL",
    "MAIL": "EMAIL",
    "PRIVATE_ADDRESS": "АДРЕС",
    "ADDRESS": "АДРЕС",
    "ADDR": "АДРЕС",
    "LOC": "АДРЕС",
    "RU_PASSPORT": "ПАСПОРТ",
    "PASSPORT": "ПАСПОРТ",
    "RU_INN": "ИНН",
    "RU_SNILS": "СНИЛС",
    "RU_OGRN": "ОГРН",
    "RU_DRV_LICENSE": "ВУ",
    "RU_STS": "СТС",
    "RU_OSAGO": "ОСАГО",
    "RU_BANK_ACCOUNT": "СЧЁТ",
    "RU_BIK": "БИК",
    "RU_KPP": "КПП",
    "ACCOUNT_NUMBER": "СЧЁТ",
    "PAYMENT_CARD": "КАРТА",
    "CARD": "КАРТА",
    "BANK_CARD": "КАРТА",
    "IBAN": "IBAN",
    "RU_VIN": "VIN",
    "VEHICLE_PLATE": "НОМЕР АВТО",
    "IP_ADDRESS": "IP",
    "SECRET": "СЕКРЕТ",
    "DOC": "ДОКУМЕНТ",
    "DATE": "ДАТА",
    "BIRTH": "ДАТА РОЖДЕНИЯ",
    "ORG": "ОРГАНИЗАЦИЯ",
}

# ============================================================================
# Валидация
# ============================================================================
def validate_config():
    """Проверяет конфигурацию и возвращает предупреждения"""
    warnings = []
    
    if not HF_TOKEN:
        warnings.append(
            "⚠️  HF_TOKEN не установлен! "
            "Создайте .env файл: cp .env.example .env"
        )
    
    # Проверяем доступность opf
    try:
        import opf
        logger.info(f"✅ OPF доступен: {opf.__version__ if hasattr(opf, '__version__') else 'OK'}")
    except ImportError:
        warnings.append(
            "⚠️  OPF не установлен! Выполните:\n"
            "   pip install 'opf @ git+https://github.com/openai/privacy-filter.git@f7f00ca'"
        )
    
    return warnings

_warnings = validate_config()
for w in _warnings:
    logger.warning(w)