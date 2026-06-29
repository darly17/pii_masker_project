"""
PII Redactor - Automatic detection and masking of personal data.

Основные возможности:
- OCR распознавание текста на изображениях
- Обнаружение персональных данных (PII)
- Inpainting (восстановление фона)
- Обработка текстовых документов
"""

from .orchestrator import PIIMaskingOrchestrator
from .config import TAG_TRANSLATION, validate_config

__version__ = "1.0.0"
__author__ = "Darya Putsiata"
__all__ = [
    "PIIMaskingOrchestrator",
    "TAG_TRANSLATION",
    "validate_config",
]