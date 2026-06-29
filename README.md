# PII Redactor

Маскирует персональные данные в **скриншотах, TXT и DOCX** и заменяет их на метки `[ФИО]`, `[ТЕЛЕФОН]`, `[EMAIL]`, `[АДРЕС]` и т.п.

## Поддерживаемые форматы

| Вход | Выход | Что происходит |
|---|---|---|
| `.png` / `.jpg` / `.webp` / `.bmp` | то же | OCR + распознавание PII + закраска фона + маски поверх |
| `.txt` | `.txt` | распознавание PII + замена на маски в строке |
| `.docx` | `.docx` | распознавание PII  + замена; **форматирование сохраняется** |

## Конвейер (для изображений)

```
[Скриншот] → Florence-2 (HF Space) → OCR + координаты
           → traciora-pii (локально через OPF) → классификация PII
           → Qwen-Image-Edit (HF Space) → чистый фон
           → Pillow → маски [ФИО]/[ТЕЛЕФОН]/...
[Финальный PNG]
```

## Конвейер (для TXT/DOCX)

```
[Документ] → OPF traciora → находит PII части текста (слова)
          → замена персональных данных  на [ФИО]/[ТЕЛЕФОН]/... в исходном тексте
[Документ без PII, формат сохранён]
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS/WSL
# .venv\Scripts\activate.bat        # Windows cmd
pip install -r requirements.txt
# Если нет GPU — поставить CPU-only torch:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

При первом запуске скачается чекпойнт PII-модели (`~2.8 GB`)
в `~/.cache/opf/traciora-opf-ru-pii-v6/`. Дальше — оффлайн.





## 🚀 Быстрая установка

```bash
# 1. Клонируем репозиторий
git clone https://github.com/yourusername/pii-redactor.git
cd pii-redactor

# 2. Создаём виртуальное окружение
python -m venv venv

# 3. Активируем
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 4. Устанавливаем PyTorch (CPU версия)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 5. Устанавливаем остальные зависимости
pip install -r requirements.txt


## Запуск

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
python -m project.orchestrator input.png output.png
python -m project.orchestrator input.txt  output.txt    # текст
python -m project.orchestrator  input.docx output.docx   # Word, формат сохранится
```

Формат определяется по расширению автоматически.

Опции:
- `--hf-token`  — токен, если не задана env-переменная.
- `--debug`     — подробный лог.

Переключатели окружения (см. `config.py`):
- `FLORENCE_SPACE` — по умолчанию `gokaygokay/Florence-2`.
- `QWEN_SPACE`    — по умолчанию `multimodalart/Qwen-Image-Edit-Fast`.
- `PII_MODEL`     — по умолчанию `dzanozin/traciora-opf-ru-pii-v6`.
- `PII_SCORE_THRESHOLD` — порог уверенности NER (по умолчанию 0.5).
- `QWEN_STEPS`    — шагов Qwen-Image-Edit (по умолчанию 8 для Fast-варианта).

## Тестовый скриншот

```bash
python tests/make_test_image.py tests/sample.png
python orchestrator.py tests/sample.png out.png
```

## Замечания

- HF Spaces — публичные и иногда уходят в очередь или падают.
  Если Qwen Space недоступен, конвейер всё равно отдаст результат — будет
  использована локальная заглушка (средний цвет соседних пикселей).
- traciora-модель грузится локально при первом запуске (~500 MB в кэше
  `~/.cache/huggingface/hub/`).
- Florence-2 Space возвращает координаты текста; PII NER даёт типы PII;
  Qwen рисует чистый фон; Pillow добавляет плашки.
