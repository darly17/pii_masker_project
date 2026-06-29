import argparse
import json
import logging
import os
import re
import sys
import tempfile
import time
from typing import List, Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

import config

logger = logging.getLogger("pii-redactor")

def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class PIIMaskingOrchestrator:
    def __init__(self, hf_token: Optional[str] = None) -> None:
        self.hf_token = hf_token or config.HF_TOKEN
        self._ocr_client = None
        self._implimmentation_model_client = None
        self._ner_pipeline = None

    def _require_token(self, reason: str) -> str:
        if not self.hf_token:
            raise ValueError(
                f"HF_TOKEN не задан, но требуется: {reason}. "
                "Установите переменную HF_TOKEN или передайте --hf-token."
            )
        return self.hf_token

    def _ocr_model(self):
        if self._ocr_client is None:
            from gradio_client import Client
            token = self._require_token("вызов Florence Space")
            logger.info("Подключение к Florence Space %s ...", config.FLORENCE_SPACE)
            self._ocr_client = Client(config.FLORENCE_SPACE, token=token, verbose=False)
        return self._ocr_client

    def _run_ocr(self, image_path: str, image_size: Tuple[int, int]) -> List[Dict]:
        """Шаг 1: OCR с координатами.
        """
        from gradio_client import handle_file
        logger.info("[Шаг 1/4]  OCR with Region...")
        try:
            client = self._ocr_model()
            result = client.predict(
                image=handle_file(image_path),
                task_prompt="OCR with Region",
                text_input=None,
                model_id="microsoft/Florence-2-large",
                api_name="/process_image",
            )
            raw_text = result[0] if isinstance(result, (list, tuple)) else result
            logger.debug("Model raw output: %s", str(raw_text)[:500])
            regions = self._parse_model_ocr_output(raw_text, image_size)
            if regions:
                return regions
            logger.warning("Модель вернула пустой результат, переключение на EasyOCR.")
        except Exception as e:
            msg = str(e)
            if "ZeroGPU" in msg or "quota" in msg.lower():
                logger.warning(
                    "Модель: исчерпана ZeroGPU квота, переключение на локальный EasyOCR. (%s)",
                    msg[:200],
                )
            else:
                logger.warning(
                    "Модель недоступна (%s: %s), переключение на EasyOCR.",
                    type(e).__name__, msg[:200],
                )
        return self._run_easyocr(image_path)

    def _run_easyocr(self, image_path: str) -> List[Dict]:
        """Локальный OCR через EasyOCR"""
        import easyocr
        if not hasattr(self, "_easyocr_reader") or self._easyocr_reader is None:
            logger.info(" EasyOCR (ru+en, CPU) — первый раз ~150 MB...")
            self._easyocr_reader = easyocr.Reader(["ru", "en"], gpu=False, verbose=False)
        # detail=1 → возвращает (bbox, text, conf), bbox = 4 точки в порядке TL, TR, BR, BL
        raw = self._easyocr_reader.readtext(image_path, detail=1, paragraph=False)
        regions: List[Dict] = []
        for bbox, text, conf in raw:
            if not text or not text.strip():
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x_min, y_min = int(min(xs)), int(min(ys))
            x_max, y_max = int(max(xs)), int(max(ys))
            if x_max > x_min and y_max > y_min:
                regions.append({"text": text.strip(), "box": [x_min, y_min, x_max, y_max]})
        logger.info("EasyOCR: найдено %d текстовых регионов", len(regions))
        return regions

    def _parse_model_ocr_output(self, raw: str, image_size: Tuple[int, int]) -> List[Dict]:
        """Парсер вывода Florence-2 для task=OCR with Region.

        Florence-2 возвращает либо Python-dict-литерал вида
            {'<OCR_WITH_REGION>': {'quad_boxes': [[x1,y1,...,x4,y4], ...],
                                   'labels': ['</s>текст1', ...]}}
        либо JSON-эквивалент. Quad-боксы — 4 точки, координаты в пикселях
        исходного изображения.
        """
        width, height = image_size
        regions: List[Dict] = []
        if not raw:
            return regions

        data = None

        try:
            data = json.loads(raw)
        except Exception:
            try:
                import ast
                data = ast.literal_eval(raw)
            except Exception:
                data = None

        if isinstance(data, dict):
            payload = data.get("<OCR_WITH_REGION>") or next(iter(data.values()), {})
            quads = payload.get("quad_boxes") or []
            labels = payload.get("labels") or []
            for quad, label in zip(quads, labels):
                if not quad or len(quad) < 8:
                    continue
                xs = quad[0::2]
                ys = quad[1::2]
                x_min, y_min = int(min(xs)), int(min(ys))
                x_max, y_max = int(max(xs)), int(max(ys))
                x_min = max(0, min(width - 1, x_min))
                y_min = max(0, min(height - 1, y_min))
                x_max = max(0, min(width, x_max))
                y_max = max(0, min(height, y_max))
                text = re.sub(r"</?s>", "", str(label)).strip()
                if text and x_max > x_min and y_max > y_min:
                    regions.append({"text": text, "box": [x_min, y_min, x_max, y_max]})

        if not regions:
            # Резервный парсинг
            # формата "text<loc_x1><loc_y1><loc_x2><loc_y2>..."
            loc_re = re.compile(r"([^<]+?)<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>")
            for m in loc_re.finditer(raw):
                text = m.group(1).strip()
                x1, y1, x2, y2 = (int(m.group(i)) for i in (2, 3, 4, 5))
                # loc_* нормализованы к 1000
                box = [
                    int(x1 * width / 1000),
                    int(y1 * height / 1000),
                    int(x2 * width / 1000),
                    int(y2 * height / 1000),
                ]
                if text and box[2] > box[0] and box[3] > box[1]:
                    regions.append({"text": text, "box": box})

        logger.info("Найдено %d текстовых регионов", len(regions))
        return regions


    def _ensure_opf_checkpoint(self) -> str:
        ckpt = config.PII_CHECKPOINT_DIR
        marker = os.path.join(ckpt, "model.safetensors")
        if os.path.exists(marker):
            return ckpt
        from huggingface_hub import snapshot_download
        token = self._require_token("скачивание PII checkpoint с HF Hub")
        logger.info("Скачиваю PII checkpoint %s → %s (2.8 GB, один раз)...",
                    config.PII_MODEL_REPO, ckpt)
        snapshot_download(
            repo_id=config.PII_MODEL_REPO,
            local_dir=ckpt,
            token=token,
        )
        return ckpt

    def _opf(self):
        if self._ner_pipeline is None:
            from opf import OPF
            ckpt = self._ensure_opf_checkpoint()
            logger.info("Загружаю OPF (device=%s)...", config.PII_DEVICE)
            self._ner_pipeline = OPF(model=ckpt, device=config.PII_DEVICE, output_mode="typed")
        return self._ner_pipeline

    def _find_pii(self, regions: List[Dict]) -> List[Dict]:
        """Шаг 2: классификация PII через traciora-opf-ru-pii (OpenAI Privacy Filter)."""
        logger.info("[Шаг 2/4] Traciora PII detection через OPF (локально)...")
        if not regions:
            return []

        # Собираем единую строку, запоминая позиции каждого региона.
        offsets: List[Tuple[int, int, int]] = []  # (start, end, region_idx)
        parts: List[str] = []
        cursor = 0
        for idx, region in enumerate(regions):
            text = region["text"]
            offsets.append((cursor, cursor + len(text), idx))
            parts.append(text)
            cursor += len(text) + 1  # +1 за пробел
        joined = " ".join(parts)

        opf = self._opf()
        result = opf.redact(joined)
        spans = getattr(result, "detected_spans", ()) or ()
        logger.debug("OPF detected_spans: %s", spans)

        for span in spans:
            tag = (span.label or "").split("-")[-1].upper()
            label = config.TAG_TRANSLATION.get(tag, tag or "PII")
            e_start, e_end = int(span.start), int(span.end)
            if e_end <= e_start:
                continue
            for r_start, r_end, r_idx in offsets:
                if e_start < r_end and e_end > r_start:
                    regions[r_idx].setdefault("pii_type", label)

        pii_regions = [r for r in regions if r.get("pii_type")]
        logger.info("PII-регионов: %d из %d", len(pii_regions), len(regions))
        return pii_regions


    def _implimmentation_model(self):
        if self._implimmentation_model_client is None:
            from gradio_client import Client
            token = self._require_token("вызов Qwen Space")
            logger.info("Подключаюсь к Qwen Space %s ...", config.QWEN_SPACE)
            self._implimmentation_model_client = Client(config.QWEN_SPACE, token=token, verbose=False)
        return self._implimmentation_model_client

    def _sample_neighbor_color(self, image: Image.Image, box: List[int], pad: int = 6) -> Tuple[int, int, int]:
        """Берёт средний цвет в окрестности bbox (за его пределами)."""
        x1, y1, x2, y2 = box
        w, h = image.size
        # 4 узких полоски вокруг бокса
        samples: List[Tuple[int, int, int]] = []
        for sx1, sy1, sx2, sy2 in [
            (max(0, x1 - pad), y1, x1, y2),                # left
            (x2, y1, min(w, x2 + pad), y2),                # right
            (x1, max(0, y1 - pad), x2, y1),                # top
            (x1, y2, x2, min(h, y2 + pad)),                # bottom
        ]:
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            crop = image.crop((sx1, sy1, sx2, sy2)).resize((1, 1))
            samples.append(crop.getpixel((0, 0))[:3])
        if not samples:
            return (200, 200, 200)
        r = sum(s[0] for s in samples) // len(samples)
        g = sum(s[1] for s in samples) // len(samples)
        b = sum(s[2] for s in samples) // len(samples)
        return (r, g, b)

    def _run_inpainting(self, image: Image.Image, pii_regions: List[Dict]) -> Image.Image:
        """Шаг 3: предварительно закрашиваем PII средним цветом фона, потом
        отдаём в Qwen-Image-Edit для бесшовной реконструкции."""
        logger.info("[Шаг 3/4] Qwen-Image-Edit inpainting...")
        if not pii_regions:
            return image

        # Локальная заглушка — детерминированно убирает текст до отправки в Qwen
        patched = image.copy()
        draw = ImageDraw.Draw(patched)
        for region in pii_regions:
            color = self._sample_neighbor_color(image, region["box"])
            draw.rectangle(region["box"], fill=color)

        # Сохраняем во временный файл — gradio_client принимает путь.
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        try:
            patched.save(tmp.name, format="PNG")
            from gradio_client import handle_file
            client = self._implimmentation_model()
            prompt = (
                "Remove all text and gray patches from the image. "
                "Restore a clean, seamless background that matches the surrounding "
                "UI texture, colors and lines. No letters, no digits, no symbols."
            )
            result = client.predict(
                image=handle_file(tmp.name),
                prompt=prompt,
                seed=0,
                randomize_seed=True,
                true_guidance_scale=1.0,
                num_inference_steps=config.QWEN_STEPS,
                rewrite_prompt=False,
                api_name="/infer",
            )
            # /infer возвращает (image_path, seed)
            out_path = result[0] if isinstance(result, (list, tuple)) else result
            if isinstance(out_path, dict):
                out_path = out_path.get("path") or out_path.get("url")
            cleaned = Image.open(out_path).convert("RGB")
            # Qwen может вернуть изображение другого размера — ресайзим к оригиналу.
            if cleaned.size != image.size:
                cleaned = cleaned.resize(image.size, Image.LANCZOS)
            return cleaned
        except Exception as e:
            msg = str(e)
            if "ZeroGPU" in msg or "quota" in msg.lower():
                logger.warning(
                    "Qwen Space: исчерпана бесплатная ZeroGPU-квота. "
                    "Используется локальная заглушка. Подробности: %s",
                    msg[:300],
                )
            else:
                logger.warning(
                    "Qwen Space недоступен (%s: %s). Использую локальную заглушку.",
                    type(e).__name__, msg[:300],
                )
            return patched
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass


    def _pick_font(self, size: int) -> ImageFont.ImageFont:
        candidates = [
            "arial.ttf",
            "Arial.ttf",
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/mnt/c/Windows/Fonts/arial.ttf",
        ]
        for name in candidates:
            try:
                return ImageFont.truetype(name, size=size)
            except (OSError, IOError):
                continue
        return ImageFont.load_default()

    def _apply_labels(self, image: Image.Image, pii_regions: List[Dict]) -> Image.Image:
        """Шаг 4: рисуем маски [ФИО]/[ТЕЛЕФОН]/..."""
        logger.info("[Шаг 4/4] Pillow labels...")
        draw = ImageDraw.Draw(image)
        for region in pii_regions:
            x1, y1, x2, y2 = region["box"]
            label = f"[{region['pii_type']}]"
            box_h = max(1, y2 - y1)
            font_size = max(10, int(box_h * 0.7))
            font = self._pick_font(font_size)
            # Цвет текста зависит от яркости фона
            try:
                bg = image.getpixel((min(image.size[0] - 1, x1 + 2), min(image.size[1] - 1, y1 + 2)))[:3]
                luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                text_color = (0, 0, 0) if luminance > 128 else (255, 255, 255)
            except Exception:
                text_color = (0, 0, 0)
            draw.text((x1 + 2, y1 + max(0, (box_h - font_size) // 2)), label, fill=text_color, font=font)
        return image


    def _redact_text_with_spans(self, text: str) -> Tuple[str, list]:
        """Запустить OPF на строке и заменить найденные PII на маски [ФИО]/...

        Возвращает (redacted_text, spans). Если текст пустой или PII не найдено —
        вернётся исходная строка.
        """
        if not text or not text.strip():
            return text, []
        opf = self._opf()
        result = opf.redact(text)
        spans = list(getattr(result, "detected_spans", ()) or ())
        if not spans:
            return text, []
        out = text
        # С конца, чтобы offsets спанов оставались валидными
        for span in sorted(spans, key=lambda s: s.start, reverse=True):
            tag = (span.label or "").split("-")[-1].upper()
            label = config.TAG_TRANSLATION.get(tag, tag or "PII")
            out = out[: span.start] + f"[{label}]" + out[span.end:]
        return out, spans

    def process_txt(self, input_path: str, output_path: str) -> None:
        logger.info("[TXT] Читаю %s ...", input_path)
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
        redacted, spans = self._redact_text_with_spans(text)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(redacted)
        logger.info("[TXT] Готово: %d PII → %s", len(spans), output_path)

    def _iter_docx_runs(self, doc):
        """Все части текста в основном теле + таблицах + headers/footers."""
        for p in doc.paragraphs:
            yield from p.runs
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        yield from p.runs
        for section in doc.sections:
            for hf in (section.header, section.footer,
                       section.first_page_header, section.first_page_footer,
                       section.even_page_header, section.even_page_footer):
                if hf is None:
                    continue
                for p in hf.paragraphs:
                    yield from p.runs

    def process_docx(self, input_path: str, output_path: str) -> None:
        """Читает docx, проходит по всем run-ам (чанкам), заменяет PII внутри каждой части текста,
        сохраняет результат — форматирование остаётся."""
        from docx import Document
        logger.info("[DOCX] Открываю %s ...", input_path)
        doc = Document(input_path)
        total_pii = 0
        for run in self._iter_docx_runs(doc):
            if not run.text or not run.text.strip():
                continue
            redacted, spans = self._redact_text_with_spans(run.text)
            if spans:
                run.text = redacted
                total_pii += len(spans)
        doc.save(output_path)
        logger.info("[DOCX] Готово: %d PII → %s", total_pii, output_path)


    def process_file(self, input_path: str, output_path: str) -> None:
        ext = os.path.splitext(input_path)[1].lower()
        if ext in SUPPORTED_IMAGE_EXTS:
            self.process_screenshot(input_path, output_path)
        elif ext == ".txt":
            self.process_txt(input_path, output_path)
        elif ext == ".docx":
            self.process_docx(input_path, output_path)
        else:
            raise ValueError(
                f"Неподдерживаемое расширение: {ext}. "
                f"Поддерживаются: {', '.join(sorted(SUPPORTED_IMAGE_EXTS))}, .txt, .docx"
            )

    def process_screenshot(self, input_path: str, output_path: str) -> None:
        t0 = time.time()
        image = Image.open(input_path).convert("RGB")

        regions = self._run_ocr(input_path, image.size)
        if not regions:
            logger.info("Текст не найден. Сохранение исходника как результата.")
            image.save(output_path)
            return

        pii_regions = self._find_pii(regions)
        if not pii_regions:
            logger.info("Персональные данные не обнаружены. Сохранение исходника как результата.")
            image.save(output_path)
            return

        cleaned = self._run_inpainting(image, pii_regions)
        final = self._apply_labels(cleaned, pii_regions)
        final.save(output_path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PII Redactor: скриншоты (PNG/JPG) + текстовые документы (TXT/DOCX)"
    )
    parser.add_argument("input", help="Входной файл: .png/.jpg/.webp/.bmp/.txt/.docx")
    parser.add_argument("output", help="Выходной файл (того же типа что и вход)")
    parser.add_argument("--hf-token", default=None, help="HF token (по умолчанию из HF_TOKEN env)")
    parser.add_argument("--debug", action="store_true", help="Verbose logging")
    args = parser.parse_args(argv)

    _setup_logging(args.debug)
    try:
        orchestrator = PIIMaskingOrchestrator(hf_token=args.hf_token)
        orchestrator.process_file(args.input, args.output)
    except Exception as e:
        logger.exception("Ошибка конвейера: %s", e)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
