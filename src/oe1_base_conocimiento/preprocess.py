"""OE1: Preprocesamiento de PDFs (extracción, OCR fallback, limpieza)."""
from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.common.paths import abs_path

logger = logging.getLogger(__name__)
logging.getLogger("pdfminer").setLevel(logging.ERROR)


def _extract_text_pdfplumber(pdf_path: Path) -> list[str]:
    """Extrae texto con pdfplumber, una string por página."""
    import pdfplumber

    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            pages_text.append(txt)
    return pages_text


def _ocr_page(
    pdf_path: Path, page_number: int, dpi: int = 200, lang: str = "spa+eng"
) -> str:
    """OCR de una página con Tesseract. Retorna '' si falla (ej. poppler no instalado)."""
    try:
        import pytesseract
        from pdf2image import convert_from_path

        with tempfile.TemporaryDirectory() as tmpdir:
            images = convert_from_path(
                str(pdf_path),
                dpi=dpi,
                first_page=page_number + 1,
                last_page=page_number + 1,
                output_folder=tmpdir,
            )
            if not images:
                return ""
            return pytesseract.image_to_string(images[0], lang=lang)
    except Exception as e:
        logger.debug("OCR falló para página %s: %s", page_number, e)
        return ""


def _extract_text_with_ocr_fallback(
    pdf_path: Path,
    min_chars_no_ocr: int = 150,
    ocr_dpi: int = 200,
    tesseract_lang: str = "spa+eng",
    use_ocr: bool = True,
) -> str:
    """Extrae texto: pdfplumber primero, OCR si la página tiene poco texto."""
    pages_text = _extract_text_pdfplumber(pdf_path)
    final_pages = []

    for i, txt in enumerate(pages_text):
        if txt and len(txt.strip()) >= min_chars_no_ocr:
            final_pages.append(txt)
        elif use_ocr:
            ocr_txt = _ocr_page(pdf_path, i, dpi=ocr_dpi, lang=tesseract_lang)
            final_pages.append(ocr_txt.strip() if ocr_txt else "")
        else:
            final_pages.append(txt or "")

    return "\n\n".join(final_pages)


def _clean_text_for_rag(text: str) -> str:
    """Limpieza: saltos de línea, líneas vacías, espacios múltiples."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [l.strip() for l in text.split("\n")]

    cleaned_lines = []
    blank_streak = 0
    for l in lines:
        if l == "":
            blank_streak += 1
            if blank_streak > 1:
                continue
        else:
            blank_streak = 0
        cleaned_lines.append(l)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def run_preprocess(
    cfg: dict[str, Any],
    root: Path,
    raw_dir: Path,
    processed_dir: Path,
    outputs_dir: Path,
) -> None:
    """
    Preprocesa PDFs: extracción (pdfplumber + OCR), limpieza, índice.
    Solo procesa documentos con has_pdf=True en corpus_index.
    """
    root = Path(root)
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)

    oe1_cfg = cfg.get("oe1", {})
    preprocess_cfg = cfg.get("preprocess", {})
    corpus_index_csv = abs_path(
        root, oe1_cfg.get("corpus_index_csv", "outputs/oe1/corpus_index.csv")
    )
    processed_index_csv = abs_path(
        root, oe1_cfg.get("processed_index_csv", "outputs/oe1/processed_index.csv")
    )

    min_chars = preprocess_cfg.get("min_chars_no_ocr", 150)
    ocr_dpi = preprocess_cfg.get("ocr_dpi", 200)
    tesseract_lang = preprocess_cfg.get("tesseract_lang", "spa+eng")
    use_ocr = preprocess_cfg.get("use_ocr", True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_index_csv.parent.mkdir(parents=True, exist_ok=True)

    if not corpus_index_csv.exists():
        raise FileNotFoundError(f"No existe corpus_index: {corpus_index_csv}")

    corpus_df = pd.read_csv(corpus_index_csv, encoding="utf-8")
    has_pdf_mask = corpus_df["has_pdf"].astype(str).str.lower().isin(("true", "1"))
    uuids_with_pdf = corpus_df.loc[has_pdf_mask, "uuid"].astype(str).tolist()

    rows = []
    for uuid_val in tqdm(uuids_with_pdf, desc="Preprocesando PDFs"):
        pdf_path = raw_dir / f"{uuid_val}.pdf"
        txt_path = processed_dir / f"{uuid_val}.txt"

        if not pdf_path.exists():
            logger.warning("PDF no encontrado: %s", pdf_path)
            continue

        if txt_path.exists():
            text = txt_path.read_text(encoding="utf-8", errors="ignore")
        else:
            try:
                raw_text = _extract_text_with_ocr_fallback(
                    pdf_path,
                    min_chars_no_ocr=min_chars,
                    ocr_dpi=ocr_dpi,
                    tesseract_lang=tesseract_lang,
                    use_ocr=use_ocr,
                )
                text = _clean_text_for_rag(raw_text)
                txt_path.write_text(text, encoding="utf-8")
            except Exception as e:
                logger.warning("Error procesando %s: %s", uuid_val, e)
                continue

        rows.append({
            "doc_id": uuid_val,
            "txt_path": str(txt_path.resolve()),
            "n_chars": len(text),
            "n_lines": text.count("\n") + 1,
        })

    df = pd.DataFrame(rows)
    df.to_csv(processed_index_csv, index=False, encoding="utf-8")
    print(f"Procesados: {len(df)} | Índice: {processed_index_csv}")
