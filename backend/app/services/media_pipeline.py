import asyncio
import hashlib
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from ..models.schemas import AnalysisResponse, EvidenceItem
from .text_pipeline import analyze_text_content

IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
AUDIO_TYPES = {"audio/mpeg", "audio/wav", "audio/x-wav", "audio/mp4", "audio/ogg"}
VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"}


def _safe_excerpt(text: str, max_chars: int = 4000) -> str:
    text = text or ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


async def extract_synthetic_text_from_uploaded_media(
    file: UploadFile,
    caption: str,
) -> tuple[str, str, str]:
    """
    Return:
      synthetic_text: tagged text to be stored/trained
      media_type: normalized type for downstream notes
      extraction_note: human-readable extraction status
    """
    content = await file.read()
    digest = hashlib.sha256(content).hexdigest()[:16]
    media_type = _media_type(file.content_type or "", file.filename or "")

    extracted_text = ""
    extraction_note = ""
    try:
        if media_type == "image":
            extracted_text, extraction_note = await _extract_text_from_image(content)
        elif media_type == "audio":
            extracted_text, extraction_note = await _extract_text_from_audio(content, file.filename or "")
        else:
            extracted_text, extraction_note = await _extract_text_from_document(
                content,
                file.filename or "",
                file.content_type or "",
            )
    except Exception as exc:
        extracted_text = ""
        extraction_note = f"Ekstraksi media gagal: {type(exc).__name__}"

    size_part = f"{len(content)} bytes"
    hash_size_meta = f"sha256_prefix={digest}; size={size_part}; mime={file.content_type or 'unknown'}; filename={file.filename or 'media'}"

    caption_fallback = caption or ""
    if not extracted_text.strip():
        extracted_text = caption_fallback.strip()
        if extracted_text:
            extraction_note = (extraction_note + " (fallback ke caption)") if extraction_note else "Fallback ke caption karena ekstraksi kosong."
        else:
            extraction_note = extraction_note or "Tidak ada teks hasil ekstraksi maupun caption."

    synthetic_text = (
        f"[EXTRACTED_CONTENT] {_safe_excerpt(extracted_text)} [/EXTRACTED_CONTENT] "
        f"[CAPTION] {caption_fallback or 'tidak tersedia'} [/CAPTION] "
        f"[METADATA] {hash_size_meta} [/METADATA]"
    )
    return synthetic_text, media_type, extraction_note


async def analyze_uploaded_media(file: UploadFile, caption: str, requested_language: str = "auto") -> AnalysisResponse:
    synthetic_text, media_type, extraction_note = await extract_synthetic_text_from_uploaded_media(file=file, caption=caption)

    # analyze_text_content expects raw text; we already built tagged synthetic_text.
    result = analyze_text_content(synthetic_text, requested_language=requested_language, media_type=media_type)

    # For evidence, re-read is not possible (UploadFile already read by extractor).
    # Keep evidence minimal by using synthetic_text length/hash instead of raw bytes.
    # (Stability first; avoid 500 due to missing raw bytes.)
    result.evidence.extend([])

    if extraction_note:
        result.model_notes.append(extraction_note)

    if media_type == "image":
        result.model_notes.append("OCR dilakukan pada konten gambar untuk membantu klasifikasi.")
    elif media_type == "audio":
        result.model_notes.append("Whisper transcribe dilakukan pada audio untuk membantu klasifikasi.")
    else:
        result.model_notes.append("Ekstraksi teks dokumen/berkas dilakukan untuk membantu klasifikasi.")

    return result


def _media_type(content_type: str, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if content_type in IMAGE_TYPES or suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return "image"
    if content_type in AUDIO_TYPES or suffix in {".mp3", ".wav", ".m4a", ".ogg"}:
        return "audio"
    if content_type in VIDEO_TYPES or suffix in {".mp4", ".webm", ".mov", ".avi"}:
        return "video"
    # Treat other docs as "file" to let document extractor try.
    return "file"


async def _extract_text_from_image(content: bytes) -> tuple[str, str]:
    try:
        import numpy as np  # easyocr dependency chain

        import easyocr
        from PIL import Image
    except Exception:
        return "", "OCR: dependency/paket gambar tidak tersedia."

    def _work() -> tuple[str, str]:
        try:
            img = Image.open(_content_to_tmp_image(content))
        except Exception:
            return "", "OCR: gagal membuka gambar."

        try:
            reader = easyocr.Reader(["id", "en"], gpu=False)
            # Convert to numpy for easyocr
            img_np = np.array(img.convert("RGB"))
            results = reader.readtext(img_np, detail=1, paragraph=False)
            text = " ".join([r[1] for r in results if r and len(r) > 1 and str(r[1]).strip()]).strip()
            chars = len(text)
            note = f"OCR extracted {chars} characters."
            return text, note
        except Exception as exc:
            return "", f"OCR gagal: {type(exc).__name__}"

    # Heavy OCR -> to_thread
    return await asyncio.to_thread(_work)


def _content_to_tmp_image(content: bytes) -> str:
    """
    Return a path to a temporary file so PIL/easyocr can open it robustly.
    We avoid keeping a large in-memory object longer than necessary.
    """
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(delete=False, suffix=".img") as tmp:
        tmp.write(content)
        tmp.flush()
        tmp_path = tmp.name
    return tmp_path


async def _extract_text_from_document(content: bytes, filename: str, content_type: str) -> tuple[str, str]:
    # Determine doc type
    suffix = Path(filename).suffix.lower()
    is_pdf = suffix == ".pdf" or (content_type == "application/pdf")
    is_docx = suffix in {".docx", ".doc"} or ("word" in (content_type or "").lower())
    is_txt = suffix in {".txt", ".md", ".csv"} or (content_type or "").startswith("text/")

    if not any([is_pdf, is_docx, is_txt]):
        # Unknown file type; best-effort as txt
        is_txt = True

    def _work() -> tuple[str, str]:
        try:
            if is_txt:
                try:
                    return content.decode("utf-8", errors="ignore"), f"Doc extracted {min(len(content), 999999)} bytes dari teks."
                except Exception:
                    return "", "Doc extraction TXT gagal."
            # Write to temp for parsers expecting file path
            from tempfile import NamedTemporaryFile

            with NamedTemporaryFile(delete=False, suffix=suffix or ".doc") as tmp:
                tmp.write(content)
                tmp.flush()
                tmp_path = tmp.name

            if is_pdf:
                import pdfplumber

                text_parts = []
                extracted_pages = 0
                with pdfplumber.open(tmp_path) as pdf:
                    total_pages = len(pdf.pages)
                    max_pages = min(5, total_pages)
                    for i in range(max_pages):
                        page = pdf.pages[i]
                        page_text = page.extract_text() or ""
                        if page_text.strip():
                            extracted_pages += 1
                            text_parts.append(page_text)
                text = "\n".join(text_parts).strip()
                note = f"Doc extracted from PDF: {extracted_pages} pages (limited to first 5). chars={len(text)}."
                return text, note

            if is_docx:
                from docx import Document as DocxDocument

                doc = DocxDocument(tmp_path)
                # Limit paragraphs to avoid huge docs
                paragraphs = []
                for i, p in enumerate(doc.paragraphs):
                    t = (p.text or "").strip()
                    if t:
                        paragraphs.append(t)
                    if i >= 500:  # safety cap
                        break
                text = "\n".join(paragraphs).strip()
                note = f"Doc extracted from DOCX: paragraphs={len(paragraphs)} chars={len(text)}."
                return text, note

            return "", "Doc extraction: format tidak dikenali."
        except Exception as exc:
            return "", f"Doc extraction gagal: {type(exc).__name__}"

    return await asyncio.to_thread(_work)


async def _extract_text_from_audio(content: bytes, filename: str) -> tuple[str, str]:
    """
    Use faster-whisper for local speed. Fallback to empty string if anything fails.
    """
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return "", "Whisper: dependency faster-whisper tidak tersedia."

    suffix = Path(filename).suffix.lower()
    from tempfile import NamedTemporaryFile

    def _work() -> tuple[str, str]:
        try:
            with NamedTemporaryFile(delete=False, suffix=suffix or ".wav") as tmp:
                tmp.write(content)
                tmp.flush()
                tmp_path = tmp.name

            # Prioritize local speed: base/small
            model_size = "base"
            try:
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
            except Exception:
                model = WhisperModel("small", device="cpu", compute_type="int8")

            segments, _info = model.transcribe(tmp_path, language=None, vad_filter=True)
            parts = []
            for seg in segments:
                t = (seg.text or "").strip()
                if t:
                    parts.append(t)
            text = " ".join(parts).strip()
            note = f"Whisper transcribed audio. chars={len(text)}."
            return text, note
        except Exception as exc:
            return "", f"Whisper gagal: {type(exc).__name__}"

    return await asyncio.to_thread(_work)


def _media_evidence(content: bytes, content_type: str, media_type: str) -> list[EvidenceItem]:
    evidence = [
        EvidenceItem(title="Sidik jari file", detail=f"File {media_type} memiliki hash unik untuk pelacakan dan audit.", weight=0.15)
    ]
    if len(content) < 10_000:
        evidence.append(
            EvidenceItem(
                title="Ukuran file kecil",
                detail="Ukuran sangat kecil dapat berarti media terkompresi, cuplikan, atau metadata minim.",
                weight=-0.1,
            )
        )
    if content_type == "image/png" and b"AI" in content[:4096]:
        evidence.append(EvidenceItem(title="Metadata AI", detail="Ada token metadata yang mengarah pada proses AI/generatif.", weight=-0.35))
    return evidence


