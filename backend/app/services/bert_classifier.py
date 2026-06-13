import os
import re
from functools import lru_cache
from pathlib import Path

try:
    import joblib
except Exception:
    joblib = None

from ..models.schemas import ScoreItem

# Gunakan path absolut berbasis repo agar konsisten dengan training_store
REPO_DIR = Path(__file__).resolve().parents[3]  # bert_classifier.py -> services -> app -> backend -> repo
MODEL_DIR = REPO_DIR / "data" / "models"
LOCAL_CLASSIFIER_PATH = str(MODEL_DIR / "kaj_local_classifier.joblib")

HOAX_TERMS = {
    "sebarkan",
    "viral",
    "darurat",
    "konspirasi",
    "tanpa sumber",
    "jangan percaya media",
    "pemerintah menyembunyikan",
    "klik link",
    "hadiah",
    "bansos cair",
    "pendaftaran",
    "100%",
    "terbukti",
}

VALID_TERMS = {
    "menurut",
    "rilis resmi",
    "data",
    "laporan",
    "sumber",
    "konfirmasi",
    "klarifikasi",
    "berdasarkan",
    "nomor surat",
}

AI_TERMS = {
    "gambar tampak terlalu halus",
    "suara sintetis",
    "deepfake",
    "ai generated",
    "generated speech",
    "manipulasi ai",
    "wajah tidak konsisten",
}


class BertClassifier:
    def __init__(self) -> None:
        self.model_name = os.getenv("KAJ_BERT_MODEL", "bert-base-multilingual-cased")
        self.transformer_ready = False
        self.local_classifier = None
        self.tokenizer = None
        self.model = None
        self._load_local_classifier()
        self._try_load_transformer()

    def _load_local_classifier(self) -> None:
        if joblib is not None and os.path.exists(LOCAL_CLASSIFIER_PATH):
            try:
                self.local_classifier = joblib.load(LOCAL_CLASSIFIER_PATH)
            except Exception:
                self.local_classifier = None

    def _try_load_transformer(self) -> None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            allow_download = os.getenv("KAJ_ALLOW_MODEL_DOWNLOAD", "0") == "1"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=not allow_download)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, local_files_only=not allow_download)
            self.transformer_ready = True
        except Exception:
            self.transformer_ready = False

    def classify(self, text: str) -> tuple[float, float, list[str]]:
        notes: list[str] = []

        # Bypass ML prediction if URL scraping failed.
        if "[SCRAPE_ERROR]" in text.upper():
            match = re.search(
                r"\[SCRAPE_ERROR\]\s*(.*?)\s*\[/SCRAPE_ERROR\]",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            detail = (match.group(1) if match else "") or ""
            detail = detail.strip()
            notes.append(f"Scrape error (bypass ML): {detail}")
            return 0.0, 0.0, notes

        extracted_content = self._parse_extracted_content(text)
        if extracted_content:
            excerpt = extracted_content[:50].replace("\n", " ").strip()
            notes.append(f"Terdeteksi teks hasil ekstraksi: '{excerpt}...'")
        else:
            notes.append("Teks tidak mengandung tag ekstraksi eksplisit; memakai sinyal teks langsung.")

        semantic_hoax_probability = self._semantic_fallback(text)
        ai_probability = self._ai_probability(text)

        if self.local_classifier is not None:
            try:
                probabilities = self.local_classifier.predict_proba([text])[0]
                classes = list(self.local_classifier.classes_)

                local_hoax_probability = (
                    float(probabilities[classes.index("hoaks")]) if "hoaks" in classes else 0.35
                )
                local_confidence = float(max(probabilities)) if len(probabilities) else 0.0

                # Dynamic weighting:
                # - high confidence (>0.80): force local to dominate (~0.65-0.70)
                # - low confidence (<0.50): allow base semantic to take over (weight_local ~0)
                # - middle: linear interpolation
                if local_confidence >= 0.80:
                    weight_local = 0.68
                elif local_confidence <= 0.50:
                    weight_local = 0.0
                else:
                    weight_local = (local_confidence - 0.50) / (0.80 - 0.50) * 0.68

                final_hoax_probability = (weight_local * local_hoax_probability) + (
                    (1.0 - weight_local) * semantic_hoax_probability
                )
                final_hoax_probability = round(float(max(0.0, min(1.0, final_hoax_probability))), 4)

                notes.append(
                    f"Ensemble dinamis: local_confidence={local_confidence:.2f}, weight_local={weight_local:.2f}."
                )
                notes.append("Klasifikasi memakai gabungan skor lokal (TAHFIDF/LogReg) dan fallback semantik.")
                if extracted_content:
                    notes.append("Evidence: sinyal klaim diambil dari konten hasil ekstraksi.")

                return final_hoax_probability, ai_probability, notes
            except Exception:
                notes.append("Model lokal gagal dipakai; fallback ke skor semantik.")

        if self.transformer_ready:
            notes.append(f"Backbone BERT tersedia: {self.model_name}. Tambahkan fine-tuned head untuk akurasi produksi.")
        else:
            notes.append("Backbone BERT belum dimuat; sistem memakai fallback lexical-semantic agar prototipe tetap berjalan.")

        return semantic_hoax_probability, ai_probability, notes

    def _parse_extracted_content(self, text: str) -> str:
        """
        Parse content inside:
          [EXTRACTED_CONTENT] ... [/EXTRACTED_CONTENT]
        """
        match = re.search(
            r"\[EXTRACTED_CONTENT\]\s*(.*?)\s*\[/EXTRACTED_CONTENT\]",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return (match.group(1) if match else "").strip()

    def _semantic_fallback(self, text: str) -> float:
        lowered = text.lower()
        hoax_hits = sum(1 for term in HOAX_TERMS if term in lowered)
        valid_hits = sum(1 for term in VALID_TERMS if term in lowered)
        url_count = len(re.findall(r"https?://|www\.", lowered))
        exclamation_count = lowered.count("!")
        all_caps_tokens = len(re.findall(r"\b[A-Z]{4,}\b", text))
        suspicious = hoax_hits + min(url_count, 2) * 0.5 + min(exclamation_count, 5) * 0.08 + min(all_caps_tokens, 5) * 0.08
        grounding = valid_hits * 0.55
        score = 0.35 + suspicious * 0.11 - grounding * 0.09
        return round(max(0.05, min(0.95, score)), 2)

    def _ai_probability(self, text: str) -> float:
        lowered = text.lower()
        hits = sum(1 for term in AI_TERMS if term in lowered)
        repeated_phrases = len(re.findall(r"\b(\w+\s+\w+)\b(?=.*\b\1\b)", lowered))
        score = 0.18 + hits * 0.18 + min(repeated_phrases, 4) * 0.04
        return round(max(0.03, min(0.92, score)), 2)


@lru_cache(maxsize=1)
def get_classifier() -> BertClassifier:
    return BertClassifier()


def probability_to_label(hoax_probability: float) -> ScoreItem:
    if hoax_probability >= 0.68:
        return ScoreItem(label="hoaks", score=hoax_probability)
    if hoax_probability <= 0.32:
        return ScoreItem(label="valid", score=1 - hoax_probability)
    return ScoreItem(label="perlu_verifikasi", score=1 - abs(0.5 - hoax_probability))
