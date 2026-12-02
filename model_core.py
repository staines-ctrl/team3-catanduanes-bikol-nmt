"""Shared inference engine for the CSTRACKC2 Catanduanes translator.

Adapted to the original experiment's exact text prompts and greedy decoding.
No confidence probability is reported: raw decoder scores are not calibrated confidence.
"""
from __future__ import annotations
import os
from pathlib import Path

LANGUAGES = {
    "bcl_South": "virac",  # project-specific variety identifiers; not ISO dialect codes
    "bcl_North": "pandan",
}
LANGUAGE_LABELS = {"bcl_South": "Virac", "bcl_North": "Pandan"}
DEFAULT_ADAPTER = Path(__file__).resolve().parent / "models" / "best_adapter"


def prompt_for(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang not in LANGUAGES or target_lang not in LANGUAGES:
        raise ValueError("Unknown language code. Supported: " + ", ".join(LANGUAGES))
    if source_lang == target_lang:
        return text
    return f"[{LANGUAGES[source_lang].upper()} TO {LANGUAGES[target_lang].upper()}] {text}"


class Translator:
    def __init__(self, adapter_path: str | Path | None = None, base_model: str = "google/byt5-small"):
        self.adapter_path = Path(adapter_path or os.getenv("ADAPTER_PATH") or DEFAULT_ADAPTER)
        self.base_model = base_model
        self.model = None
        self.tokenizer = None
        self.device = None

    def load(self) -> None:
        if self.model is not None:
            return
        if not (self.adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Adapter not found: {self.adapter_path}. Copy your saved LoRA files "
                "to models/best_adapter or set ADAPTER_PATH."
            )
        if not any((self.adapter_path / x).is_file() for x in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError("Adapter weights missing in " + str(self.adapter_path))
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from peft import PeftModel
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        try:
            base = AutoModelForSeq2SeqLM.from_pretrained(self.base_model, dtype=torch.float32)
        except TypeError:
            base = AutoModelForSeq2SeqLM.from_pretrained(self.base_model, torch_dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, str(self.adapter_path), is_trainable=False)
        self.model.to(self.device).eval()
        self.model.config.use_cache = True

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if source_lang == target_lang:
            return text
        self.load()
        import torch
        encoded = self.tokenizer(
            prompt_for(text, source_lang, target_lang),
            return_tensors="pt", truncation=False
        )
        # Avoid silent truncation. ByT5 operates on bytes and lengths can grow rapidly.
        if encoded["input_ids"].shape[-1] > 512:
            raise ValueError("Text exceeds 512 encoded source tokens; shorten the input.")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.inference_mode():
            output = self.model.generate(
                **encoded, num_beams=1, do_sample=False, max_new_tokens=144,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
