
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


MODEL_NAME = "facebook/nllb-200-distilled-600M"

SOURCE_LANGUAGE = "eng_Latn"

TARGET_LANGUAGES = {
    "fr": "fra_Latn",
    "ar": "arb_Arab",
}


class NLLBTranslator:

    def __init__(self, model_name=MODEL_NAME):

        # Automatically select GPU or CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Use half precision on GPU to reduce VRAM usage
        self.dtype = (
            torch.float16
            if self.device.type == "cuda"
            else torch.float32
        )

        print(f"Selected device: {self.device}", flush=True)

        if self.device.type == "cuda":
            print(
                f"GPU: {torch.cuda.get_device_name(0)}",
                flush=True
            )
            print(
                f"GPU memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB",
                flush=True
            )

        print("Loading tokenizer...", flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.src_lang = SOURCE_LANGUAGE

        print("Loading NLLB model...", flush=True)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=self.dtype,
            low_cpu_mem_usage=True
        )

        self.model.to(self.device)
        self.model.eval()

        print("NLLB model loaded successfully.", flush=True)

    def translate_batch(self, texts, target_language):

        if target_language not in TARGET_LANGUAGES:
            raise ValueError(
                f"Unsupported language: {target_language}"
            )

        if not texts:
            return []

        target_token = TARGET_LANGUAGES[target_language]

        target_token_id = self.tokenizer.convert_tokens_to_ids(
            target_token
        )

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            translated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=target_token_id,
                max_new_tokens=128,
                num_beams=2
            )

        return self.tokenizer.batch_decode(
            translated_tokens,
            skip_special_tokens=True
        )

    def translate_texts(self, texts, target_language, batch_size=1):

        translations = []

        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            results = self.translate_batch(
                batch,
                target_language
            )

            translations.extend(results)

            print(
                f"Translated {len(translations)}/{len(texts)} "
                f"into {target_language.upper()}",
                flush=True
            )

        return translations
