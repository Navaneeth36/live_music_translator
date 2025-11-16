from transformers import NllbTokenizer, AutoModelForSeq2SeqLM
import torch
import re

print("Loading NLLB model...")

try:
    # Load the NLLB translation model and tokenizer from Hugging Face
    tokenizer = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
    model.to("cpu") # Run on CPU to avoid GPU dependency complexities
    print("NLLB model loaded!")
except Exception as e:
    # If the model fails to load (e.g., missing dependencies/files), 
    # set objects to None so the translation function can return a graceful error.
    print(f"NLLB FAILED: {e}")
    tokenizer = None
    model = None


def translate_to_english(text):
    """Translates a segment of text to English using the NLLB model."""
    if tokenizer is None or model is None:
        return "[NLLB not loaded]"

    # Ignore trivial input
    if not text or len(text.strip()) < 3:
        return ""

    try:
        # Tokenize the input text
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        # FIX: Use convert_tokens_to_ids instead of the problematic lang_code_to_id 
        # to reliably get the English target token ID for NLLB.
        eng_token_id = tokenizer.convert_tokens_to_ids("eng_Latn")

        with torch.no_grad():
            # Generate the translation, forcing the model to start with the English token
            generated = model.generate(
                **inputs,
                forced_bos_token_id=eng_token_id,
                max_length=256
            )

        translated = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    except Exception as e:
        print("Translation failed:", e)
        return "[Failed]"

    # --- Post-processing for cleaner output ---
    translated = re.sub(r"\s+", " ", translated).strip()
    translated = translated.replace("..", ".")

    # Capitalize the first letter if it's lowercase (common NLP output issue)
    if translated and translated[0].islower():
        translated = translated[0].upper() + translated[1:]

    return translated