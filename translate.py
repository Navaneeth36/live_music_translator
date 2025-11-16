from transformers import NllbTokenizer, AutoModelForSeq2SeqLM
import torch 
import re    

# --- GLOBAL MODEL REFERENCES ---
# These variables will hold the model and tokenizer objects after initialization.
tokenizer = None
model = None

print("Loading NLLB model...")

try:
    # Use the stable NLLB 600M distilled model for best CPU performance and accuracy trade-off.
    model_name = "facebook/nllb-200-distilled-600M"
    
    device = "cuda" if torch.cuda.is_available() else "cpu" 
    print(f"NLLB device set to: {device}")
    
    # Initialization is efficient, using device_map='auto' for CUDA or explicit .to(cpu) otherwise.
    tokenizer = NllbTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        device_map="auto" if device == "cuda" else None
    )
    
    if device == "cpu":
        model.to(device) # Ensure model is explicitly on CPU if no CUDA is found

    print("NLLB model 600M loaded and optimized!")
    
except Exception as e:
    # Failsafe if download or initialization fails
    print(f"NLLB Initialization FAILED: {e}")

# --- Universal Language Mapping ---
# Maps Whisper's 2-letter codes (e.g., 'es') to NLLB's required ISO codes (e.g., 'spa_Latn').
NLLB_LANG_MAP = {
    "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", 
    "it": "ita_Latn", "pt": "por_Latn", "ru": "rus_Cyrl", "ja": "jpn_Jpan", 
    "ko": "kor_Hang", "zh": "zho_Hans"
}


# In translate.py, replace the existing translate_to_english function

def translate_to_english(text, whisper_lang_code=None):
    """
    Translates a segment of text to English. Uses the provided Whisper language code 
    to set the source language for optimal NLLB performance.
    """
    if tokenizer is None or model is None:
        return "[Translation Model Offline]"

    if not text or len(text.strip()) < 3:
        return ""

    try:
        model_device = model.device if not hasattr(model, 'hf_device_map') else model.device
        
        # --- LOGIC FIX: Determine Source Language and Translator Arguments ---
        
        source_language_code = None
        translator_args = {}
        
        # 1. Check if the language is specified and not English
        if whisper_lang_code and whisper_lang_code in NLLB_LANG_MAP and whisper_lang_code != 'en':
            source_language_code = NLLB_LANG_MAP[whisper_lang_code]
            # Set the src_lang argument only if a non-English language is detected
            translator_args['src_lang'] = source_language_code
        else:
            # If Auto-Detect (None) or English ('en') is selected, we omit src_lang 
            # to prevent the warning and allow the model to operate without the explicit hint.
            pass

        # Prepare tokenizer inputs
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            **translator_args  # Pass the dynamic arguments (or nothing)
        ).to(model_device)

        # Target language token (English) remains fixed
        eng_token_id = tokenizer.convert_tokens_to_ids("eng_Latn")

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=eng_token_id,
                max_length=256
            )

        translated = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    except Exception as e:
        print(f"Translation generation failed:", e)
        return "[Translation Failed]"

    # --- Post-processing for cleaner output ---
    translated = re.sub(r"\s+", " ", translated).strip()
    
    # Capitalize the first letter if it's lowercase
    if translated and translated[0].islower():
        translated = translated[0].upper() + translated[1:]

    return translated