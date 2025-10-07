# translator.py
from googletrans import Translator

def load_translation_model(lang_code, device=None):
    """
    Returns a translator object for the given language code.
    We ignore `device` since this is API-based.
    """
    if not lang_code:
        return None
    translator = Translator()
    return translator

def translate_text(text, translator, lang_code):
    """
    Translate text using googletrans API.
    """
    if translator is None:
        return text
    translated = translator.translate(text, dest=lang_code)
    return translated.text
