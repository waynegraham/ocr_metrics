import unicodedata as ud
import re

# Arabic-Indic digits to ASCII
ARABIC_INDIC = dict(zip("٠١٢٣٤٥٦٧٨٩", "0123456789"))
EXT_ARABIC_INDIC = dict(zip("۰۱۲۳۴۵۶۷۸۹", "0123456789"))

# Unify Hamza forms: map to ء where sensible
HAMZA_FORMS = {
    "أ":"ء","إ":"ء","ؤ":"ء","ئ":"ء","ء":"ء"
}

def normalize_text(s: str, nfc=True, unify_hamza=True, normalize_digits=True,
                   keep_diacritics=True, keep_punctuation=True, collapse_spaces=True):
    if nfc:
        s = ud.normalize("NFC", s)
    if unify_hamza:
        s = "".join(HAMZA_FORMS.get(ch, ch) for ch in s)
    if normalize_digits:
        s = "".join(ARABIC_INDIC.get(ch, EXT_ARABIC_INDIC.get(ch, ch)) for ch in s)
    if not keep_diacritics:
        # Arabic diacritics range
        s = re.sub(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]", "", s)
    if not keep_punctuation:
        s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", s)
    if collapse_spaces:
        s = re.sub(r"\s+", " ", s).strip()
    return s
