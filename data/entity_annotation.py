import re

import spacy

_NLP_EN = None
_NLP_ZH = None
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = len(_CJK_RE.findall(text))
    return cjk / max(1, len(text))


def detect_ner_lang(text: str) -> str:
    """Return ``zh`` if text is predominantly Chinese, else ``en``."""
    return "zh" if _cjk_ratio(text) >= 0.15 else "en"


def _get_nlp(lang: str = "en"):
    global _NLP_EN, _NLP_ZH
    if lang == "zh":
        if _NLP_ZH is None:
            _NLP_ZH = spacy.load("zh_core_web_sm")
        return _NLP_ZH
    if _NLP_EN is None:
        _NLP_EN = spacy.load("en_core_web_sm")
    return _NLP_EN


def annotate_entities(text: str, *, lang: str | None = None) -> dict:
    lang = lang or detect_ner_lang(text)
    doc = _get_nlp(lang)(text)
    token_entity = {}
    for ent in doc.ents:
        for token in ent:
            token_entity[token.i] = ent.label_
    return token_entity


def extract_entity_spans(text: str, *, lang: str | None = None) -> list[dict]:
    lang = lang or detect_ner_lang(text)
    doc = _get_nlp(lang)(text)
    return [
        {"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
        for ent in doc.ents
    ]
