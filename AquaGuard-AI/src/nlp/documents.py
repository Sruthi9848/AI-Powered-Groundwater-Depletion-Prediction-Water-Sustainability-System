"""Extract, clean, tag, and summarise PDF / DOCX / TXT reports."""
from __future__ import annotations

import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

TERMS = ["groundwater", "aquifer", "recharge", "extraction", "water table", "monsoon",
         "rainwater harvesting", "check dam", "percolation tank", "drip irrigation",
         "over-exploited", "semi-critical", "borewell", "piezometer", "drought"]
STATES = ["Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Maharashtra", "Gujarat",
          "Rajasthan", "Punjab", "Haryana", "Uttar Pradesh", "Bihar", "West Bengal", "Odisha",
          "Kerala", "Madhya Pradesh", "Chhattisgarh", "Jharkhand", "Assam", "Delhi", "Goa"]
MEASURE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mbgl|m bgl|metres?|meters?|mm|bcm|ham|%)(?![a-z])", re.I)


def extract_pages(name: str, data: bytes) -> list[str]:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text() for page in doc]
    elif suffix == ".docx":
        import docx
        pages = ["\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)]
    elif suffix == ".txt":
        pages = data.decode("utf-8", errors="replace").split("\f")
    else:
        raise ValueError("Use PDF, DOCX or TXT.")
    if not any(p.strip() for p in pages):
        raise ValueError(f"No text found in {name}. Scanned PDFs need OCR first.")
    return pages


def clean_pages(pages: list[str]) -> list[str]:
    """Drop page numbers and lines repeated on most pages (headers/footers)."""
    split = [[l.strip() for l in p.splitlines() if l.strip()] for p in pages]
    counts = Counter(l for lines in split for l in set(lines))
    repeated = {l for l, n in counts.items() if len(pages) >= 3 and n > 0.6 * len(pages)}
    return [re.sub(r"\s+", " ", " ".join(
        l for l in lines if l not in repeated and not re.fullmatch(r"(page\s*)?\d+", l, re.I)))
        for lines in split]


def entities(text: str, districts: list[str] | None = None) -> dict[str, list[str]]:
    """Rule-based NER (spaCy EntityRuler): transparent and needs no model download."""
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER"})
    ruler.add_patterns([{"label": "STATE", "pattern": s} for s in STATES]
                       + [{"label": "DISTRICT", "pattern": d} for d in districts or []]
                       + [{"label": "WATER_TERM", "pattern": t} for t in TERMS])
    nlp.max_length = len(text) + 1
    found: dict[str, Counter] = {k: Counter() for k in ("STATE", "DISTRICT", "WATER_TERM")}
    for ent in nlp(text).ents:
        found[ent.label_][ent.text.lower() if ent.label_ == "WATER_TERM" else ent.text] += 1
    out = {k: [w for w, _ in c.most_common(20)] for k, c in found.items()}
    out["YEAR"] = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", text)))
    out["MEASUREMENT"] = list(dict.fromkeys(m.group(0) for m in MEASURE.finditer(text)))[:30]
    return out


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 6]


def summarize(text: str, n: int = 5) -> list[str]:
    """Extractive: sentences closest to the document's TF-IDF centre, in original order."""
    sents = sentences(text)
    if len(sents) <= n:
        return sents
    m = TfidfVectorizer(stop_words="english").fit_transform(sents)
    scores = m @ np.asarray(m.mean(axis=0)).ravel()
    return [sents[i] for i in sorted(np.argsort(scores)[-n:])]


def keywords(text: str, n: int = 12) -> list[str]:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), token_pattern=r"[A-Za-z][A-Za-z\-]{2,}")
    m = vec.fit_transform(sentences(text) or [text])
    order = np.asarray(m.sum(axis=0)).ravel().argsort()[::-1][:n]
    return [vec.get_feature_names_out()[i] for i in order]


def process(name: str, data: bytes, districts: list[str] | None = None) -> dict:
    pages = clean_pages(extract_pages(name, data))
    full = " ".join(pages)
    return {"name": name, "pages": pages, "summary": summarize(full),
            "keywords": keywords(full), "entities": entities(full, districts)}
