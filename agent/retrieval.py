"""Лексический RAG - разбиение Markdown по разделам и BM25."""
import math
import re
from collections import Counter
from agent.db import ROOT


def tokenize(text):
    return re.findall(r"[a-zа-яё0-9]+", text.lower().replace("ё", "е"))


def load_chunks():
    chunks = []
    for path in (ROOT / "data/rules.md", ROOT / "data/courses.md"):
        text = path.read_text(encoding="utf-8")
        for idx, part in enumerate(re.split(r"(?m)(?=^#{1,2} )", text)):
            if not part.strip():
                continue
            lines = part.strip().splitlines()
            title = lines[0].lstrip("# ")
            chunks.append({"source": path.name, "id": f"{path.stem}-{idx}",
                           "title": title, "text": part.strip()})
    return chunks


CHUNKS = load_chunks()
COUNTS = [Counter(tokenize(c["text"])) for c in CHUNKS]
LENGTHS = [sum(count.values()) for count in COUNTS]
AVG_LENGTH = sum(LENGTHS) / len(LENGTHS)
DF = Counter(term for count in COUNTS for term in count)


def search(query, top_k=3):
    terms = set(tokenize(query))
    ranks = []
    for i, count in enumerate(COUNTS):
        score = 0.0
        for term in terms:
            tf = count[term]
            if tf:
                idf = math.log(1 + (len(CHUNKS) - DF[term] + .5) / (DF[term] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * LENGTHS[i] / AVG_LENGTH))
        ranks.append((score, i))
    return [dict(CHUNKS[i], score=round(score, 3))
            for score, i in sorted(ranks, reverse=True)[:top_k] if score > 0]
