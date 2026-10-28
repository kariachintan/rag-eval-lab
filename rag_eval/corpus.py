"""Corpus and question loading. Everything is synthetic."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold_doc: str | None       # None = unanswerable from the corpus
    gold_answer: str | None

    @property
    def answerable(self) -> bool:
        return self.gold_doc is not None


def _load(path: Path, key: str) -> list[dict]:
    if not path.exists():
        raise DataError(f"not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{path}: invalid JSON: {exc}") from exc
    items = data.get(key) if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise DataError(f"{path}: expected an object with a '{key}' list")
    return items


def load_corpus(path: Path = DATA / "corpus.json") -> list[Document]:
    docs = []
    for raw in _load(path, "documents"):
        try:
            docs.append(Document(str(raw["id"]), str(raw["title"]), str(raw["text"])))
        except KeyError as exc:
            raise DataError(f"document missing key {exc}") from exc
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise DataError("duplicate document ids")
    return docs


def load_questions(path: Path = DATA / "questions.json") -> list[Question]:
    out = []
    for raw in _load(path, "questions"):
        try:
            out.append(Question(str(raw["id"]), str(raw["question"]), raw.get("gold_doc"), raw.get("gold_answer")))
        except KeyError as exc:
            raise DataError(f"question missing key {exc}") from exc
    return out
