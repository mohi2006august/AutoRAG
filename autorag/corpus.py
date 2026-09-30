"""Corpus loading. The corpus key is the root of every cache key downstream."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from autorag.hashing import sha256_hex, stable_hash
from autorag.log import get_logger
from autorag.types import Document

log = get_logger(__name__)

TEXT_SUFFIXES = (".md", ".txt", ".rst")
_TITLE_RE = re.compile(r"^\s{0,3}#\s+(.+?)\s*$", re.MULTILINE)


class CorpusError(ValueError):
    pass


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]

    @cached_property
    def key(self) -> str:
        return stable_hash([(d.doc_id, sha256_hex(d.text)) for d in self.documents])

    @cached_property
    def by_id(self) -> dict[str, Document]:
        return {d.doc_id: d for d in self.documents}

    def __len__(self) -> int:
        return len(self.documents)


def _normalise_newlines(text: str) -> str:
    # Evidence spans are character offsets, so CRLF checkouts must not shift them.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _title_of(text: str, fallback: str) -> str:
    match = _TITLE_RE.search(text)
    return match.group(1) if match else fallback


def _load_jsonl(path: Path) -> list[Document]:
    docs: list[Document] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            text = _normalise_newlines(str(row["text"]))
            doc_id = str(row.get("doc_id") or f"{path.stem}:{line_no}")
            docs.append(Document(doc_id=doc_id, text=text, title=str(row.get("title") or doc_id)))
    return docs


def load_corpus(path: Path | str) -> Corpus:
    """Load a directory of .md/.txt/.rst files, or a .jsonl of {doc_id, text, title}."""
    root = Path(path)
    if not root.exists():
        raise CorpusError(f"corpus path does not exist: {root}")
    if root.is_file():
        if root.suffix != ".jsonl":
            raise CorpusError(f"a corpus file must be .jsonl, got {root.name}")
        docs = _load_jsonl(root)
    else:
        docs = []
        for file in sorted(p for p in root.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES):
            text = _normalise_newlines(file.read_text(encoding="utf-8"))
            doc_id = file.relative_to(root).as_posix()
            docs.append(Document(doc_id=doc_id, text=text, title=_title_of(text, file.stem)))
        for file in sorted(root.rglob("*.jsonl")):
            docs.extend(_load_jsonl(file))
    docs = [d for d in docs if d.text.strip()]
    if not docs:
        raise CorpusError(f"no documents found under {root}")
    ids = [d.doc_id for d in docs]
    if len(set(ids)) != len(ids):
        raise CorpusError("duplicate doc_id in corpus")
    corpus = Corpus(documents=tuple(sorted(docs, key=lambda d: d.doc_id)))
    log.info("corpus_loaded", path=str(root), documents=len(corpus), key=corpus.key[:12])
    return corpus
