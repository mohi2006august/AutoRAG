"""Synthetic question generation from the corpus (FR-02).

A question generated from a chunk makes that chunk trivially retrievable: it
shares the chunk's exact wording. So the generators produce three kinds:

* factoid     the question reuses the source sentence's wording (easy).
* paraphrase  synonyms and re-templated phrasing reduce lexical overlap.
* multi_hop   the answer needs two sentences, often from different documents.

`TemplateGenerator` mines declarative facts offline. `ClaudeGenerator` asks a
Claude model for questions and keeps only those whose evidence quote is found
verbatim in the passage.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from autorag.corpus import Corpus
from autorag.llm import LLMClient, LLMError, default_client, parse_json
from autorag.log import get_logger
from autorag.text import STOPWORDS, content_words, is_heading, normalise_answer, sentence_spans
from autorag.types import Document, QuestionType, Span

log = get_logger(__name__)

FactKind = Literal["definition", "relation", "numeric"]

_SUBJECT = r"(?P<subj>(?:[Tt]he |[Aa]n? |[Ee]ach |[Ee]very )?[A-Za-z][\w.\-]*(?: [\w.\-]+){0,5}?)"
_DEFINITION_RE = re.compile(
    rf"^{_SUBJECT} (?P<verb>is|are) (?P<obj>(?:an?|the|one|two|three|four|five)\b.{{4,220}}?)\.?$"
)
_RELATION_VERBS = (
    "accepts|assigns|buffers|caps|checks|compresses|computes|controls|covers|creates|defines|"
    "deletes|encrypts|exposes|fires|forecasts|forwards|groups|holds|keeps|limits|measures|"
    "merges|moves|needs|persists|prints|promotes|records|reads|rejects|replays|reports|"
    "requires|selects|sends|sets|splits|stores|supports|tracks|uses|writes"
)
_RELATION_RE = re.compile(rf"^{_SUBJECT} (?P<verb>{_RELATION_VERBS}) (?P<obj>.{{3,220}}?)\.?$")
_NUMBER_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?\s?(?:%|percent|ms|milliseconds?|seconds?|minutes?|hours?|days?|"
    r"years?|MB|GB|TB|KB|bytes?(?: per point)?|points(?: per second)?|threads|replicas|"
    r"attempts|snapshots|shards|nodes))\b"
)
_PRONOUN_SUBJECTS = {"it", "this", "these", "they", "that", "there", "those", "which"}

# Content-word synonyms used to paraphrase questions.
SYNONYMS = {
    "accept": "take in",
    "assign": "allocate",
    "buffer": "hold back",
    "cap": "bound",
    "cluster": "deployment",
    "component": "part",
    "compress": "shrink",
    "control": "govern",
    "cover": "span",
    "create": "produce",
    "data": "records",
    "default": "standard",
    "delete": "remove",
    "disk": "storage device",
    "encrypt": "protect",
    "error": "failure",
    "expose": "publish",
    "file": "on-disk object",
    "forecast": "predict",
    "forward": "relay",
    "hold": "contain",
    "keep": "retain",
    "leader": "primary",
    "limit": "cap",
    "log": "journal",
    "measure": "track",
    "memory": "RAM",
    "merge": "combine",
    "move": "shift",
    "node": "server",
    "persist": "save",
    "point": "data point",
    "query": "request",
    "read": "fetch",
    "record": "log",
    "reject": "refuse",
    "replica": "copy",
    "require": "need",
    "segment": "data file",
    "send": "transmit",
    "setting": "option",
    "shard": "partition",
    "store": "save",
    "support": "allow",
    "token": "credential",
    "track": "follow",
    "use": "rely on",
    "write": "store",
    "bucket": "container",
}


@dataclass(frozen=True)
class Fact:
    doc_id: str
    start: int
    end: int
    sentence: str
    kind: FactKind
    subject: str
    verb: str
    obj: str

    @property
    def span(self) -> Span:
        return Span(doc_id=self.doc_id, start=self.start, end=self.end)

    @property
    def subject_key(self) -> str:
        return " ".join(content_words(self.subject))


@dataclass(frozen=True)
class GeneratedQuestion:
    question: str
    answer: str
    evidence: tuple[Span, ...]
    qtype: QuestionType


class QuestionGenerator(Protocol):
    name: str

    def generate(
        self, corpus: Corpus, counts: dict[QuestionType, int], seed: int
    ) -> list[GeneratedQuestion]: ...


def _base_verb(verb: str) -> str:
    head, _, rest = verb.partition(" ")
    if head.endswith("ies"):
        head = head[:-3] + "y"
    elif head.endswith(("sses", "shes", "ches", "xes", "zes")):
        head = head[:-2]
    elif head.endswith("s") and not head.endswith("ss"):
        head = head[:-1]
    return f"{head} {rest}".strip()


def _lower_article(subject: str) -> str:
    """Lower-case a sentence-initial word unless it looks like a name (TideDB, TQL)."""
    first, _, rest = subject.partition(" ")
    if first[:1].isupper() and not any(ch.isupper() for ch in first[1:]):
        first = first.lower()
    return f"{first} {rest}".strip()


def _strip_article(subject: str) -> str:
    return re.sub(r"^(?:the|a|an|each|every)\s+", "", subject, flags=re.IGNORECASE)


def _synonymise(text: str, rng: random.Random, rate: float = 0.7) -> str:
    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        lower = word.lower()
        singular = lower[:-1] if lower.endswith("s") and lower[:-1] in SYNONYMS else lower
        if singular in SYNONYMS and rng.random() < rate:
            replacement = SYNONYMS[singular]
            return replacement + (
                "s" if singular != lower and not replacement.endswith("s") else ""
            )
        return word

    return re.sub(r"[A-Za-z]+", swap, text)


def extract_facts(document: Document) -> list[Fact]:
    """Declarative sentences that can be turned into questions."""
    facts: list[Fact] = []
    for start, end in sentence_spans(document.text):
        sentence = document.text[start:end]
        if is_heading(sentence) or sentence.lstrip().startswith(("-", "*", "|")):
            continue
        clean = sentence.rstrip(".")
        for kind, pattern in (("definition", _DEFINITION_RE), ("relation", _RELATION_RE)):
            match = pattern.match(clean)
            if not match:
                continue
            subject = match.group("subj").strip()
            obj = match.group("obj").strip()
            if (
                subject.split()[-1].lower() in _PRONOUN_SUBJECTS
                or subject.lower() in _PRONOUN_SUBJECTS
            ):
                continue
            if not content_words(obj) or len(obj.split()) > 40:
                continue
            facts.append(
                Fact(document.doc_id, start, end, sentence, kind, subject, match.group("verb"), obj)
            )
            break
        number = _NUMBER_RE.search(sentence)
        if number:
            facts.append(
                Fact(
                    document.doc_id,
                    start,
                    end,
                    sentence,
                    "numeric",
                    subject="",
                    verb="",
                    obj=number.group("num"),
                )
            )
    return facts


class TemplateGenerator:
    """Offline generator: pattern-mined facts rendered through question templates."""

    name = "template"

    # -- per-type renderers ----------------------------------------------------

    def _factoid(self, fact: Fact, rng: random.Random) -> GeneratedQuestion | None:
        if fact.kind == "definition":
            question = f"What {fact.verb} {_lower_article(fact.subject)}?"
        elif fact.kind == "relation":
            question = f"What does {_lower_article(fact.subject)} {_base_verb(fact.verb)}?"
        else:
            cloze = fact.sentence.replace(fact.obj, "____", 1)
            question = f'What value completes this statement: "{cloze}"'
        return GeneratedQuestion(question, fact.obj, (fact.span,), "factoid")

    def _paraphrase(self, fact: Fact, rng: random.Random) -> GeneratedQuestion | None:
        subject = _synonymise(_strip_article(fact.subject), rng)
        if fact.kind == "definition":
            template = rng.choice(
                [
                    "How would you describe {s}?",
                    "Explain what {s} refers to in this system.",
                    "In plain terms, what does {s} mean here?",
                ]
            )
            question = template.format(s=subject)
        elif fact.kind == "relation":
            verb = _base_verb(fact.verb)
            verb = SYNONYMS.get(verb, verb)
            question = rng.choice(
                [
                    f"Which thing does {subject} {verb}?",
                    f"What does {subject} {verb}, according to the documentation?",
                ]
            )
        else:
            rest = _synonymise(fact.sentence.replace(fact.obj, "how much", 1), rng)
            question = f"According to the docs, {rest[0].lower()}{rest[1:].rstrip('.')}?"
        if normalise_answer(question) == normalise_answer(fact.sentence):
            return None
        return GeneratedQuestion(question, fact.obj, (fact.span,), "paraphrase")

    def _multi_hop(
        self, first: Fact, second: Fact, bridge: bool, rng: random.Random
    ) -> GeneratedQuestion | None:
        if bridge:
            # first: "X uses Y."  second: "Y is Z."  ->  hide Y, ask for Z. Finding Z
            # needs the first sentence to identify Y and the second to define it.
            masked = _mask_term(first.sentence, second.subject)
            if masked is None:
                return None
            question = (
                f'In the statement "{masked}", the blank is a term defined elsewhere in the '
                "documentation. What is its definition?"
            )
            answer = second.obj
        else:
            # Two facts about the same subject from different sentences.
            question = (
                f"What {first.verb} {_lower_article(first.subject)}, and what does it "
                f"{_base_verb(second.verb)}?"
            )
            answer = f"{first.obj}; {second.obj}"
        return GeneratedQuestion(question, answer, (first.span, second.span), "multi_hop")

    def _pairs(self, facts: Sequence[Fact]) -> list[tuple[Fact, Fact, bool]]:
        definitions = defaultdict(list)
        for fact in facts:
            if fact.kind == "definition" and fact.subject_key:
                definitions[fact.subject_key].append(fact)
        pairs: list[tuple[Fact, Fact, bool]] = []
        for fact in facts:
            if fact.kind != "relation":
                continue
            object_words = content_words(fact.obj)
            object_text = " ".join(object_words)
            for key, defs in definitions.items():
                for definition in defs:
                    if (
                        definition.span == fact.span
                        or definition.doc_id == fact.doc_id
                        and abs(definition.start - fact.start) < 1
                    ):
                        continue
                    # Bridge only through a real term mention: a multi-word term
                    # anywhere in the object, or a one-word term that heads it.
                    multi_word = " " in key and f" {key} " in f" {object_text} "
                    heads = bool(object_words) and object_words[0] == key
                    if (multi_word or heads) and key != fact.subject_key:
                        pairs.append((fact, definition, True))
                    elif key == fact.subject_key and normalise_answer(
                        fact.obj
                    ) not in normalise_answer(definition.obj):
                        pairs.append((definition, fact, False))
        unique = {(a.span, b.span): (a, b, bridge) for a, b, bridge in pairs}
        return list(unique.values())

    def generate(
        self, corpus: Corpus, counts: dict[QuestionType, int], seed: int
    ) -> list[GeneratedQuestion]:
        rng = random.Random(seed)
        facts = [fact for doc in corpus.documents for fact in extract_facts(doc)]
        if not facts:
            log.warning("no_facts_found", documents=len(corpus))
            return []
        # Interleave documents so one long document does not dominate.
        by_doc: dict[str, list[Fact]] = defaultdict(list)
        for fact in facts:
            by_doc[fact.doc_id].append(fact)
        for doc_facts in by_doc.values():
            rng.shuffle(doc_facts)
        order: list[Fact] = []
        while any(by_doc.values()):
            for doc_id in sorted(by_doc):
                if by_doc[doc_id]:
                    order.append(by_doc[doc_id].pop())

        out: list[GeneratedQuestion] = []
        seen: set[str] = set()

        def add(candidate: GeneratedQuestion | None) -> bool:
            if candidate is None:
                return False
            key = normalise_answer(candidate.question)
            if key in seen:
                return False
            seen.add(key)
            out.append(candidate)
            return True

        renderers: dict[QuestionType, Callable[[Fact, random.Random], GeneratedQuestion | None]] = {
            "factoid": self._factoid,
            "paraphrase": self._paraphrase,
        }
        for qtype, render in renderers.items():
            made = 0
            for fact in order:
                if made >= counts.get(qtype, 0):
                    break
                made += add(render(fact, rng))
            if made < counts.get(qtype, 0):
                log.warning("generator_shortfall", qtype=qtype, wanted=counts[qtype], made=made)

        pairs = self._pairs(order)
        rng.shuffle(pairs)
        wanted = counts.get("multi_hop", 0)
        made = 0
        compound_subjects: set[str] = set()
        for first, second, bridge in pairs:
            if made >= wanted:
                break
            if not bridge:
                # One "what is X, and what does it do" question per subject is plenty.
                if first.subject_key in compound_subjects:
                    continue
                compound_subjects.add(first.subject_key)
            made += add(self._multi_hop(first, second, bridge, rng))
        if made < wanted:
            log.warning("generator_shortfall", qtype="multi_hop", wanted=wanted, made=made)
        return out


# -- Claude ----------------------------------------------------------------------

_QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["question", "answer", "evidence_quotes"],
    "additionalProperties": False,
}
_SYSTEM = (
    "You write evaluation questions for a retrieval-augmented QA system. Each question must "
    "be answerable from the passages alone, have a short factual answer, and must not be "
    "answerable from general knowledge. Copy each evidence quote verbatim from the passages: "
    "it must be one or more complete sentences that justify the answer."
)
_INSTRUCTIONS: dict[QuestionType, str] = {
    "factoid": "Write one direct factual question about the passage.",
    "paraphrase": (
        "Write one question about the passage the way a real user would ask it: use your own "
        "words and avoid reusing the passage's distinctive phrases, so keyword search alone "
        "would struggle."
    ),
    "multi_hop": (
        "Write one question whose answer requires combining a fact from passage A with a fact "
        "from passage B. Give one evidence quote from each passage."
    ),
}


class ClaudeGenerator:
    """Questions from a Claude model, kept only if their evidence is found verbatim."""

    def __init__(
        self,
        model: str,
        client: LLMClient | None = None,
        on_usage: Callable[[str, int, int], None] | None = None,
    ) -> None:
        self.name = model
        self._client = client
        self._on_usage = on_usage

    def _ask(self, qtype: QuestionType, passages: Sequence[tuple[str, str]]) -> dict | None:
        labelled = "\n\n".join(f"Passage {label}:\n{text}" for label, text in passages)
        client = self._client or default_client()
        try:
            response = client.complete(
                model=self.name,
                system=_SYSTEM,
                user=f"{labelled}\n\n{_INSTRUCTIONS[qtype]}",
                max_tokens=4096,
                effort="low",
                json_schema=_QUESTION_SCHEMA,
            )
        except LLMError as exc:
            log.warning("question_generation_failed", model=self.name, error=str(exc))
            return None
        if self._on_usage:
            self._on_usage(response.model, response.input_tokens, response.output_tokens)
        return parse_json(response)

    @staticmethod
    def _locate(quote: str, documents: Sequence[Document]) -> Span | None:
        pattern = re.compile(r"\s+".join(re.escape(w) for w in quote.split()))
        for doc in documents:
            match = pattern.search(doc.text)
            if match:
                return Span(doc_id=doc.doc_id, start=match.start(), end=match.end())
        return None

    def generate(
        self, corpus: Corpus, counts: dict[QuestionType, int], seed: int
    ) -> list[GeneratedQuestion]:
        rng = random.Random(seed)
        passages = [
            (doc, doc.text[s:e])
            for doc in corpus.documents
            for s, e in _paragraph_windows(doc.text)
        ]
        out: list[GeneratedQuestion] = []
        for qtype, wanted in counts.items():
            attempts = 0
            made = 0
            while made < wanted and attempts < wanted * 3 and passages:
                attempts += 1
                if qtype == "multi_hop":
                    (doc_a, text_a), (doc_b, text_b) = rng.sample(passages, 2)
                    docs, shown = [doc_a, doc_b], [("A", text_a), ("B", text_b)]
                else:
                    doc_a, text_a = rng.choice(passages)
                    docs, shown = [doc_a], [("A", text_a)]
                reply = self._ask(qtype, shown)
                if not reply or not reply["evidence_quotes"]:
                    continue
                spans = [self._locate(q, docs) for q in reply["evidence_quotes"]]
                if any(s is None for s in spans):
                    log.debug("question_rejected_unverified_quote", question=reply["question"])
                    continue
                out.append(
                    GeneratedQuestion(reply["question"], reply["answer"], tuple(spans), qtype)  # type: ignore[arg-type]
                )
                made += 1
        return out


def _mask_term(sentence: str, term: str) -> str | None:
    """Blank out the mention of `term` (any article, plural or case); None if absent."""
    words = [re.escape(w) for w in _strip_article(term).split()]
    pattern = re.compile(r"\b(?:(?:the|a|an)\s+)?" + r"[\s-]+".join(words) + r"s?\b", re.IGNORECASE)
    masked, replaced = pattern.subn("____", sentence, count=1)
    return masked if replaced else None


def _paragraph_windows(text: str, max_sentences: int = 4) -> list[tuple[int, int]]:
    spans = [s for s in sentence_spans(text) if not is_heading(text[s[0] : s[1]])]
    return [
        (spans[i][0], spans[min(i + max_sentences, len(spans)) - 1][1])
        for i in range(0, len(spans), max_sentences)
    ]


def load_generator(
    name: str,
    client: LLMClient | None = None,
    on_usage: Callable[[str, int, int], None] | None = None,
) -> QuestionGenerator:
    if name == "template":
        return TemplateGenerator()
    if name.startswith("claude-"):
        return ClaudeGenerator(name, client, on_usage)
    raise ValueError(f"unknown question generator {name!r}; use 'template' or a Claude model id")


def content_overlap(question: str, evidence: str) -> float:
    """Share of the question's content words that appear in its evidence."""
    q = {w for w in content_words(question) if w not in STOPWORDS}
    return len(q & set(content_words(evidence))) / len(q) if q else 0.0
