"""Prompt-aware context selection (#64, experimental).

`select_context` picks the memory items that fit one user message and returns
them inside a character budget. The query is the message itself (plus, for a
short message, the tail of the previous assistant turn as `context_hint`);
there is no fixed query phrase, no project-name match and no day window on
the search. A project only adds a small ranking boost. It is the shared back end for agent harness
adapters (a prompt hook, a wrapper, a system-prompt builder): every harness
sends the prompt and gets the same ranked, deduplicated, budgeted answer.

Pipeline:
    embed the prompt once -> vector search (facts, learnings, sessions)
    -> optional graph expansion from the top facts' entities
    -> rank -> threshold -> dedupe -> fit the budget -> content hash

The pure steps (rank, threshold, dedupe, budget, hash) take and return plain
`Candidate` lists, so tests need no store. `select_context` never raises: on a
timeout or an internal error it returns an empty result with a `reason`.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

# Rank ties break on kind, then id, so the order is stable across calls.
KIND_ORDER = {"fact": 0, "relationship": 1, "learning": 2, "session": 3}

PROMPT_MAX_CHARS = 2000  # longer prompts are clipped before embedding
HINT_MAX_CHARS = 1000  # context_hint keeps only its tail (clients send ~500)
MIN_QUERY_CHARS = 3  # shorter query (prompt + hint) -> prompt_too_short
PER_KIND_LIMIT = 8  # raw vector hits per collection
GRAPH_SEED_FACTS = 3  # top facts whose entities seed graph expansion
GRAPH_LIMIT = 8  # relationships fetched by graph expansion
GRAPH_DECAY = 0.9  # an expanded relationship scores parent_score * decay
PROJECT_BOOST = 0.03  # added when the item text names the project
MAX_SESSIONS = 1  # session summaries are long and repeat; keep at most one
ITEM_MAX_CHARS = 400  # one item's text is clipped to this length
NEAR_DUP_JACCARD = 0.8  # token overlap at which two texts count as the same
MIN_BUDGET_CHARS = 200
MAX_BUDGET_CHARS = 20000

BLOCK_HEADER = "<!-- MNEMODROME_CONTEXT -->"
BLOCK_FOOTER = "<!-- END_MNEMODROME_CONTEXT -->"


@dataclass
class Candidate:
    """One memory item that might be selected."""

    id: str
    kind: str  # fact | relationship | learning | session
    text: str
    score: float
    why: str = "vector"
    triple: tuple[str, str, str] | None = None
    entity_uuids: tuple[str, ...] = field(default_factory=tuple)
    day: str = ""  # YYYY-MM-DD of the item, "" when unknown (not ranked in v1)

    def as_item(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "score": round(self.score, 4),
            "why": self.why,
        }


# --------------------------------------------------------------------------
# Pure steps
# --------------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def _tokens(text: str) -> set[str]:
    return set(_norm(text).split())


def _date(value: Any) -> str:
    return str(value)[:10] if value else ""


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def render_line(c: Candidate) -> str:
    return f"- [{c.kind}] {c.text}"


def rank(candidates: list[Candidate], project: str | None = None) -> list[Candidate]:
    """Sort by relevance; a small boost when the item names the project.

    Order is deterministic: score desc, then kind, then id.
    """
    proj = _norm(project or "")
    for c in candidates:
        if proj and proj in _norm(c.text):
            c.score = min(1.0, c.score + PROJECT_BOOST)
    return sorted(
        candidates, key=lambda c: (-round(c.score, 6), KIND_ORDER.get(c.kind, 9), c.id)
    )


def apply_threshold(
    candidates: list[Candidate], min_score: float
) -> tuple[list[Candidate], int]:
    kept = [c for c in candidates if c.score >= min_score]
    return kept, len(candidates) - len(kept)


def _near_duplicate(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta, tb = set(na.split()), set(nb.split())
    return len(ta & tb) / len(ta | tb) >= NEAR_DUP_JACCARD


def dedupe(
    candidates: list[Candidate],
    exclude_ids: set[str] | None = None,
    max_sessions: int = MAX_SESSIONS,
) -> tuple[list[Candidate], dict[str, int]]:
    """Drop excluded ids, repeated ids, repeated triples, near-same text and
    extra session summaries. Input must be ranked: the first one wins."""
    exclude_ids = exclude_ids or set()
    kept: list[Candidate] = []
    seen_ids: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    sessions = 0
    dropped = {"excluded": 0, "duplicate": 0}
    for c in candidates:
        if c.id in exclude_ids:
            dropped["excluded"] += 1
            continue
        triple = (
            tuple(_norm(p) for p in c.triple) if c.triple else None  # type: ignore[assignment]
        )
        if (
            c.id in seen_ids
            or (triple is not None and triple in seen_triples)
            or any(_near_duplicate(c.text, k.text) for k in kept)
        ):
            dropped["duplicate"] += 1
            continue
        if c.kind == "session":
            if sessions >= max_sessions:
                dropped["duplicate"] += 1
                continue
            sessions += 1
        kept.append(c)
        seen_ids.add(c.id)
        if triple is not None:
            seen_triples.add(triple)  # type: ignore[arg-type]
    return kept, dropped


def render_block(items: list[Candidate]) -> str:
    if not items:
        return ""
    return "\n".join([BLOCK_HEADER, *(render_line(c) for c in items), BLOCK_FOOTER])


def fit_budget(
    candidates: list[Candidate], budget_chars: int
) -> tuple[list[Candidate], int]:
    """Keep items in rank order while the rendered block fits the budget.

    Each item is clipped to ITEM_MAX_CHARS first. An item that does not fit is
    skipped and smaller ones after it may still fit. Returns (kept, skipped).
    """
    overhead = len(BLOCK_HEADER) + len(BLOCK_FOOTER) + 2  # two newlines
    used = overhead
    kept: list[Candidate] = []
    skipped = 0
    for c in candidates:
        c.text = _clip(c.text, ITEM_MAX_CHARS)
        cost = len(render_line(c)) + 1  # newline
        if used + cost <= budget_chars:
            kept.append(c)
            used += cost
        else:
            skipped += 1
    return kept, skipped


def content_hash(items: list[Candidate]) -> str:
    """Hash of the selected ids and texts, in order. Empty selection -> ""."""
    if not items:
        return ""
    h = hashlib.sha256()
    for c in items:
        h.update(f"{c.id}\x1f{c.text}\x1e".encode())
    return "sha256:" + h.hexdigest()


# --------------------------------------------------------------------------
# Candidate builders (vector and graph result shapes -> Candidate)
# --------------------------------------------------------------------------


def fact_candidate(hit: dict[str, Any]) -> Candidate | None:
    e1, rel, e2 = hit.get("entity1"), hit.get("relation"), hit.get("entity2")
    if not (e1 and rel and e2):
        return None
    text = f"{e1} {rel} {e2}"
    ctx = (hit.get("context") or "").strip()
    if ctx and _norm(ctx) != _norm(text):
        text += f" ({_clip(ctx, 160)})"
    day = _date(hit.get("timestamp"))
    if day:
        text += f" [{day}]"
    ident = hit.get("neo4j_uuid") or hit.get("id")
    uuids = tuple(u for u in (hit.get("entity1_uuid"), hit.get("entity2_uuid")) if u)
    return Candidate(
        id=f"fact:{ident}",
        kind="fact",
        text=text,
        score=float(hit.get("score") or 0.0),
        triple=(str(e1), str(rel), str(e2)),
        entity_uuids=uuids,
        day=day,
    )


def learning_candidate(hit: dict[str, Any]) -> Candidate | None:
    title = (hit.get("title") or "").strip()
    body = (hit.get("content") or "").strip()
    if not (title or body):
        return None
    text = f"{title}: {body}" if title and body else (title or body)
    day = _date(hit.get("timestamp"))
    if day:
        text = f"{_clip(text, ITEM_MAX_CHARS - 13)} [{day}]"
    return Candidate(
        id=f"learning:{hit.get('neo4j_uuid') or hit.get('id')}",
        kind="learning",
        text=text,
        score=float(hit.get("score") or 0.0),
        day=day,
    )


def session_candidate(hit: dict[str, Any]) -> Candidate | None:
    summary = (hit.get("summary") or "").strip()
    if not summary:
        return None
    day = _date(hit.get("timestamp"))
    text = f"{_clip(summary, ITEM_MAX_CHARS - 13)} [{day}]" if day else summary
    return Candidate(
        id=f"session:{hit.get('neo4j_uuid') or hit.get('id')}",
        kind="session",
        text=text,
        score=float(hit.get("score") or 0.0),
        day=day,
    )


def relationship_candidate(
    record: dict[str, Any], parent_score: float, seed_name: str
) -> Candidate | None:
    src, tgt, r = (
        record.get("source") or {},
        record.get("target") or {},
        record.get("r") or {},
    )
    s_name, t_name, rtype = src.get("name"), tgt.get("name"), r.get("type")
    if not (s_name and rtype and t_name):
        return None
    text = f"{s_name} {rtype} {t_name}"
    ctx = (r.get("context") or "").strip()
    if ctx:
        text += f" ({_clip(ctx, 160)})"
    day = _date(r.get("valid_at"))
    if day:
        text += f" [{day}]"
    return Candidate(
        id=f"rel:{src.get('uuid')}:{rtype}:{tgt.get('uuid')}",
        kind="relationship",
        text=text,
        score=parent_score * GRAPH_DECAY,
        why=f"graph:{seed_name}",
        triple=(str(s_name), str(rtype), str(t_name)),
        day=day,
    )


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _result(
    items: list[Candidate],
    budget_chars: int,
    reason: str | None,
    started: float,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    text = render_block(items)
    return {
        "items": [c.as_item() for c in items],
        "text": text,
        "content_hash": content_hash(items),
        "chars": len(text),
        "budget_chars": budget_chars,
        "reason": reason,
        "stats": {
            "candidates": 0,
            "below_threshold": 0,
            "duplicate": 0,
            "excluded": 0,
            "over_budget": 0,
            **(stats or {}),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        },
    }


async def _gather_candidates(
    query: str,
    vector_service: Any,
    graph_service: Any | None,
    min_score: float,
    graph_days: int,
) -> list[Candidate]:
    query_vector = await vector_service.embed_text(query)
    if not query_vector:
        raise _SoftFailError("embedding_failed")

    # Ask the store for slightly less than the threshold so the project boost
    # can lift an item over it; the threshold itself is applied after ranking.
    floor = max(min_score - PROJECT_BOOST, 0.01)
    facts, learnings, sessions = await asyncio.gather(
        vector_service.search_similar_facts(
            query_text=query,
            limit=PER_KIND_LIMIT,
            min_score=floor,
            query_vector=query_vector,
        ),
        vector_service.search_similar_learnings(
            query_text=query,
            limit=PER_KIND_LIMIT,
            min_score=floor,
            query_vector=query_vector,
        ),
        vector_service.search_similar_sessions(
            query_text=query,
            limit=PER_KIND_LIMIT,
            min_score=floor,
            query_vector=query_vector,
        ),
    )

    candidates: list[Candidate] = []
    for hits, build in (
        (facts, fact_candidate),
        (learnings, learning_candidate),
        (sessions, session_candidate),
    ):
        for hit in hits or []:
            c = build(hit)
            if c is not None:
                candidates.append(c)

    if graph_service is not None:
        candidates.extend(
            await _expand_graph(candidates, graph_service, min_score, graph_days)
        )
    return candidates


async def _expand_graph(
    candidates: list[Candidate],
    graph_service: Any,
    min_score: float,
    graph_days: int,
) -> list[Candidate]:
    """Relationships of the entities in the top facts. Failure adds nothing."""
    seeds = sorted(
        (c for c in candidates if c.kind == "fact" and c.entity_uuids),
        key=lambda c: (-c.score, c.id),
    )[:GRAPH_SEED_FACTS]
    seeds = [s for s in seeds if s.score * GRAPH_DECAY >= min_score]
    if not seeds:
        return []
    owner: dict[str, Candidate] = {}
    for s in seeds:
        for u in s.entity_uuids:
            owner.setdefault(u, s)
    try:
        records = await graph_service.temporal_query_by_entities(
            list(owner), days=graph_days, limit=GRAPH_LIMIT
        )
    except Exception as e:  # graph is an optional enrichment
        logger.warning(f"select_context: graph expansion skipped ({type(e).__name__})")
        return []
    out: list[Candidate] = []
    for rec in records or []:
        uuids = [
            (rec.get("source") or {}).get("uuid"),
            (rec.get("target") or {}).get("uuid"),
        ]
        parent = next((owner[u] for u in uuids if u in owner), None)
        if parent is None:
            continue
        seed_name = parent.triple[0] if parent.triple else parent.id
        c = relationship_candidate(rec, parent.score, seed_name)
        if c is not None:
            out.append(c)
    return out


class _SoftFailError(Exception):
    """An expected empty answer with a reason (not an error)."""


def build_query(prompt: str | None, context_hint: str | None = None) -> str:
    """The text to embed: the prompt, then the tail of `context_hint`.

    A short reply ("A", "yes", "go ahead") means little alone; the client sends
    the end of the previous assistant turn as `context_hint` so the reply is
    searched together with the question it answers (FR-016).
    """
    prompt = re.sub(r"\s+", " ", (prompt or "")).strip()[:PROMPT_MAX_CHARS]
    hint = re.sub(r"\s+", " ", (context_hint or "")).strip()
    if len(hint) > HINT_MAX_CHARS:
        hint = hint[-HINT_MAX_CHARS:]
    return "\n".join(p for p in (prompt, hint) if p)


# --------------------------------------------------------------------------
# Counters (no prompt text): calls, empty answers, reasons, latency buckets
# --------------------------------------------------------------------------

LATENCY_BUCKETS_MS = (100, 250, 400, 800, 1200, 2500)


class SelectContextCounters:
    """Process-local counters for select_context (Clarify Q5, SC-005).

    Only counts are kept: never the prompt, the hint or the selected text.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.empty = 0
        self.with_hint = 0
        self.items = 0
        self.chars = 0
        self.reasons: dict[str, int] = {}
        self.latency_ms: dict[str, int] = {
            **{f"le_{b}": 0 for b in LATENCY_BUCKETS_MS},
            "gt_max": 0,
        }

    def record(self, result: dict[str, Any], with_hint: bool) -> None:
        self.calls += 1
        self.with_hint += int(with_hint)
        n = len(result.get("items") or [])
        self.items += n
        self.chars += int(result.get("chars") or 0)
        if not n:
            self.empty += 1
            reason = str(result.get("reason") or "unknown")
            if reason.startswith("error:"):
                reason = "error"
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
        ms = int((result.get("stats") or {}).get("elapsed_ms") or 0)
        bucket = next((f"le_{b}" for b in LATENCY_BUCKETS_MS if ms <= b), "gt_max")
        self.latency_ms[bucket] += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "empty": self.empty,
            "with_hint": self.with_hint,
            "items": self.items,
            "chars": self.chars,
            "reasons": dict(sorted(self.reasons.items())),
            "latency_ms": dict(self.latency_ms),
        }


counters = SelectContextCounters()


async def select_context(
    prompt: str,
    *,
    vector_service: Any,
    graph_service: Any | None = None,
    project: str | None = None,
    budget_chars: int = 1500,
    session_id: str | None = None,
    exclude_ids: list[str] | None = None,
    context_hint: str | None = None,
    min_score: float = 0.55,
    timeout_ms: int = 2500,
    graph_days: int = 30,
) -> dict[str, Any]:
    """Select memory that fits `prompt`, within `budget_chars`. Never raises.

    The embedded query is `prompt` followed by the tail of `context_hint`
    (optional: the end of the previous assistant turn, sent by the client for
    a short message). `session_id` is accepted for the contract and unused:
    nothing is stored per call. Every call updates `counters` (counts only).

    Returns a dict: items, text, content_hash, chars, budget_chars, reason,
    stats. `reason` is None when items were selected, else a short code:
    prompt_too_short, vector_unavailable, embedding_failed,
    nothing_above_threshold, all_excluded, budget_too_small, timeout, error:<Type>.
    """
    started = time.monotonic()
    result = await _select(
        prompt,
        context_hint,
        vector_service=vector_service,
        graph_service=graph_service,
        project=project,
        budget_chars=budget_chars,
        exclude_ids=exclude_ids,
        min_score=min_score,
        timeout_ms=timeout_ms,
        graph_days=graph_days,
        started=started,
    )
    try:
        counters.record(result, with_hint=bool((context_hint or "").strip()))
    except Exception:  # counting must never break an answer
        pass
    return result


async def _select(
    prompt: str,
    context_hint: str | None,
    *,
    vector_service: Any,
    graph_service: Any | None,
    project: str | None,
    budget_chars: int,
    exclude_ids: list[str] | None,
    min_score: float,
    timeout_ms: int,
    graph_days: int,
    started: float,
) -> dict[str, Any]:
    try:
        budget_chars = int(budget_chars)
    except (TypeError, ValueError):
        budget_chars = 1500
    budget_chars = max(MIN_BUDGET_CHARS, min(budget_chars, MAX_BUDGET_CHARS))

    query = build_query(prompt, context_hint)
    if len(query) < MIN_QUERY_CHARS:
        return _result([], budget_chars, "prompt_too_short", started)
    if vector_service is None or not vector_service.is_enabled():
        return _result([], budget_chars, "vector_unavailable", started)

    try:
        candidates = await asyncio.wait_for(
            _gather_candidates(
                query, vector_service, graph_service, min_score, graph_days
            ),
            timeout=max(timeout_ms, 1) / 1000,
        )
    except _SoftFailError as e:
        return _result([], budget_chars, str(e), started)
    except TimeoutError:
        logger.warning(f"select_context timed out after {timeout_ms} ms")
        return _result([], budget_chars, "timeout", started)
    except Exception as e:  # never log the message: it may quote the prompt
        logger.warning(f"select_context failed: {type(e).__name__}")
        return _result([], budget_chars, f"error:{type(e).__name__}", started)

    try:
        stats = {"candidates": len(candidates)}
        ranked = rank(candidates, project)
        kept, stats["below_threshold"] = apply_threshold(ranked, min_score)
        kept, dropped = dedupe(kept, set(exclude_ids or []))
        stats.update(dropped)
        kept, stats["over_budget"] = fit_budget(kept, budget_chars)

        reason = None
        if not kept:
            if stats["candidates"] == stats["below_threshold"]:
                reason = "nothing_above_threshold"
            elif stats["over_budget"]:
                reason = "budget_too_small"
            else:
                reason = "all_excluded"
        result = _result(kept, budget_chars, reason, started, stats)
        logger.debug(
            f"select_context: {len(kept)} item(s), {result['chars']} chars, "
            f"reason={reason}, stats={result['stats']}"
        )
        return result
    except Exception as e:
        logger.warning(f"select_context failed: {type(e).__name__}")
        return _result([], budget_chars, f"error:{type(e).__name__}", started)
