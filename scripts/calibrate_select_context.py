#!/usr/bin/env python3
"""
Threshold calibration for select_context (#64), read-only.

Runs a sample of real user messages through the select_context retrieval
(one embedding per message, vector search over facts, learnings and sessions,
optional graph expansion) with a low score floor, then replays rank,
threshold, dedupe and budget at several thresholds. Use it to choose
SELECT_CONTEXT_MIN_SCORE for your embedder, and to see whether a small
recency tie-breaker changes the result (Clarify Q3; v1 ranks without it).

Read-only: no collection, alias or registry is created or checked (the
vector service is opened without its start-up setup); Qdrant is only
queried, Neo4j only read, the embedder only embeds. Nothing is logged per
message and message text is never written: the report refers to messages
by their index in the sample file.

Sample file: a JSON list. Each entry is an object with "prompt" (required)
and "context_hint" (optional); other keys are ignored.

Run it where the server's environment is set (same Qdrant, Neo4j and
embedder settings as the server, for example inside the server container):

    uv run python scripts/calibrate_select_context.py \\
        --sample sample.json --out calibration.json \\
        [--thresholds 0.45,0.50,0.55,0.60,0.65] [--floor 0.30] [--no-graph]

The report (--out) holds, per message index, every candidate (id, kind,
score, day, text) and the ids each threshold selects, for a judge to rate.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.services import context_selection_service as cs  # noqa: E402

RECENCY_TIE = 0.01  # at most +0.01: a tie-breaker, never a ranking signal
RECENCY_HALF_LIFE_DAYS = 28


def recency_bonus(day: str, today: date) -> float:
    try:
        age = (today - date.fromisoformat(day)).days
    except ValueError:
        return 0.0
    return RECENCY_TIE * math.pow(0.5, max(age, 0) / RECENCY_HALF_LIFE_DAYS)


def select_at(
    candidates: list[cs.Candidate],
    threshold: float,
    budget_chars: int,
    recency: bool,
    today: date,
) -> list[cs.Candidate]:
    """The pure select_context steps on a copy of the candidates."""
    cands = copy.deepcopy(candidates)
    if recency:
        for c in cands:
            c.score = min(1.0, c.score + recency_bonus(c.day, today))
    ranked = cs.rank(cands)
    kept, _ = cs.apply_threshold(ranked, threshold)
    kept, _ = cs.dedupe(kept)
    kept, _ = cs.fit_budget(kept, budget_chars)
    return kept


async def open_read_only() -> tuple[Any, Any]:
    """Vector service without start-up setup (no collection or alias writes)."""
    from qdrant_client import QdrantClient

    from src.services.neo4j_service import neo4j_service
    from src.services.vector_service import create_vector_service

    svc = create_vector_service()
    if not svc.enabled:
        raise SystemExit("QDRANT_ENABLED is false: nothing to calibrate")
    svc.embedder = svc._build_embedder()
    if not await svc.embedder.initialize():
        raise SystemExit(f"embedder {svc.embed_provider!r} did not start")
    svc.client = QdrantClient(host=svc.qdrant_host, port=svc.qdrant_port)
    svc._initialized = True
    return svc, neo4j_service


def summarize(rows: list[list[cs.Candidate]]) -> dict[str, Any]:
    sizes = [len(r) for r in rows]
    chars = [len(cs.render_block(r)) for r in rows]
    return {
        "messages": len(rows),
        "empty": sum(1 for n in sizes if n == 0),
        "items_mean": round(statistics.mean(sizes), 2) if sizes else 0,
        "chars_mean": round(statistics.mean(chars), 1) if chars else 0,
        "chars_max": max(chars) if chars else 0,
    }


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="JSON report for the judge")
    ap.add_argument("--thresholds", default="0.45,0.50,0.55,0.60,0.65")
    ap.add_argument("--floor", type=float, default=0.30)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--graph-days", type=int, default=30)
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()

    entries = json.loads(args.sample.read_text())
    if not isinstance(entries, list):
        raise SystemExit("sample must be a JSON list")
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    today = date.today()

    vector, graph = await open_read_only()
    per_message: list[dict[str, Any]] = []
    candidates_by_msg: list[list[cs.Candidate]] = []
    for idx, entry in enumerate(entries):
        query = cs.build_query(entry.get("prompt"), entry.get("context_hint"))
        cands: list[cs.Candidate] = []
        error = None
        if len(query) >= cs.MIN_QUERY_CHARS:
            try:
                cands = await cs._gather_candidates(
                    query,
                    vector,
                    None if args.no_graph else graph,
                    args.floor,
                    args.graph_days,
                )
            except Exception as e:  # report and go on; never print the text
                error = type(e).__name__
        candidates_by_msg.append(cands)
        per_message.append(
            {
                "index": idx,
                "error": error,
                "candidates": [
                    {**c.as_item(), "day": c.day} for c in cs.rank(copy.deepcopy(cands))
                ],
            }
        )

    summary: dict[str, Any] = {}
    print(f"messages: {len(entries)}, floor {args.floor}, budget {args.budget}")
    print("threshold  recency  empty  items/msg  chars/msg  chars max")
    for t in thresholds:
        for recency in (False, True):
            picked = [
                select_at(c, t, args.budget, recency, today) for c in candidates_by_msg
            ]
            key = f"{t:.2f}{'+recency' if recency else ''}"
            summary[key] = summarize(picked)
            for row, sel in zip(per_message, picked, strict=True):
                row.setdefault("selected", {})[key] = [c.id for c in sel]
            s = summary[key]
            print(
                f"{t:9.2f}  {'on ' if recency else 'off'}      {s['empty']:5d}"
                f"  {s['items_mean']:9.2f}  {s['chars_mean']:9.1f}  {s['chars_max']:9d}"
            )

    scores = [c.score for cands in candidates_by_msg for c in cands]
    if scores:
        q = statistics.quantiles(scores, n=10) if len(scores) > 1 else scores
        print("candidate score deciles:", ", ".join(f"{x:.3f}" for x in q))
    if args.out:
        args.out.write_text(
            json.dumps(
                {"summary": summary, "messages": per_message}, indent=2, default=str
            )
        )
        print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
