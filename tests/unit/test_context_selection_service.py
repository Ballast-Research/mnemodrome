"""#64: prompt-aware context selection: ranking, threshold, dedupe, budget,
hash, fail-soft, and the HTTP route. Pure fakes, no store, no network."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from src.services import context_selection_service as cs
from src.services.context_selection_service import Candidate


class FakeVector:
    """Returns canned hits; records the query vectors it was given."""

    def __init__(self, facts=(), learnings=(), sessions=(), enabled=True, delay=0.0):
        self.facts, self.learnings, self.sessions = (
            list(facts),
            list(learnings),
            list(sessions),
        )
        self.enabled = enabled
        self.delay = delay
        self.embed_calls = 0
        self.embedded: list[str] = []
        self.vectors_seen: list = []

    def is_enabled(self):
        return self.enabled

    async def embed_text(self, text, role="query"):
        self.embed_calls += 1
        self.embedded.append(text)
        return [0.1, 0.2, 0.3]

    async def _hits(self, hits, min_score, query_vector):
        if self.delay:
            await asyncio.sleep(self.delay)
        self.vectors_seen.append(query_vector)
        return [h for h in hits if h["score"] >= (min_score or 0)]

    async def search_similar_facts(
        self, query_text, limit=5, min_score=None, query_vector=None
    ):
        return await self._hits(self.facts, min_score, query_vector)

    async def search_similar_learnings(
        self, query_text, limit=5, min_score=None, query_vector=None
    ):
        return await self._hits(self.learnings, min_score, query_vector)

    async def search_similar_sessions(
        self, query_text, limit=5, min_score=None, query_vector=None
    ):
        return await self._hits(self.sessions, min_score, query_vector)


class FakeGraph:
    def __init__(self, records=(), fail=False):
        self.records = list(records)
        self.fail = fail
        self.calls: list = []

    async def temporal_query_by_entities(self, entity_uuids, days=7, limit=10):
        self.calls.append((list(entity_uuids), days, limit))
        if self.fail:
            raise RuntimeError("graph down")
        return self.records


def fact(i, e1, rel, e2, score, **kw):
    return {
        "id": i,
        "neo4j_uuid": f"r{i}",
        "entity1": e1,
        "relation": rel,
        "entity2": e2,
        "score": score,
        "entity1_uuid": kw.get("u1", f"{e1}-u"),
        "entity2_uuid": kw.get("u2", f"{e2}-u"),
        "context": kw.get("context"),
        "timestamp": kw.get("timestamp", "2026-11-20T10:00:00"),
    }


def learning(i, title, content, score):
    return {
        "id": i,
        "title": title,
        "content": content,
        "score": score,
        "timestamp": None,
    }


def session(i, summary, score):
    return {"id": i, "summary": summary, "score": score, "timestamp": "2026-07-01"}


def rel(src, rtype, tgt, context=None):
    return {
        "source": {"name": src, "uuid": f"{src}-u"},
        "r": {"type": rtype, "valid_at": "2026-11-25T00:00:00", "context": context},
        "target": {"name": tgt, "uuid": f"{tgt}-u"},
    }


def run(prompt="how do I rotate the vault token?", **kw):
    kw.setdefault("min_score", 0.55)
    return asyncio.run(cs.select_context(prompt, **kw))


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------


class TestRanking:
    def test_orders_by_score_then_kind_then_id(self):
        cands = [
            Candidate("session:a", "session", "s", 0.7),
            Candidate("fact:b", "fact", "f2", 0.7),
            Candidate("fact:a", "fact", "f1", 0.7),
            Candidate("learning:z", "learning", "l", 0.9),
        ]
        assert [c.id for c in cs.rank(cands)] == [
            "learning:z",
            "fact:a",
            "fact:b",
            "session:a",
        ]

    def test_order_is_stable_whatever_the_input_order(self):
        hits = [
            fact(1, "A", "USES", "B", 0.8),
            fact(2, "C", "USES", "D", 0.8),
            fact(3, "E", "USES", "F", 0.7),
        ]
        one = run(vector_service=FakeVector(facts=hits))
        two = run(vector_service=FakeVector(facts=list(reversed(hits))))
        assert [i["id"] for i in one["items"]] == [i["id"] for i in two["items"]]
        assert one["content_hash"] == two["content_hash"]

    def test_project_boost_lifts_an_item_naming_the_project(self):
        cands = [
            Candidate("fact:x", "fact", "Other thing USES Redis", 0.70),
            Candidate("fact:y", "fact", "Mnemodrome USES Qdrant", 0.69),
        ]
        ranked = cs.rank(cands, project="mnemodrome")
        assert ranked[0].id == "fact:y"

    def test_prompt_is_embedded_once_and_reused(self):
        vec = FakeVector(
            facts=[fact(1, "A", "USES", "B", 0.8)],
            learnings=[learning(2, "T", "body", 0.8)],
            sessions=[session(3, "summary", 0.8)],
        )
        run(vector_service=vec)
        assert vec.embed_calls == 1
        assert vec.vectors_seen == [[0.1, 0.2, 0.3]] * 3


# --------------------------------------------------------------------------
# Threshold
# --------------------------------------------------------------------------


class TestThreshold:
    def test_drops_items_below_threshold(self):
        vec = FakeVector(
            facts=[
                fact(1, "Vault", "STORES", "token", 0.80),
                fact(2, "TV", "IS", "Vizio", 0.53),
            ]
        )
        res = run(vector_service=vec)
        assert [i["id"] for i in res["items"]] == ["fact:r1"]
        assert res["stats"]["below_threshold"] == 1

    def test_nothing_above_threshold_returns_empty_with_reason(self):
        vec = FakeVector(facts=[fact(1, "TV", "IS", "Vizio", 0.53)])
        res = run(vector_service=vec)
        assert res["items"] == []
        assert res["text"] == ""
        assert res["content_hash"] == ""
        assert res["reason"] == "nothing_above_threshold"

    def test_project_boost_can_cross_the_threshold(self):
        vec = FakeVector(facts=[fact(1, "Mnemodrome", "USES", "Qdrant", 0.53)])
        assert run(vector_service=vec)["items"] == []
        boosted = run(vector_service=vec, project="Mnemodrome")
        assert [i["id"] for i in boosted["items"]] == ["fact:r1"]

    def test_apply_threshold_counts(self):
        kept, dropped = cs.apply_threshold(
            [Candidate("a", "fact", "x", 0.5), Candidate("b", "fact", "y", 0.6)], 0.55
        )
        assert [c.id for c in kept] == ["b"] and dropped == 1


# --------------------------------------------------------------------------
# Dedupe
# --------------------------------------------------------------------------


class TestDedupe:
    def test_at_most_one_session_summary(self):
        vec = FakeVector(
            sessions=[
                session(1, "Worked on X/Twitter automation", 0.9),
                session(2, "Prepared the OSS release", 0.85),
                session(3, "Escoffier recipe import", 0.8),
            ]
        )
        res = run(vector_service=vec)
        assert [i["kind"] for i in res["items"]] == ["session"]
        assert res["items"][0]["id"] == "session:1"

    def test_near_duplicate_text_is_dropped(self):
        vec = FakeVector(
            learnings=[
                learning(
                    1, "Vault token rotation", "Rotate the token with bin/run", 0.9
                ),
                learning(
                    2, "Vault token rotation", "Rotate the token with bin/run.", 0.85
                ),
            ]
        )
        res = run(vector_service=vec)
        assert [i["id"] for i in res["items"]] == ["learning:1"]
        assert res["stats"]["duplicate"] == 1

    def test_same_triple_from_vector_and_graph_is_kept_once(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        graph = FakeGraph(
            [rel("Vault", "STORES", "token"), rel("Vault", "RUNS_ON", "platform")]
        )
        res = run(vector_service=vec, graph_service=graph)
        texts = [i["text"] for i in res["items"]]
        assert sum(t.startswith("Vault STORES token") for t in texts) == 1
        assert any(t.startswith("Vault RUNS_ON platform") for t in texts)

    def test_exclude_ids_are_not_returned(self):
        vec = FakeVector(
            facts=[
                fact(1, "Vault", "STORES", "token", 0.9),
                fact(2, "Vault", "USES", "AppRole", 0.8),
            ]
        )
        res = run(vector_service=vec, exclude_ids=["fact:r1"])
        assert [i["id"] for i in res["items"]] == ["fact:r2"]
        assert res["stats"]["excluded"] == 1

    def test_all_excluded_reason(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        res = run(vector_service=vec, exclude_ids=["fact:r1"])
        assert res["items"] == [] and res["reason"] == "all_excluded"

    def test_different_items_with_shared_words_are_kept(self):
        kept, _ = cs.dedupe(
            [
                Candidate("a", "fact", "Vault STORES deploy token", 0.9),
                Candidate("b", "fact", "Vault RUNS_ON platform host", 0.8),
            ]
        )
        assert [c.id for c in kept] == ["a", "b"]


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


class TestBudget:
    def test_rendered_block_fits_budget(self):
        hits = [
            fact(i, f"Entity{i}", "RELATES_TO", f"Thing{i}", 0.9 - i / 100)
            for i in range(30)
        ]
        res = run(vector_service=FakeVector(facts=hits), budget_chars=500)
        assert 0 < res["chars"] <= 500
        assert res["chars"] == len(res["text"])
        assert res["stats"]["over_budget"] > 0
        assert res["text"].startswith(cs.BLOCK_HEADER)
        assert res["text"].endswith(cs.BLOCK_FOOTER)

    def test_long_item_is_clipped(self):
        vec = FakeVector(learnings=[learning(1, "Long", "word " * 500, 0.9)])
        res = run(vector_service=vec, budget_chars=1500)
        assert len(res["items"]) == 1
        assert len(res["items"][0]["text"]) <= cs.ITEM_MAX_CHARS
        assert res["items"][0]["text"].endswith("...")

    def test_skips_an_item_that_does_not_fit_and_keeps_smaller_ones(self):
        big = Candidate("a", "learning", "x" * 390, 0.9)
        small = Candidate("b", "fact", "A USES B", 0.8)
        kept, skipped = cs.fit_budget([big, small], budget_chars=200)
        assert [c.id for c in kept] == ["b"] and skipped == 1

    def test_budget_is_clamped(self):
        res = run(
            vector_service=FakeVector(facts=[fact(1, "A", "USES", "B", 0.9)]),
            budget_chars=5,
        )
        assert res["budget_chars"] == cs.MIN_BUDGET_CHARS
        assert len(res["items"]) == 1

    def test_default_budget_is_1500(self):
        hits = [
            learning(
                i, f"Title {i}", f"distinct content number {i} " * 15, 0.9 - i / 100
            )
            for i in range(20)
        ]
        res = asyncio.run(
            cs.select_context("a prompt", vector_service=FakeVector(learnings=hits))
        )
        assert res["budget_chars"] == 1500 and res["chars"] <= 1500


# --------------------------------------------------------------------------
# Hash, graph expansion, fail-soft
# --------------------------------------------------------------------------


class TestHashAndGraph:
    def test_hash_changes_with_content_only(self):
        a = [Candidate("fact:1", "fact", "A USES B", 0.9)]
        b = [Candidate("fact:1", "fact", "A USES B", 0.5)]
        c = [Candidate("fact:1", "fact", "A USES C", 0.9)]
        assert cs.content_hash(a) == cs.content_hash(b)
        assert cs.content_hash(a) != cs.content_hash(c)
        assert cs.content_hash(a).startswith("sha256:")

    def test_graph_expansion_seeds_from_top_fact_entities(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.8)])
        graph = FakeGraph([rel("Vault", "RUNS_ON", "platform")])
        res = run(vector_service=vec, graph_service=graph, graph_days=30)
        assert graph.calls and set(graph.calls[0][0]) == {"Vault-u", "token-u"}
        assert graph.calls[0][1] == 30
        exp = [i for i in res["items"] if i["kind"] == "relationship"]
        assert exp and exp[0]["why"] == "graph:Vault"
        assert exp[0]["score"] == pytest.approx(0.8 * cs.GRAPH_DECAY)

    def test_graph_items_below_threshold_are_dropped(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.6)])
        graph = FakeGraph([rel("Vault", "RUNS_ON", "platform")])
        res = run(vector_service=vec, graph_service=graph)
        assert [i["kind"] for i in res["items"]] == ["fact"]
        assert graph.calls == []  # 0.6 * decay < threshold: no query at all

    def test_graph_failure_keeps_vector_items(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        res = run(vector_service=vec, graph_service=FakeGraph(fail=True))
        assert [i["id"] for i in res["items"]] == ["fact:r1"]
        assert res["reason"] is None


class TestFailSoft:
    def test_vector_unavailable(self):
        res = run(vector_service=FakeVector(enabled=False))
        assert res["items"] == [] and res["reason"] == "vector_unavailable"
        res = run(vector_service=None)
        assert res["reason"] == "vector_unavailable"

    def test_prompt_too_short(self):
        assert (
            run(prompt=" a ", vector_service=FakeVector())["reason"]
            == "prompt_too_short"
        )

    def test_embedding_failed(self):
        vec = FakeVector()

        async def no_vector(text, role="query"):
            return []

        vec.embed_text = no_vector
        assert run(vector_service=vec)["reason"] == "embedding_failed"

    def test_timeout_returns_empty_quickly(self):
        vec = FakeVector(facts=[fact(1, "A", "USES", "B", 0.9)], delay=2.0)
        res = run(vector_service=vec, timeout_ms=50)
        assert res["items"] == [] and res["reason"] == "timeout"
        assert res["stats"]["elapsed_ms"] < 1000

    def test_internal_error_returns_reason(self):
        vec = FakeVector()

        async def boom(*a, **k):
            raise ValueError("bad payload")

        vec.search_similar_facts = boom
        res = run(vector_service=vec)
        assert res["items"] == [] and res["reason"] == "error:ValueError"

    def test_malformed_hits_are_skipped(self):
        vec = FakeVector(
            facts=[{"id": 1, "score": 0.9}],
            learnings=[{"id": 2, "score": 0.9}],
            sessions=[{"id": 3, "score": 0.9, "summary": ""}],
        )
        res = run(vector_service=vec)
        assert res["items"] == [] and res["reason"] is not None


# --------------------------------------------------------------------------
# MCP tool and HTTP route
# --------------------------------------------------------------------------


@pytest.fixture
def http_client():
    import src.mcp_server as ms

    ms.mcp._session_manager = None
    app = ms.build_mcp_http_app(
        "streamable-http",
        mode="off",
        keys_file="",
        legacy_token="",
        exempt_paths=("/health",),
    )
    vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
    with (
        patch.object(ms, "MNEMODROME_HOOK_TOKEN", ""),
        patch.object(ms, "get_vector_service", lambda: vec),
        patch("src.config.SELECT_CONTEXT_GRAPH_EXPANSION", False),
        TestClient(app) as client,
    ):
        yield client
    ms.mcp._session_manager = None
    ms._auth_middleware = None


class TestEndpoints:
    def test_route_returns_selection(self, http_client):
        r = http_client.post(
            "/select-context",
            json={
                "prompt": "rotate the vault token",
                "project": "infra",
                "budget_chars": 800,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body) >= {
            "items",
            "text",
            "content_hash",
            "chars",
            "budget_chars",
            "reason",
        }
        assert body["items"][0]["id"] == "fact:r1"
        assert body["budget_chars"] == 800

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"prompt": ""},
            {"prompt": "x", "exclude_ids": "a"},
            {"prompt": "x", "budget_chars": "9"},
        ],
    )
    def test_route_rejects_bad_body(self, http_client, payload):
        assert http_client.post("/select-context", json=payload).status_code == 400

    def test_route_is_a_hook_route(self):
        import src.mcp_server as ms

        assert "/select-context" in ms.HOOK_ROUTE_PATHS

    @staticmethod
    def _auth_app(mode, keys_file="", legacy=""):
        import src.mcp_server as ms

        ms.mcp._session_manager = None
        return ms.build_mcp_http_app(
            "streamable-http",
            mode=mode,
            keys_file=keys_file,
            legacy_token=legacy,
            exempt_paths=("/health",),
        )

    def test_route_401_when_hook_token_missing_or_wrong(self):
        import src.mcp_server as ms
        from src.services import agent_auth

        legacy = agent_auth.generate_key()
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        body = {"prompt": "rotate the vault token"}
        app = self._auth_app("off", legacy=legacy)
        try:
            with (
                patch.object(ms, "MNEMODROME_HOOK_TOKEN", legacy),
                patch.object(ms, "get_vector_service", lambda: vec),
                patch("src.config.SELECT_CONTEXT_GRAPH_EXPANSION", False),
                TestClient(app) as client,
            ):
                missing = client.post("/select-context", json=body)
                wrong = client.post(
                    "/select-context",
                    json=body,
                    headers={"Authorization": "Bearer not-the-token"},
                )
                right = client.post(
                    "/select-context",
                    json=body,
                    headers={"Authorization": f"Bearer {legacy}"},
                )
        finally:
            ms.mcp._session_manager = None
            ms._auth_middleware = None
        assert missing.status_code == 401
        assert wrong.status_code == 401
        assert missing.json() == {"error": "Unauthorized"}
        assert right.status_code == 200
        assert vec.embed_calls == 1  # rejected calls never reach selection

    def test_route_401_in_enforce_without_a_valid_key(self, tmp_path):
        import src.mcp_server as ms
        from src.services import agent_auth

        keys = tmp_path / "keys.json"
        key = agent_auth.add_agent(keys, "hooks")
        legacy = agent_auth.generate_key()
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        body = {"prompt": "rotate the vault token"}
        app = self._auth_app("enforce", keys_file=str(keys), legacy=legacy)
        try:
            with (
                patch.object(ms, "MNEMODROME_HOOK_TOKEN", legacy),
                patch.object(ms, "get_vector_service", lambda: vec),
                patch("src.config.SELECT_CONTEXT_GRAPH_EXPANSION", False),
                TestClient(app) as client,
            ):
                codes = [
                    client.post("/select-context", json=body, headers=h).status_code
                    for h in (
                        {},
                        {"Authorization": "Bearer not-a-key"},
                        {"Authorization": f"Bearer {key}"},
                        {"Authorization": f"Bearer {legacy}"},
                    )
                ]
        finally:
            ms.mcp._session_manager = None
            ms._auth_middleware = None
        assert codes == [401, 401, 200, 200]

    def test_mcp_tool_returns_json(self):
        import src.mcp_server as ms

        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        with (
            patch.object(ms, "get_vector_service", lambda: vec),
            patch("src.config.SELECT_CONTEXT_GRAPH_EXPANSION", False),
        ):
            out = json.loads(asyncio.run(ms.select_context("rotate the vault token")))
        assert out["items"][0]["id"] == "fact:r1"
        assert out["content_hash"].startswith("sha256:")


# --------------------------------------------------------------------------
# FR-015 / FR-016: the query is the message; short messages add context_hint
# --------------------------------------------------------------------------


class TestQuery:
    def test_query_is_the_prompt_itself(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        run(prompt="how do I rotate the vault token?", vector_service=vec)
        assert vec.embedded == ["how do I rotate the vault token?"]

    def test_project_is_not_part_of_the_query(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        run(prompt="rotate the token", project="Atlas", vector_service=vec)
        assert vec.embedded == ["rotate the token"]

    def test_short_prompt_is_embedded_with_context_hint(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        res = run(
            prompt="A",
            context_hint="Option A: rotate the vault token now. Option B: wait.",
            vector_service=vec,
        )
        assert vec.embedded == [
            "A\nOption A: rotate the vault token now. Option B: wait."
        ]
        assert res["reason"] is None and res["items"]

    def test_short_prompt_without_hint_is_too_short(self):
        vec = FakeVector()
        assert run(prompt="A", vector_service=vec)["reason"] == "prompt_too_short"
        assert vec.embed_calls == 0

    def test_blank_hint_is_ignored(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        run(prompt="rotate it", context_hint="   ", vector_service=vec)
        assert vec.embedded == ["rotate it"]

    def test_hint_keeps_its_tail(self):
        hint = "x" * 50 + "y" * cs.HINT_MAX_CHARS
        q = cs.build_query("yes", hint)
        assert q == "yes\n" + "y" * cs.HINT_MAX_CHARS

    def test_long_prompt_is_clipped(self):
        q = cs.build_query("p" * (cs.PROMPT_MAX_CHARS + 50), None)
        assert len(q) == cs.PROMPT_MAX_CHARS

    def test_route_passes_context_hint(self, http_client):
        r = http_client.post(
            "/select-context",
            json={"prompt": "yes", "context_hint": "rotate the vault token?"},
        )
        assert r.status_code == 200
        assert r.json()["items"][0]["id"] == "fact:r1"

    def test_route_rejects_non_string_hint(self, http_client):
        r = http_client.post(
            "/select-context", json={"prompt": "yes", "context_hint": 5}
        )
        assert r.status_code == 400

    def test_mcp_tool_accepts_context_hint(self):
        import src.mcp_server as ms

        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        with (
            patch.object(ms, "get_vector_service", lambda: vec),
            patch("src.config.SELECT_CONTEXT_GRAPH_EXPANSION", False),
        ):
            out = json.loads(
                asyncio.run(ms.select_context("ok", context_hint="the vault token"))
            )
        assert vec.embedded == ["ok\nthe vault token"]
        assert out["items"][0]["id"] == "fact:r1"


# --------------------------------------------------------------------------
# Counters (Clarify Q5): counts only, never prompt text
# --------------------------------------------------------------------------


class TestCounters:
    def setup_method(self):
        cs.counters.reset()

    def test_calls_empty_reasons_and_latency_are_counted(self):
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        run(vector_service=vec)
        run(prompt="a", vector_service=vec)
        run(prompt="yes", context_hint="the vault token", vector_service=vec)
        d = cs.counters.as_dict()
        assert d["calls"] == 3
        assert d["empty"] == 1
        assert d["with_hint"] == 1
        assert d["reasons"] == {"prompt_too_short": 1}
        assert d["items"] == 2
        assert sum(d["latency_ms"].values()) == 3

    def test_error_reasons_are_grouped(self):
        vec = FakeVector()

        async def boom(*a, **k):
            raise ValueError("bad")

        vec.search_similar_facts = boom
        run(vector_service=vec)
        assert cs.counters.as_dict()["reasons"] == {"error": 1}

    def test_counters_hold_no_prompt_text(self):
        secret_prompt = "rotate the zebra-unicorn token please"
        vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])
        run(prompt=secret_prompt, context_hint="zebra hint", vector_service=vec)
        dumped = json.dumps(cs.counters.as_dict())
        assert "zebra" not in dumped and "unicorn" not in dumped

    def test_prompt_is_never_logged(self):
        from loguru import logger

        lines: list[str] = []
        sink = logger.add(lines.append, level="DEBUG")
        try:
            vec = FakeVector(facts=[fact(1, "Vault", "STORES", "token", 0.9)])

            async def boom(*a, **k):
                raise ValueError("zebra-unicorn in the message")

            run(prompt="zebra-unicorn prompt", vector_service=vec)
            vec.search_similar_learnings = boom
            run(prompt="zebra-unicorn prompt", vector_service=vec)
        finally:
            logger.remove(sink)
        assert lines and not any("zebra" in line for line in lines)

    def test_health_shows_counters_to_an_authenticated_caller(self, tmp_path):
        import src.mcp_server as ms
        from src.services import agent_auth

        keys = tmp_path / "keys.json"
        key = agent_auth.add_agent(keys, "tester")
        ms.mcp._session_manager = None
        app = ms.build_mcp_http_app(
            "streamable-http",
            mode="enforce",
            keys_file=str(keys),
            legacy_token="",
            exempt_paths=("/health",),
        )
        try:
            with TestClient(app) as client:
                anon = client.get("/health").json()
                authed = client.get(
                    "/health", headers={"Authorization": f"Bearer {key}"}
                ).json()
        finally:
            ms.mcp._session_manager = None
            ms._auth_middleware = None
        assert "select_context" not in anon
        assert set(authed["select_context"]) >= {"calls", "empty", "latency_ms"}


# --------------------------------------------------------------------------
# Calibration script (pure parts; the store part is run by a maintainer)
# --------------------------------------------------------------------------


def _load_calibration_module():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[2] / "scripts" / "calibrate_select_context.py"
    )
    spec = importlib.util.spec_from_file_location("calibrate_select_context", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCalibration:
    def test_threshold_replay_and_recency_tie_break(self):
        from datetime import date

        cal = _load_calibration_module()
        today = date(2026, 12, 1)
        cands = [
            Candidate(
                "learning:old", "learning", "old note on tokens", 0.6, day="2026-06-01"
            ),
            Candidate(
                "learning:new", "learning", "new note on vault", 0.6, day="2026-11-30"
            ),
            Candidate("fact:low", "fact", "low fact", 0.4),
        ]
        no_rec = cal.select_at(cands, 0.55, 1500, False, today)
        rec = cal.select_at(cands, 0.55, 1500, True, today)
        assert [c.id for c in no_rec] == ["learning:new", "learning:old"]  # id order
        assert [c.id for c in rec] == ["learning:new", "learning:old"]
        assert rec[0].score > rec[1].score  # recency only breaks the tie
        assert [c.score for c in cands] == [0.6, 0.6, 0.4]  # input not mutated
        assert cal.select_at(cands, 0.7, 1500, False, today) == []
        assert 0 < cal.recency_bonus("2026-11-30", today) <= cal.RECENCY_TIE
        assert cal.recency_bonus("", today) == 0.0
