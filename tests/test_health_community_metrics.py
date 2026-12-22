"""SHM#6 /health 社区指标测试
==========================
验证 _compute_community_metrics 三条聚合查询的正确性（真实 OverGraphStore）
与 _CommunityMetricsCache 的 TTL / stale-while-error / 失败冷却语义（计数桩）。
"""
from __future__ import annotations

import time

import pytest

import observability.health as _health
from observability.health import (
    HealthChecker,
    _CommunityMetricsCache,
    _compute_community_metrics,
)


def _seed_community(store, cid: str, summary: str, members: list[str]) -> None:
    """直接 typed upsert 造 CommunityNode + COMMUNITY_MEMBER 边（绕过 05 guard）。"""
    props = {
        "id": cid,
        "name": "dream_test_comm",
        "summary": summary,
        "leiden_score": 0.0,
        "created_at": time.time(),
    }
    with store.batch_write_txn() as (txn, db):
        txn.stage([{"op": "upsert_node", "labels": ["CommunityNode"],
                    "key": cid, "props": props}])
        for mid in members:
            txn.stage([{"op": "upsert_edge",
                        "from": {"labels": ["CommunityNode"], "key": cid},
                        "to": {"labels": ["EpisodeNode"], "key": mid},
                        "label": "COMMUNITY_MEMBER", "props": {}}])


class _CountingStore:
    """计数桩：query_cypher 每次调用计数，可切换失败（返回 []）。"""

    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def query_cypher(self, query, params=None):
        self.calls += 1
        if self.fail:
            return []
        return [[1]]


class TestComputeCommunityMetrics:
    """指标正确性（真实临时 OverGraphStore）。"""

    def test_mixed_metrics(self, overgraph_store):
        for eid in ["e1", "e2", "e3"]:
            overgraph_store.create_episode({"id": eid, "content": f"content {eid}"})
        _seed_community(overgraph_store, "A", "real summary", ["e1", "e2"])  # 2 成员
        _seed_community(overgraph_store, "B", "b summary", ["e3"])           # 1 成员
        _seed_community(overgraph_store, "C", "", [])                        # 0 成员+空摘要

        m = _compute_community_metrics(overgraph_store)
        assert m["total"] == 3
        assert m["placeholder_ratio"] == pytest.approx(1 / 3)
        assert m["single_node_ratio"] == pytest.approx(2 / 3)

    def test_empty_store_zero_metrics(self, overgraph_store):
        m = _compute_community_metrics(overgraph_store)
        assert m == {"total": 0, "placeholder_ratio": 0.0, "single_node_ratio": 0.0}


class TestCommunityMetricsCache:
    """缓存行为（计数桩，独立实例，不污染模块级缓存）。"""

    def test_cache_hit_no_requery(self):
        store = _CountingStore()
        cache = _CommunityMetricsCache(max_age=60.0)
        cache.get_or_refresh(store)
        assert store.calls == 3
        cache.get_or_refresh(store)
        assert store.calls == 3, "TTL 内命中不应重扫"

    def test_cache_expiry_requeries(self):
        store = _CountingStore()
        cache = _CommunityMetricsCache(max_age=60.0)
        cache.get_or_refresh(store)
        assert store.calls == 3
        cache._last = 0.0  # 拨回过期
        cache.get_or_refresh(store)
        assert store.calls == 6

    def test_failure_cold_returns_zero(self):
        store = _CountingStore(fail=True)
        cache = _CommunityMetricsCache(max_age=60.0)
        m = cache.get_or_refresh(store)
        assert m == {"total": 0, "placeholder_ratio": 0.0, "single_node_ratio": 0.0}

    def test_failure_keeps_stale(self):
        store = _CountingStore()
        cache = _CommunityMetricsCache(max_age=60.0)
        cache.get_or_refresh(store)  # 成功 → metrics {1, 1.0, 1.0}
        store.fail = True
        cache._last = 0.0  # 拨回过期触发重算
        m = cache.get_or_refresh(store)
        assert m == {"total": 1, "placeholder_ratio": 1.0, "single_node_ratio": 1.0}

    def test_failure_cooldown_no_linear_rescan(self):
        store = _CountingStore(fail=True)
        cache = _CommunityMetricsCache(max_age=60.0)
        for _ in range(5):
            cache.get_or_refresh(store)
        assert store.calls == 3, "失败也推进 _last → 冷却期内只扫一轮 3 条"
        cache._last = 0.0  # 拨回过期
        cache.get_or_refresh(store)
        assert store.calls == 6, "过期后再重试一轮（+3）"


class TestHealthCheckIntegration:
    """check() 把社区指标赋值到 HealthCheckResult 三字段。"""

    def test_check_populates_community_fields(self, overgraph_store, monkeypatch):
        for eid in ["e1", "e2"]:
            overgraph_store.create_episode({"id": eid, "content": f"content {eid}"})
        _seed_community(overgraph_store, "A", "real summary", ["e1", "e2"])

        # 独立缓存，避免污染模块级 _COMMUNITY_METRICS_CACHE
        fresh = _CommunityMetricsCache(max_age=60.0)
        monkeypatch.setattr(_health, "_COMMUNITY_METRICS_CACHE", fresh)

        result = HealthChecker(graph_store=overgraph_store).check()
        assert result.community_total == 1
        assert result.community_placeholder_ratio == 0.0
        assert result.community_single_node_ratio == 0.0
