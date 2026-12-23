"""SHM#6 社区保留策略（软归档）测试
================================
验证 _persist_community_retention：旧社区软归档（archived=true + archived_at 有值）、
新社区不动、活跃成员保护、sidecar 覆盖保护、开关关闭零动作、幂等、未归档数下降。
软归档唯一写操作 = SET archived/archived_at，无物理删除。
"""
from __future__ import annotations

import asyncio
import time

import pytest

from config.settings import CommunityConfig
from core.dream_pipeline import DreamPipeline


def _cfg(enabled: bool = True, window: float = 30.0, interval: float = 0.0) -> CommunityConfig:
    return CommunityConfig(
        retention_enabled=enabled,
        retention_window_days=window,
        retention_min_interval_s=interval,
    )


def _patch_settings(monkeypatch, cfg: CommunityConfig) -> None:
    """让 get_settings() 返回指定 community 配置（窗口/开关/间隔可注入）。"""
    import config.settings as s

    class _FakeSettings:
        pass

    fake = _FakeSettings()
    fake.community = cfg
    monkeypatch.setattr(s, "_settings", fake)


def _seed_episode(store, eid: str, archived: bool = False) -> str:
    store.create_episode({"id": eid, "content": f"content-{eid}", "archived": archived})
    return eid


def _seed_community(store, cid: str, created_at: float, members=(), archived: bool = False) -> str:
    props = {
        "id": cid,
        "name": "dream_test_comm",
        "summary": "summary",
        "leiden_score": 0.0,
        "created_at": created_at,
    }
    if archived:
        props["archived"] = True
    with store.batch_write_txn() as (txn, db):
        txn.stage([{"op": "upsert_node", "labels": ["CommunityNode"],
                    "key": cid, "props": props}])
        for mid in members:
            txn.stage([{"op": "upsert_edge",
                        "from": {"labels": ["CommunityNode"], "key": cid},
                        "to": {"labels": ["EpisodeNode"], "key": mid},
                        "label": "COMMUNITY_MEMBER", "props": {}}])
    return cid


def _community_props(store, cid: str) -> dict:
    rows = store.get_episodes_batch([cid])
    return rows[0] if rows else {}


def _unarchived_count(store) -> int:
    result = store._locked_execute_gql(
        "MATCH (c:CommunityNode) "
        "WHERE c.archived IS NULL OR c.archived = false "
        "RETURN count(*) AS cnt"
    )
    rows = list((result or {}).get("rows") or [])
    if not rows:
        return 0
    row = rows[0]
    if isinstance(row, dict):
        return int(row.get("cnt", 0) or 0)
    return int(row[0] if isinstance(row, (list, tuple)) else 0)


def _run(pipe, store, now):
    return asyncio.run(pipe._persist_community_retention(store, now=now))


NOW = time.time()
DAY = 86400.0


class TestCommunityRetention:
    def test_old_community_archived(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg())
        _seed_community(overgraph_store, "old_c", NOW - 40 * DAY, members=())
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats["archived"] == 1, stats
        props = _community_props(overgraph_store, "old_c")
        assert props.get("archived") is True
        assert props.get("archived_at") not in (None, 0, "")

    def test_new_community_untouched(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg())
        _seed_community(overgraph_store, "new_c", NOW, members=())
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats["archived"] == 0, stats
        assert _community_props(overgraph_store, "new_c").get("archived") not in (True, "true", 1)

    def test_active_member_protected(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg())
        _seed_episode(overgraph_store, "ep_active", archived=False)
        _seed_community(overgraph_store, "old_c", NOW - 40 * DAY, members=["ep_active"])
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats["skipped_protected"] == 1, stats
        assert stats["archived"] == 0, stats
        assert _community_props(overgraph_store, "old_c").get("archived") not in (True, "true", 1)

    def test_sidecar_covered_skipped(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg())
        _seed_community(overgraph_store, "old_c", NOW - 40 * DAY, members=())
        overgraph_store._community_members_index = {"old_c": ["epX"]}
        overgraph_store._community_members_index_attempted = True
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats["skipped_sidecar"] == 1, stats
        assert stats["archived"] == 0, stats
        assert _community_props(overgraph_store, "old_c").get("archived") not in (True, "true", 1)

    def test_disabled_zero_action(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg(enabled=False))
        _seed_community(overgraph_store, "old_c", NOW - 40 * DAY, members=())
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats == {"scanned": 0, "archived": 0, "skipped_sidecar": 0, "skipped_protected": 0}
        assert _community_props(overgraph_store, "old_c").get("archived") not in (True, "true", 1)

    def test_idempotent(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg(interval=0.0))
        _seed_community(overgraph_store, "old_c", NOW - 40 * DAY, members=())
        pipe = DreamPipeline()
        first = _run(pipe, overgraph_store, NOW)
        assert first["archived"] == 1, first
        second = _run(pipe, overgraph_store, NOW)
        assert second["archived"] == 0, second

    def test_unarchived_count_drops(self, overgraph_store, monkeypatch):
        _patch_settings(monkeypatch, _cfg())
        _seed_episode(overgraph_store, "ep_active", archived=False)
        _seed_community(overgraph_store, "old_a", NOW - 40 * DAY, members=())
        _seed_community(overgraph_store, "old_b", NOW - 45 * DAY, members=())
        _seed_community(overgraph_store, "old_protected", NOW - 50 * DAY, members=["ep_active"])
        before = _unarchived_count(overgraph_store)
        assert before == 3, before
        stats = _run(DreamPipeline(), overgraph_store, NOW)
        assert stats["archived"] == 2, stats
        after = _unarchived_count(overgraph_store)
        assert before - after == 2, (before, after)
