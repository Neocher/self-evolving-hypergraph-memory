"""SHM#6 单节点社区不落库测试
==============================
验证 _persist_one_community 顶部 guard：社区聚类成员数 < 2 时跳过写入，
杜绝单节点占位社区（CommunityNode / COMMUNITY_MEMBER 边）入库。

沿用 tests/test_dream_pipeline_persist.py 的 helper 风格
（_create_episode / _make_community / _edge_exists），复用 conftest.py
的 overgraph_store fixture，不新增 fixture。
"""
from __future__ import annotations

import asyncio
import time
import uuid

from core.dream_pipeline import DreamPipeline


def _create_episode(overgraph_store, ep_id: str, content: str = "test content") -> None:
    """在 GraphLite 中创建一个 EpisodeNode。"""
    overgraph_store.create_episode({
        "id": ep_id,
        "content": content,
        "created_at": time.time(),
        "tau_initial": 1.0,
        "tau_value": 0.6,
        "source": "test",
        "trust_score": 0.8,
    })


def _make_community(
    cid: str, members: list[str], report: str = "test report"
) -> dict:
    """构造 _persist_communities 期望的 community dict 格式。"""
    return {
        "id": cid,
        "members": members,
        "report": report,
    }


def _edge_exists(overgraph_store, cid: str, eid: str) -> bool:
    """检查 COMMUNITY_MEMBER 边是否存在。"""
    result = overgraph_store.execute_cypher(
        "MATCH (c:CommunityNode {id: $cid})"
        "-[:COMMUNITY_MEMBER]->"
        "(e:EpisodeNode {id: $eid}) RETURN e",
        {"cid": cid, "eid": eid},
    )
    return bool(result)


def _community_exists(overgraph_store, cid: str) -> bool:
    """检查 CommunityNode 是否存在。"""
    result = overgraph_store.execute_cypher(
        "MATCH (c:CommunityNode {id: $cid}) RETURN c",
        {"cid": cid},
    )
    return bool(result)


class TestCommunitySingleNode:
    """TASK-20261211-05：成员数 < 2 的社区不落库，≥2 成员社区照常落库。"""

    def test_two_members_persist(self, overgraph_store):
        """2 成员社区 → created == 1，两成员 COMMUNITY_MEMBER 边均存在。"""
        pipe = DreamPipeline()
        cid = f"c-{uuid.uuid4().hex[:8]}"
        epA = f"epA-{uuid.uuid4().hex[:8]}"
        epB = f"epB-{uuid.uuid4().hex[:8]}"

        for ep_id in [epA, epB]:
            _create_episode(overgraph_store, ep_id, f"content of {ep_id}")

        created = pipe._persist_communities(
            overgraph_store,
            [_make_community(cid, [epA, epB], "2 members")],
            f"dream-{uuid.uuid4().hex[:8]}",
        )
        assert created == 1
        assert _edge_exists(overgraph_store, cid, epA), "epA edge missing"
        assert _edge_exists(overgraph_store, cid, epB), "epB edge missing"

    def test_single_member_not_persisted(self, overgraph_store):
        """1 成员社区 → created == 0，无 COMMUNITY_MEMBER 边、CommunityNode 不存在。"""
        pipe = DreamPipeline()
        cid = f"c-{uuid.uuid4().hex[:8]}"
        epA = f"epA-{uuid.uuid4().hex[:8]}"
        _create_episode(overgraph_store, epA, f"content of {epA}")

        created = pipe._persist_communities(
            overgraph_store,
            [_make_community(cid, [epA], "single node")],
            f"dream-{uuid.uuid4().hex[:8]}",
        )
        assert created == 0
        assert not _edge_exists(overgraph_store, cid, epA), (
            "single-node community must not create COMMUNITY_MEMBER edge"
        )
        assert not _community_exists(overgraph_store, cid), (
            "single-node community must not create CommunityNode"
        )

    def test_empty_members_not_persisted(self, overgraph_store):
        """空成员集 members: [] → created == 0，不建节点、不建边、不抛异常。"""
        pipe = DreamPipeline()
        cid = f"c-{uuid.uuid4().hex[:8]}"

        created = pipe._persist_communities(
            overgraph_store,
            [_make_community(cid, [], "empty members")],
            f"dream-{uuid.uuid4().hex[:8]}",
        )
        assert created == 0
        assert not _community_exists(overgraph_store, cid), (
            "empty community must not create CommunityNode"
        )

    def test_persist_direct_mixed_list(self, overgraph_store):
        """生产路径 _persist_direct 混合列表 [单节点, 2 成员] → 仅 2 成员落库。

        persist_created == 1（单节点社区 created=0 不计入），
        persist_degraded == False（跳过是正常路径，不触发 degraded）。
        """
        pipe = DreamPipeline()
        single_cid = f"cs-{uuid.uuid4().hex[:8]}"
        two_cid = f"c2-{uuid.uuid4().hex[:8]}"
        epS = f"epS-{uuid.uuid4().hex[:8]}"
        epA = f"epA-{uuid.uuid4().hex[:8]}"
        epB = f"epB-{uuid.uuid4().hex[:8]}"

        for ep_id in [epS, epA, epB]:
            _create_episode(overgraph_store, ep_id, f"content of {ep_id}")

        communities = [
            _make_community(single_cid, [epS], "single node"),
            _make_community(two_cid, [epA, epB], "2 members"),
        ]

        persist_created, _deleted, _removed, persist_degraded = asyncio.run(
            pipe._persist_direct(
                overgraph_store, communities, [], [],
                f"dream-{uuid.uuid4().hex[:8]}",
            )
        )

        assert persist_created == 1, (
            f"only the 2-member community should count, got {persist_created}"
        )
        assert persist_degraded is False
        assert not _community_exists(overgraph_store, single_cid), (
            "single-node community must not be persisted via _persist_direct"
        )
        assert _edge_exists(overgraph_store, two_cid, epA), "epA edge missing"
        assert _edge_exists(overgraph_store, two_cid, epB), "epB edge missing"
