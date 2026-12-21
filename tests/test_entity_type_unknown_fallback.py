"""SHM#7 缺类型兜底改为 Unknown 测试
====================================
验证三处 entity_type 默认值 "Person" → "Unknown"：
- _EntityView 缺 type → "Unknown"
- create_entity 不传 type → 落库 "Unknown"
- link_entity_to_episode 不传 type → 落库 "Unknown"
- 显式传型仍覆盖默认（07 接线回归守护）
"""
from __future__ import annotations

from core.dream_pipeline import _EntityView, _classify_entity_type


def _create_episode(store, eid: str, content: str = "c") -> None:
    store.create_episode({
        "id": eid, "content": content, "tau_initial": 1.0,
        "fact_track": "active", "archived": False,
    })


class TestEntityViewFallback:
    def test_empty_props_unknown(self):
        assert _EntityView({}).entity_type == "Unknown"

    def test_missing_entity_type_unknown(self):
        assert _EntityView({"name": "x"}).entity_type == "Unknown"


class TestStoreDefaultFallback:
    def test_create_entity_default_unknown(self, overgraph_store):
        overgraph_store.create_entity("某实体")
        assert overgraph_store.get_entity("某实体")["entity_type"] == "Unknown"

    def test_link_entity_default_unknown(self, overgraph_store):
        _create_episode(overgraph_store, "ep1")
        overgraph_store.link_entity_to_episode("某实体", "ep1")
        assert overgraph_store.get_entity("某实体")["entity_type"] == "Unknown"


class TestExplicitTypeStillWins:
    def test_create_entity_explicit_type(self, overgraph_store):
        overgraph_store.create_entity("Alice", entity_type="Person")
        assert overgraph_store.get_entity("Alice")["entity_type"] == "Person"

    def test_classify_unchanged(self):
        # 07 接线行为不因 08 改变
        assert _classify_entity_type("OpenAI Inc") == "Organization"
