"""SHM#7 实体写入链路接入分类器测试
==================================
验证 _classify_entity_type 接线：EntityDiscoveryEngine._infer_type 的具象类型
原样透传，不确定/异常落 "Unknown"；并验证 dream 写实体时把真实 entity_type
传进 link_entity_to_episode，不再一律落默认 "Person"。
"""
from __future__ import annotations

from core.dream_pipeline import DreamPipeline, _classify_entity_type
from core.entity_discovery import EntityDiscoveryEngine


class TestClassifyEntityType:
    """_classify_entity_type 纯函数：具象类型透传、不确定/异常落 Unknown。"""

    def test_person_name(self):
        assert _classify_entity_type("Elon Musk") == "Person"

    def test_organization(self):
        assert _classify_entity_type("OpenAI Inc") == "Organization"

    def test_location(self):
        assert _classify_entity_type("海淀区") == "Location"

    def test_technology(self):
        assert _classify_entity_type("GPT-4") == "Technology"

    def test_unmatched_returns_unknown(self):
        assert _classify_entity_type("xyzzy") == "Unknown"

    def test_acronym_returns_unknown(self):
        # COMMON_ACRONYMS / 全大写缩写 → "Concept" → "Unknown"
        assert _classify_entity_type("NLP") == "Unknown"

    def test_exception_returns_unknown(self, monkeypatch):
        def boom(name, aliases, contexts=None):
            raise RuntimeError("boom")

        monkeypatch.setattr(EntityDiscoveryEngine, "_infer_type", boom)
        assert _classify_entity_type("Anything") == "Unknown"


class TestWritePathEntityType:
    """dream 写实体链路把真实 entity_type 传进 link_entity_to_episode。"""

    def test_organization_written_not_person(self, overgraph_store):
        pipe = DreamPipeline()
        community = {"id": "c1", "entity_links": [
            {"entity": "OpenAI Inc", "occurrences": ["ep1"]},
        ]}
        pipe._persist_entities(overgraph_store, [community])
        got = overgraph_store.get_entity("OpenAI Inc")
        assert got is not None, "entity should be persisted"
        assert got["entity_type"] == "Organization"

    def test_unknown_entity_written_as_unknown(self, overgraph_store):
        pipe = DreamPipeline()
        community = {"id": "c2", "entity_links": [
            {"entity": "xyzzy", "occurrences": ["ep2"]},
        ]}
        pipe._persist_entities(overgraph_store, [community])
        got = overgraph_store.get_entity("xyzzy")
        assert got is not None, "entity should be persisted"
        assert got["entity_type"] == "Unknown"
