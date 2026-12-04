"""POST /query 只读白名单回归测试（G5 安全面）。

验证 /query 只读代理的写防护从「正则黑名单」升级为「入口白名单 + 写关键字拒绝」后：
- 只读 MATCH / OPTIONAL MATCH 查询放行；
- 写关键字（DELETE/SET/CREATE/MERGE/LOAD CSV…）→ 400；
- 非 MATCH 入口（如裸 RETURN）→ 400；
- 注释拆分写关键字（DEL/**/ETE）→ 剥离注释后仍 400；
- 字符串字面量 / 注释内的写关键字不误伤（只读查询放行）。

全部直调公共入口 handler（cypher_query），不 mock 被测的校验逻辑。
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from api.routes._deps import CypherQueryRequest, Services
from api.routes.system import cypher_query


def _svc() -> Services:
    svc = Services()
    svc.graph_store = MagicMock()
    svc.graph_store.query_cypher = MagicMock(return_value=[])
    return svc


def _run(query: str) -> dict:
    return asyncio.run(cypher_query(CypherQueryRequest(query=query), _svc()))


def test_readonly_match_allowed():
    r = _run("MATCH (e:EpisodeNode) RETURN e LIMIT 5")
    assert r["count"] == 0


def test_optional_match_allowed():
    r = _run("OPTIONAL MATCH (e:EpisodeNode) RETURN e")
    assert r["count"] == 0


def test_write_keyword_blocked():
    queries = [
        "MATCH (e:EpisodeNode) DELETE e",
        "MATCH (e) SET e.x = 1 RETURN e",
        "CREATE (e:EpisodeNode {id: 'x'})",
        "MATCH (e) MERGE (e)-[:R]->(x)",
        "LOAD CSV FROM 'f.csv' AS row",
    ]
    for q in queries:
        with pytest.raises(HTTPException) as ei:
            _run(q)
        assert ei.value.status_code == 400, q


def test_non_match_entry_blocked():
    # 不以 MATCH / OPTIONAL MATCH 开头的查询一律 400（即使不含写关键字）
    with pytest.raises(HTTPException) as ei:
        _run("RETURN 1 AS x")
    assert ei.value.status_code == 400


def test_comment_split_write_keyword_blocked():
    # 注释拆分写关键字（DEL/**/ETE）→ 剥离注释后仍被拒绝
    with pytest.raises(HTTPException) as ei:
        _run("MATCH (e) DEL/**/ETE e")
    assert ei.value.status_code == 400


def test_write_keyword_inside_string_or_comment_ignored():
    # 字符串字面量 / 行注释内的写关键字不参与判定 → 只读查询放行
    r = _run("MATCH (e:EpisodeNode) WHERE e.content = 'DELETE this' RETURN e // CREATE x")
    assert r["count"] == 0
