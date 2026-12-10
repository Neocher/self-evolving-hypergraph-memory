"""梦境调度器状态恢复（v6.28.1）。

回归：OverGraph 把 `RETURN s.payload` 投影为键 "s.payload"，历史代码只读
"payload" → 永远取到 "" → 每次重启 run_count/last_dream_time 静默归零。
"""

import json

from api.app import _extract_system_payload


class TestExtractSystemPayload:
    def test_overgraph_projection_key(self):
        """真实 OverGraph 投影形态：键是 "s.payload"。"""
        payload = json.dumps({"dream_run_count": 45, "last_run_time": 1796893779.7})
        rows = [{"s.payload": payload}]
        assert _extract_system_payload(rows) == payload

    def test_alias_key_payload(self):
        rows = [{"payload": '{"dream_run_count": 1}'}]
        assert _extract_system_payload(rows) == '{"dream_run_count": 1}'

    def test_single_key_fallback(self):
        rows = [{"s.payload_x": "abc"}]
        assert _extract_system_payload(rows) == "abc"

    def test_list_and_tuple_rows(self):
        assert _extract_system_payload([["abc"]]) == "abc"
        assert _extract_system_payload([("abc",)]) == "abc"

    def test_empty_and_null(self):
        assert _extract_system_payload([]) == ""
        assert _extract_system_payload(None) == ""
        assert _extract_system_payload([{"s.payload": None}]) == ""
        assert _extract_system_payload([{"payload": None}]) == ""

    def test_multi_key_dict_without_known_key(self):
        """多键且无 payload 键 → 不猜，返回空（避免取错列）。"""
        assert _extract_system_payload([{"a": 1, "b": 2}]) == ""

    def test_roundtrip_state(self):
        """payload 字符串应能 json.loads 回调度器状态。"""
        state = {"dream_run_count": 45, "is_running": False, "current_dream_id": None}
        rows = [{"s.payload": json.dumps(state)}]
        assert json.loads(_extract_system_payload(rows)) == state
