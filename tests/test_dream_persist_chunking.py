"""
梦境实体落库切块：写队列不再被单体长任务占死（2026-11-30）

【机制】priority 只能在**入队时**重排 pending 顺序，无法抢占**已经在执行**的
in-flight 任务。dream 的实体落库原本是**单个** _persist_async 任务，一旦进入
写线程就独占到底（实测 392 实体占 61 秒），此时再多的 priority="high" 外部写
也只能排在队尾等它跑完 → 等满 wait_timeout=30s → 503。
因此修复必须是「把长任务切成多个短任务」（切块），让写线程在每个块之间有机会
排空 high 优先级队列。**只给长任务加 priority 是无效的**，别照这个方向"优化"。

本文两个用例是一组 A/B：
  · 正向：走 _persist_entities_chunked（切块）→ 外部写等待 ≤ 1 个块时长
  · 反向：走单个任务（旧行为）→ 外部写等待 ≈ 全部落库总时长
反向用例是这套测试的价值所在：它证明测试**真的能抓到"退回不切块"的回归**，
而不是只证明"改完是绿的"。
"""

import asyncio
import time

import pytest

from core.dream_pipeline import DreamPipeline
from core.write_queue import WriteQueue

# 规模按比例缩小：生产是 392 实体/61s。这里 60 社区 × 7 实体 = 420 条实体链接，
# 每条 0.005s → 总时长 ~2.1s；按实体数 30/块 → 14 块，单块 ~0.15s。
# 【2026-11-30 门1】切块单位已从「社区数」改成「实体链接数」，故本 A/B 必须
# 用实体规模（每社区 7 条）才能触发切块 —— 旧版 60 社区 × 1 实体 = 60 实体，
# 块长按实体常量算都到不了 2 块，正向断言会失效。
_ENTITY_SLEEP = 0.005
_ENTITIES_PER_COMMUNITY = 7
_N_COMMUNITIES = 60
_CHUNK_EXPECT = 20          # 与 core.dream_pipeline._PERSIST_CHUNK_COMMUNITIES 保持一致
_POSITIVE_MAX_WAIT = 1.2    # ≈ 单块 0.75s + 调度余量
_NEGATIVE_MIN_WAIT = 1.5    # 远大于单块，证明被整段 2.1s 占满


class _FakeStore:
    """最慢的那个调用：link_entity_to_episode。"""

    def link_entity_to_episode(self, ent, occ, entity_type=None):
        time.sleep(_ENTITY_SLEEP)
        return True


def _make_communities(n=_N_COMMUNITIES, per_comm=_ENTITIES_PER_COMMUNITY):
    return [
        {
            "id": f"c{i}",
            "entity_links": [
                {"entity": f"E{i}_{j}", "occurrences": [f"o{i}_{j}"]}
                for j in range(per_comm)
            ],
        }
        for i in range(n)
    ]


def _make_pipeline(queue):
    """不走 __init__（依赖过多），只装写队列。"""
    dp = DreamPipeline.__new__(DreamPipeline)
    dp._write_queue = queue
    return dp


async def _run(chunked: bool):
    q = WriteQueue(max_pending=100, wait_timeout=30.0)
    dp = _make_pipeline(q)
    store = _FakeStore()
    comms = _make_communities()

    async def dream():
        if chunked:
            return await dp._persist_entities_chunked(store, comms)
        # 旧行为：一切塞进单个 low 任务
        return await dp._persist_async(
            dp._persist_entities_chunk, store, comms, set(), priority="low")

    task = asyncio.create_task(dream())
    await asyncio.sleep(0.15)          # 让 dream 先进入写线程
    t0 = time.monotonic()
    await q.submit(lambda: "external-ok", priority="high")
    waited = time.monotonic() - t0
    created = await task
    q.shutdown()
    return waited, created


def test_chunked_persist_does_not_block_external_write():
    """正向：切块后外部写最多等一个块，不被整段落库饿死。"""
    waited, created = asyncio.run(_run(chunked=True))
    total = _N_COMMUNITIES * _ENTITIES_PER_COMMUNITY
    assert created == total, f"落库实体数应为 {total}，实际 {created}"
    assert waited <= _POSITIVE_MAX_WAIT, (
        f"切块后外部写等待应 ≤ {_POSITIVE_MAX_WAIT}s（一个块），实际 {waited:.2f}s"
    )


def test_single_task_persist_blocks_external_write():
    """反向对照组：不切块时外部写必须等满整段落库。

    这个用例故意断言"坏行为会发生"。若哪天有人把切块去掉又让本用例变绿，
    说明测试本身失效了 —— 那比回归更危险。
    """
    waited, created = asyncio.run(_run(chunked=False))
    assert created == _N_COMMUNITIES * _ENTITIES_PER_COMMUNITY
    assert waited >= _NEGATIVE_MIN_WAIT, (
        f"不切块时外部写应被饿 {_NEGATIVE_MIN_WAIT}s 以上，实际 {waited:.2f}s"
        "（若变小，说明单任务路径也变短了，本对照组失效，请重设阈值）"
    )


class TestChunkDedup:
    """切块不得破坏幂等：同一实体出现在多个社区时只落库一次。"""

    def test_same_entity_in_two_communities_counted_once(self):
        comms = [
            {"id": "c1", "entity_links": [{"entity": "Alice", "occurrences": ["o1"]}]},
            {"id": "c2", "entity_links": [{"entity": "Alice", "occurrences": ["o2"]}]},
        ]
        calls = []

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                calls.append((ent, occ))
                return True

        dp = DreamPipeline.__new__(DreamPipeline)
        created = dp._persist_entities(Store(), comms)
        assert created == 1, f"Alice 只应计一次，实际 {created}"
        assert calls == [("Alice", "o1")], f"只应链接第一个 occurrence，实际 {calls}"


class TestChunkSizeBound:
    """块大小上界：切块的意义是「短」，块太大等于没切。"""

    def test_chunk_constant_is_small_enough(self):
        """10 个社区一块 ≈ 生产实测的 1.5s 量级；再大就逼近 wait_timeout 了。

        反面：若有人把它调到 200，单块会跑 30s+，外部写又回到等满 wait_timeout
        变 503 的老路，而所有测试仍然全绿。这条断言就是为了挡住那种"优化"。
        """
        from core.dream_pipeline import _PERSIST_CHUNK_COMMUNITIES

        assert _PERSIST_CHUNK_COMMUNITIES <= 50, (
            f"_PERSIST_CHUNK_COMMUNITIES={_PERSIST_CHUNK_COMMUNITIES} 太大，"
            "切块会失去意义（单块逼近 wait_timeout）"
        )

    def test_entity_chunk_constant_is_small_enough(self):
        """实体数常量必须留在「外部写等待 < 5s」区间内（护栏，防将来调大）。

        块长 = 外部 high 写的最坏等待（块间才让路）。生产实测 ≈0.156s/实体：
        30 × 0.156 ≈ 4.7s（满足 <5s）；50 × 0.156 ≈ 7.8s（上限）；再大就重新
        逼近 30s wait_timeout 死区，等于把 61s 的故障概率降低而非修好。
        要调大，先改这条断言并在 PR 里说明理由。
        """
        from core.dream_pipeline import _PERSIST_CHUNK_ENTITIES

        # 0.156s/实体 × 50 ≈ 8s，再大就重新接近 30s 死区；要调大先改这条断言并说明理由
        assert _PERSIST_CHUNK_ENTITIES <= 50, (
            f"_PERSIST_CHUNK_ENTITIES={_PERSIST_CHUNK_ENTITIES} 太大："
            f"{_PERSIST_CHUNK_ENTITIES} × 0.156s/实体 ≈ "
            f"{_PERSIST_CHUNK_ENTITIES * 0.156:.1f}s/块，外部 high 写要等满这么久"
        )

    def test_each_chunk_respects_constant(self):
        """实际每块提交的社区数必须 ≤ 常量（防止 helper 里写错切片边界）。"""
        from core.dream_pipeline import _PERSIST_CHUNK_COMMUNITIES

        n = _PERSIST_CHUNK_COMMUNITIES * 2 + 7     # 覆盖「有余数」的最后一小块
        comms = [
            {"id": f"c{i}", "entity_links": [{"entity": f"E{i}", "occurrences": [f"o{i}"]}]}
            for i in range(n)
        ]

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                return True

        dp = _make_pipeline(queue=None)
        orig = dp._persist_entities_chunk
        sizes_holder = []

        def spy(graphlite_store, chunk, seen):
            sizes_holder.append(len(chunk))
            return orig(graphlite_store, chunk, seen)

        dp._persist_entities_chunk = spy
        asyncio.run(dp._persist_entities_chunked(Store(), comms))

        assert sizes_holder, "应至少提交一块"
        assert max(sizes_holder) <= _PERSIST_CHUNK_COMMUNITIES, (
            f"某块 {max(sizes_holder)} 个社区，超过常量 {_PERSIST_CHUNK_COMMUNITIES}"
        )
        assert sum(sizes_holder) == n, f"块数和应为 {n}，实际 {sum(sizes_holder)}"
        assert sizes_holder[-1] == (n % _PERSIST_CHUNK_COMMUNITIES or _PERSIST_CHUNK_COMMUNITIES), (
            f"最后一块应为余数块，实际 {sizes_holder[-1]}"
        )


class TestEntityBasedChunking:
    """【门1】切块单位是实体链接数：单社区偏斜也必须被切开（2026-11-30）。

    背景：耗时全在 `for link in entity_links` 的逐条落库。只按社区数切块时，
    一个带 300 实体的社区会作为一整块提交（≈47s @ 0.156s/实体），单写线程照样
    被占死 → 外部写 503。故本组用例直接盯「块内实体数」而不是「块内社区数」。
    """

    def test_single_community_300_entities_is_split(self):
        """单社区 300 实体 → 必须切成多块，且每块 entities ≤ 常量。"""
        from core.dream_pipeline import (
            _PERSIST_CHUNK_ENTITIES,
            _count_entity_links,
        )

        n_entities = 300
        comm = {
            "id": "skewed-community",
            "entity_links": [
                {"entity": f"E{i}", "occurrences": [f"o{i}"]}
                for i in range(n_entities)
            ],
        }

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                return True

        dp = _make_pipeline(queue=None)
        orig = dp._persist_entities_chunk
        chunk_entities = []
        chunk_ids = []

        def spy(graphlite_store, chunk, seen):
            chunk_entities.append(_count_entity_links(chunk))
            chunk_ids.append([c.get("id") for c in chunk])
            return orig(graphlite_store, chunk, seen)

        dp._persist_entities_chunk = spy
        created = asyncio.run(dp._persist_entities_chunked(Store(), [comm]))

        assert created == n_entities, f"300 实体应全部落库，实际 {created}"
        expected_chunks = -(-n_entities // _PERSIST_CHUNK_ENTITIES)   # ceil(300 / 常量)
        assert len(chunk_entities) == expected_chunks, (
            f"单社区 {n_entities} 实体应切成 {expected_chunks} 块"
            f"（300 / {_PERSIST_CHUNK_ENTITIES}），实际 {len(chunk_entities)} 块"
            f"（块内实体数 {chunk_entities}）—— 说明偏斜社区没被切片"
        )
        assert max(chunk_entities) <= _PERSIST_CHUNK_ENTITIES, (
            f"某块 {max(chunk_entities)} 个实体，超过常量 {_PERSIST_CHUNK_ENTITIES}"
        )
        assert chunk_entities[-1] == (
            n_entities % _PERSIST_CHUNK_ENTITIES or _PERSIST_CHUNK_ENTITIES), (
            f"最后一块应为余数块，实际 {chunk_entities[-1]}（各块 {chunk_entities}）"
        )
        assert sum(chunk_entities) == n_entities, (
            f"各块实体数之和应为 {n_entities}，实际 {sum(chunk_entities)}"
        )
        # 伪社区沿用原 id（只切 entity_links），便于日志/追溯归位到同一社区
        assert all(ids == ["skewed-community"] for ids in chunk_ids), (
            f"伪社区应保持同一 id，实际 {chunk_ids}"
        )

    def test_oversized_community_is_flushed_before_pseudo_chunks(self):
        """偏斜社区前后的普通社区不得与伪社区混块（否则单块实体数越界）。"""
        from core.dream_pipeline import _PERSIST_CHUNK_ENTITIES, _count_entity_links

        small = [
            {"id": f"s{i}", "entity_links": [{"entity": f"S{i}", "occurrences": [f"os{i}"]}]}
            for i in range(20)
        ]
        skewed = {
            "id": "big",
            "entity_links": [
                {"entity": f"B{i}", "occurrences": [f"ob{i}"]}
                for i in range(_PERSIST_CHUNK_ENTITIES * 2)
            ],
        }
        tail = [
            {"id": f"t{i}", "entity_links": [{"entity": f"T{i}", "occurrences": [f"ot{i}"]}]}
            for i in range(5)
        ]

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                return True

        dp = _make_pipeline(queue=None)
        orig = dp._persist_entities_chunk
        sizes = []
        ids = []

        def spy(graphlite_store, chunk, seen):
            sizes.append(_count_entity_links(chunk))
            ids.append([c.get("id") for c in chunk])
            return orig(graphlite_store, chunk, seen)

        dp._persist_entities_chunk = spy
        asyncio.run(dp._persist_entities_chunked(Store(), small + [skewed] + tail))

        assert max(sizes) <= _PERSIST_CHUNK_ENTITIES, f"块内实体数越界：{sizes}"
        assert any("big" in cids for cids in ids), "偏斜社区应出现"
        # 伪社区块内只含 big，不与前后社区混块
        for cids, size in zip(ids, sizes):
            if "big" in cids and size == _PERSIST_CHUNK_ENTITIES:
                assert cids == ["big"], f"伪社区块混入了其它社区：{cids}"


class TestCrossChunkDedup:
    """跨块去重：同一实体出现在两块，仍只写一次（seen 跨块共享）。"""

    def test_same_entity_across_two_chunks_written_once(self):
        from core.dream_pipeline import _PERSIST_CHUNK_ENTITIES

        # 两个社区各 = 常量个实体（不触发偏斜分支），合起来超上限 → 必然落在两块，
        # Shared 横跨两块
        per_comm = _PERSIST_CHUNK_ENTITIES
        comm_a = {
            "id": "cA",
            "entity_links": [{"entity": "Shared", "occurrences": ["occA"]}]
            + [{"entity": f"A{i}", "occurrences": [f"oa{i}"]} for i in range(per_comm - 1)],
        }
        comm_b = {
            "id": "cB",
            "entity_links": [{"entity": "Shared", "occurrences": ["occB"]}]
            + [{"entity": f"B{i}", "occurrences": [f"ob{i}"]} for i in range(per_comm - 1)],
        }
        assert per_comm <= _PERSIST_CHUNK_ENTITIES, "单社区须不超限（否则走偏斜分支）"

        calls = []

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                calls.append((ent, occ))
                return True

        dp = _make_pipeline(queue=None)
        created = asyncio.run(dp._persist_entities_chunked(Store(), [comm_a, comm_b]))

        assert created == 2 * per_comm - 1, (
            f"同一实体只应计一次，应为 {2 * per_comm - 1}，实际 {created}"
        )
        shared_calls = [c for c in calls if c[0] == "Shared"]
        assert shared_calls == [("Shared", "occA")], (
            f"Shared 只应链接第一块的 occurrence，实际 {shared_calls}"
        )


class TestChunkLog:
    """每块一行日志：`chunk i/n: communities=a entities=b duration=%.2fs`。"""

    def test_每块打一行带实测时长的日志(self, caplog):
        import logging
        import re

        from core.dream_pipeline import _PERSIST_CHUNK_ENTITIES

        comm = {
            "id": "log-comm",
            "entity_links": [
                {"entity": f"L{i}", "occurrences": [f"ol{i}"]}
                for i in range(_PERSIST_CHUNK_ENTITIES * 10)
            ],
        }

        class Store:
            def link_entity_to_episode(self, ent, occ, entity_type=None):
                return True

        dp = _make_pipeline(queue=None)
        with caplog.at_level(logging.INFO, logger="core.dream_pipeline"):
            asyncio.run(dp._persist_entities_chunked(Store(), [comm]))

        pat = re.compile(
            r"chunk (\d+)/(\d+): communities=(\d+) entities=(\d+) duration=(\d+\.\d{2})s"
        )
        hits = [pat.search(rec.getMessage()) for rec in caplog.records]
        hits = [m for m in hits if m]
        assert hits, "应至少输出一行 chunk 日志，实际日志：" + str(
            [r.getMessage() for r in caplog.records]
        )
        first = hits[0]
        assert first.group(3) == "1", f"首块社区数应为 1，实际 {first.group(3)}"
        assert len(hits) == 10, f"{_PERSIST_CHUNK_ENTITIES * 10} 实体应切成 10 块，实际 {len(hits)}"
        assert int(first.group(2)) == 10, f"日志 n 应为 10，实际 {first.group(2)}"
        assert int(first.group(4)) == _PERSIST_CHUNK_ENTITIES, (
            f"满块 entities 应等于常量 {_PERSIST_CHUNK_ENTITIES}，实际 {first.group(4)}"
        )
        assert all(int(m.group(4)) <= _PERSIST_CHUNK_ENTITIES for m in hits), (
            f"日志里存在超过常量 {_PERSIST_CHUNK_ENTITIES} 的块：{hits}"
        )
        assert float(first.group(5)) >= 0.0
