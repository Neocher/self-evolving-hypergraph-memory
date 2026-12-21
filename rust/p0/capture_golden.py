#!/usr/bin/env python3
"""P0 golden-corpus capture for the SHM Rust migration.

Records deterministic input/output pairs from real, pure SHM functions plus a
minimal OverGraph write -> query round trip, so the later Rust port can be
diffed against Python byte-for-byte.

Design rules (all determinism):
  * No `time.time()` / wall clock: every temporal call gets an explicit
    `force_now` / `created_at`; the confidence calibrator is driven with inputs
    that never trip the flag/cooldown path (which reads the wall clock).
  * No Python `hash()` (PYTHONHASHSEED-randomized): the mock encoder seeds a
    `numpy.random.RandomState` from `blake2s(text)` instead.
  * Fixed `SEED`; every `RandomState` is constructed from it explicitly.
  * OverGraph store runs in a fresh temp dir; supersession disabled via
    SHM_FACT_SUPERSEDE=0 so fact writes stay sha1-idempotent.

Run:  .venv/bin/python rust/p0/capture_golden.py
Output: rust/corpus/golden.jsonl + rust/corpus/metadata.json
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# --- repo root -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SHM_FACT_SUPERSEDE", "0")

SEED = 42
EPOCH = 1_700_000_000.0  # fixed "now" baseline, seconds


def _git_commit() -> str:
    """The Python commit this corpus was captured from (the frozen baseline).

    Prefers the `migration-base-v6.28.2` tag so a rerun after later Rust-only
    commits still records the identical commit, keeping metadata.json stable.
    """
    for ref in ("migration-base-v6.28.2^{}", "HEAD"):
        try:
            return subprocess.check_output(
                ["git", "rev-parse", ref], cwd=ROOT, text=True
            ).strip()
        except Exception as exc:  # noqa: BLE001
            last = f"unavailable: {exc}"
    return last


def _norm(v):
    """Normalize a value for byte-stable JSON output."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, np.integer):
        v = int(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, float):
        return round(v, 6)
    return v


def _emit(records: list[dict], case: str, fn: str, input_: object, output: object) -> None:
    records.append({
        "case": case,
        "function": fn,
        "input": _norm(input_),
        "output": _norm(output),
    })


# --- 1. GQL literal escaping (pure, deterministic) -----------------------------
def capture_gql(records: list[dict]) -> None:
    from graph.common import _gql_value
    from graph.overgraph_store import _esc_literal

    cases = [
        "plain ascii",
        "with 'single' quotes",
        "with \\ backslash",
        "with\nnewline\rreturn",
        "中文内容——UTF-8",
        "mixed: 'a', \\b, 中文",
        True,
        False,
        42,
        -3.75,
        0,
        ["a", "b", "c"],
        ["含中文", "with 'quote'", "with \\slash"],
        {"k": "v"},          # dict -> unsupported -> None (recorded as-is)
        None,
    ]
    for i, c in enumerate(cases):
        _emit(records, "gql", "_gql_value", {"value": c}, _gql_value(c))
        # _esc_literal takes strings only; skip non-str gracefully
        if isinstance(c, str):
            _emit(records, "gql", "_esc_literal", {"value": c}, _esc_literal(c))


# --- 2. tau decay (pure with explicit time) ------------------------------------
def capture_tau(records: list[dict]) -> None:
    from core.tau_decay import TauDecayConfig, TauDecayEngine

    for form in ("exp", "pow", "frac"):
        cfg = TauDecayConfig(tau_form=form)
        engine = TauDecayEngine(config=cfg)
        engine.register_node("n0", created_at=EPOCH, importance=0.5)
        engine.register_node("n_high", created_at=EPOCH, importance=1.0)
        engine.register_node("n_low", created_at=EPOCH, importance=0.0)
        for node in ("n0", "n_high", "n_low"):
            for dt in (0.0, 60.0, 1800.0, 3600.0, 7200.0):
                for track in ("active", "core"):
                    out = engine.compute_tau(
                        node, created_at=EPOCH, force_now=EPOCH + dt, fact_track=track
                    )
                    _emit(records, "tau", "compute_tau", {
                        "tau_form": form, "node_id": node, "dt": dt,
                        "fact_track": track,
                    }, out)


# --- 3. SSM / MLP gate (deterministic via seeded RandomState) ------------------
def capture_gate(records: list[dict]) -> None:
    from core.dual_gate import DualGateConfig, SSMEngine, MLPGate

    rng = np.random.RandomState(SEED)
    cfg = DualGateConfig(hidden_dim=8, input_dim=4, ssm_hippo_order=4)
    ssm = SSMEngine(cfg, rng)
    mlp = MLPGate(cfg, rng)

    h = np.zeros(cfg.hidden_dim)
    x = np.array([1.0, 0.5, -0.25, 0.75], dtype=np.float64)
    for t in range(5):
        h, g = ssm.step(h, x)
        _emit(records, "gate", "SSMEngine.step", {"t": t}, {
            "hidden_state": h, "gate": g,
        })
        _emit(records, "gate", "MLPGate.forward", {"t": t}, mlp.forward(h))


# --- 4. confidence calibrator (pure for non-flagging inputs) -------------------
def capture_calibrator(records: list[dict]) -> None:
    from core.confidence_calibrator import ConfidenceCalibrator

    cal = ConfidenceCalibrator()
    for source in ("direct", "inferred", "hearsay"):
        for conf in (1.0, 0.9, 0.5, 0.2):
            content = f"fact from {source} @ {conf}"
            calibrated, flagged = cal.calibrate(content, conf, source_type=source)
            _emit(records, "calibrator", "calibrate", {
                "content": content, "confidence": conf, "source_type": source,
            }, {"calibrated": calibrated, "flagged": flagged})


# --- 5. Hebbian (pure) ----------------------------------------------------------
def capture_hebbian(records: list[dict]) -> None:
    from core.hebbian import SparseHebbianUpdater

    h = SparseHebbianUpdater()
    for ai, aj, w in [(1.0, 1.0, 0.0), (0.5, 0.8, 0.3), (0.9, 0.9, 0.9)]:
        _emit(records, "hebbian", "compute_connection_strength",
              {"ai": ai, "aj": aj, "w": w},
              h.compute_connection_strength(ai, aj, w))

    conns = {"a": 0.5, "b": 0.9, "c": 0.1, "d": 0.7, "e": 0.3}
    _emit(records, "hebbian", "prune_connections", {"connections": conns},
          h.prune_connections(dict(conns)))

    matrix = {
        "low": {"x": 1.0, "y": 0.5},
        "ok": {"x": 0.8, "y": 0.6},
    }
    tau_map = {"low": 0.05, "ok": 0.5}
    _emit(records, "hebbian", "tau_decay_connections",
          {"connections": matrix, "tau_map": tau_map, "decay_threshold": 0.1},
          h.tau_decay_connections(
              {k: dict(v) for k, v in matrix.items()}, dict(tau_map), 0.1
          ))


# --- 6. score fusion (pure weighted sum) ---------------------------------------
def capture_fusion(records: list[dict]) -> None:
    from retrieval.query_router import QueryRouter, QueryRouterConfig

    router = QueryRouter.__new__(QueryRouter)
    router.config = QueryRouterConfig(tau_weight=0.4, vector_weight=0.6)
    for ts, vs in [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0), (0.8, 0.9)]:
        _emit(records, "fusion", "hybrid_score",
              {"tau_score": ts, "vector_score": vs},
              router.hybrid_score(ts, vs))


# --- 7. OverGraph write -> query round trip ------------------------------------
class _DeterministicEncoder:
    """Fixed-dim mock encoder, deterministic across processes (no hash())."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.blake2s(text.encode("utf-8"), digest_size=8).digest(), "big")
        rng = np.random.RandomState(seed % (2**32))
        v = rng.randn(self.dim).astype(np.float64)
        v /= np.linalg.norm(v)
        return v


def capture_overgraph(records: list[dict]) -> None:
    from graph.overgraph_store import OverGraphStore

    enc = _DeterministicEncoder(dim=64)
    with tempfile.TemporaryDirectory(prefix="shm_golden_") as tmp:
        cfg = type("cfg", (), {
            "database_path": os.path.join(tmp, "db"),
            "dense_vector_dimension": 64,
            "dense_vector_metric": "cosine",
        })()
        store = OverGraphStore(config=cfg)
        store.connect()
        try:
            episodes = [
                ("ep1", "上海今天的天气怎么样", EPOCH + 0.0),
                ("ep2", "机器学习是人工智能的一个分支", EPOCH + 60.0),
                ("ep3", "中国的首都是北京", EPOCH + 120.0),
                ("ep4", "我需要记住这条重要的记忆", EPOCH + 180.0),
            ]
            for eid, content, ts in episodes:
                store.create_episode({
                    "id": eid, "content": content, "created_at": ts,
                    "tau": 1.0, "importance": 0.5, "fact_track": "active",
                })

            store.create_entity("北京", entity_type="City",
                                props={"created_at": EPOCH})
            store.create_entity("Machine Learning", entity_type="Concept",
                                props={"created_at": EPOCH + 10.0})

            store.create_atomic_fact(
                "北京", "是", "中国的首都", valid_time="2026",
                source_episode="ep3", confidence=0.95,
                props={"created_at": EPOCH + 30.0},
            )

            # write -> query normalization
            for eid, _content, _ts in episodes:
                got = store.get_episode(eid)
                _emit(records, "overgraph", "get_episode", {"id": eid}, got)

            _emit(records, "overgraph", "get_entity", {"name": "北京"},
                  store.get_entity("北京"))
            _emit(records, "overgraph", "get_entity_by_id", {"id": "ent_"},
                  store.get_entities(limit=10))

            facts = store.get_atomic_facts_by_episode("ep3", limit=10)
            _emit(records, "overgraph", "get_atomic_facts_by_episode",
                  {"episode_id": "ep3"}, facts)

            # deterministic top-k vector retrieval over episode contents
            query = "北京是哪个国家的首都"
            q = enc.embed(query)
            scored = []
            for eid, content, _ts in episodes:
                v = enc.embed(content)
                sim = float(np.dot(q, v))
                scored.append((eid, content, sim))
            scored.sort(key=lambda x: x[2], reverse=True)
            topk = [{"node_id": e, "content": c, "score": s}
                    for e, c, s in scored[:3]]
            _emit(records, "retrieval", "topk_vector",
                  {"query": query, "k": 3}, topk)
        finally:
            store.close()


def main() -> None:
    records: list[dict] = []
    capture_gql(records)
    capture_tau(records)
    capture_gate(records)
    capture_calibrator(records)
    capture_hebbian(records)
    capture_fusion(records)
    capture_overgraph(records)

    out_dir = ROOT / "rust" / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "golden.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
    )
    meta = {
        "generator": "rust/p0/capture_golden.py",
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "seed": SEED,
        "epoch_now": EPOCH,
        "command": ".venv/bin/python rust/p0/capture_golden.py",
        "record_count": len(records),
        "note": "deterministic; wall clock is never read (force_now/created_at fixed, calibrator driven with non-flagging inputs)",
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(records)} records to {out_dir}/golden.jsonl")


if __name__ == "__main__":
    main()
