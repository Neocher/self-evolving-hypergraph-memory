# SHM Rust Migration — P0 Report

Date: 2026-12-21

## 1. Baseline (frozen)

- **Baseline commit (origin/main)**: `d6509aba4c8ae9525ef0f9aa470d5b8531739992`
  (`TASK-20261211-07: 实体写入链路接入分类器（_classify_entity_type 接线） (#9)`)
- **VERSION / `shm/_version.py`**: `6.28.2` (StateRestore, 2026-12-10)
- **Annotated tag**: `migration-base-v6.28.2` → `d6509aba` (pushed to `origin` only
  as the tag; no branch push to `main`).

## 2. Baseline Python tests

Command: `.venv/bin/python -m pytest tests/ -q --tb=short`
(addopts `-m 'not graphlite'`; venv Python 3.11.15)

```
1836 passed, 3 skipped, 5 deselected, 4 warnings in 126.07s (0:02:06)
exit 0
```

- The 5 deselected are `graphlite`-marked legacy tests (excluded by `addopts`).
- The 3 skipped are encoder/embedding tests gated on a cached bge-m3 model
  (`_bge_m3_available()` → False offline).
- To run green, the venv needed `numpy scikit-learn fastapi pydantic httpx structlog
  prometheus-client mcp uvicorn cdlib leidenalg blake3 pyyaml overgraph rdflib
  pytest pytest-asyncio pytest-cov` **plus** `torch` (CPU) **plus**
  `sentence-transformers` **plus** `onnxruntime` (the mock-based encoder tests patch
  `torch`/`sentence_transformers`/`onnxruntime` module paths, so the packages must be
  importable even though no model weights are downloaded). No bge-m3 weights were
  fetched. Full summary: `rust/p0/baseline-test.txt`.

## 3. Environment versions

| Tool | Version |
|---|---|
| pdd-kit | 0.0.15 |
| Verus | 0.2026.11.29.f823b28 (vstd f823b28a) |
| Rust (Verus toolchain) | 1.100.0-x86_64-unknown-linux-gnu |
| Rust (system) | 1.94.1 |
| Node.js | v24.18.1 |
| Python (venv) | 3.11.15 (system 3.14.4) |
| glibc | 2.43 |
| TLA+ | tla2tools 1.7.4 + Temurin JRE 21.0.13.1+2（已装，P2 状态机用；`pdd-kit tool tla ready` exit 0） |
| Rust 开发组件 | 系统 stable 1.94.1 补装 `rustfmt`/`clippy`/`rust-analyzer`；固定 1.100.0 自带 rustfmt+clippy |

## 4. Verus verification results

`pdd-kit tool verus report --crate rust/crates/shm-core`

```
result 1: success=true verified=1 errors=0 whole-crate=true vir-error=false
  verified shm_core::add_one
```

`pdd-kit tool verus trust --crate rust/crates/shm-core` (with the pinned-tool env)

```
--- 2 function(s) Verus checked or trusts in shm_core
crates/shm-core/src/lib.rs:41 Exec shm_core::spots::spot_add_one_41
crates/shm-core/src/lib.rs:9 Exec shm_core::add_one
trust account: justified
exit 0
```

`node .github/pdd-kit/trust-gate.mjs verus --crate rust/crates/shm-core`

```
trust account: justified
exit 0
```

`pdd-kit tool verus ready` → exit 0 (requires the crate to be committed so the ready
check's `git ls-files` sees `[package.metadata.verus]`; before commit it prints
"no crate sets [package.metadata.verus] yet" but still exits 0).

### Smoke function

`rust/crates/shm-core/src/lib.rs` holds a verified smoke function plus a SPOT:

```rust
verus! {
/// Verified smoke: increment a `u64`, guarded against overflow.
pub fn add_one(x: u64) -> (r: u64)
    requires x < u64::MAX,
    ensures r == x + 1,
{
    x + 1
}
}
```

and a `#[cfg(test)] mod spots` with `/// pdd_spot: 41 goes to 42.` calling
`add_one(41)` and asserting `runtime_assert(r == 42)`. The SPOT verifies under
`--profile test` and runs under plain `cargo test`.

## 5. Trust gate + CI

- `.github/pdd-kit/trust-gate.mjs` written by `pdd-kit tool verus trust-gate`
  (committed; serves the `verus` backend).
- 本地统一入口 `./rust/verify.sh [all|fmt|clippy|test|verify]`（说明见 `rust/README.md`）：
  自己导出固定 `RUSTUP_HOME`/`RUSTUP_TOOLCHAIN`/`PATH`/`VERUS_Z3_PATH`，并 `unset LD_LIBRARY_PATH`
  （本机 shell 的 `LD_LIBRARY_PATH=/home/user/.local/lib` 会让 `verus trust` 报
  `BUILD ENV LD_LIBRARY_PATH=...` 整单拒绝）。实测 `./rust/verify.sh all` exit 0。
- New `rust-verify` job added to `.github/workflows/ci.yml` (existing `test` job
  untouched): installs pdd-kit 0.0.15, `pdd-kit tool verus install`, then runs
  `pdd-kit tool verus ready` + `node .github/pdd-kit/trust-gate.mjs verus --crate
  rust/crates/shm-core`.
- CI run (PR #11): https://github.com/Neocher/self-evolving-hypergraph-memory/actions/runs/50941916513
  — `test (3.11)` ✓ (4m50s) and `rust-verify` ✓ (1m34s) both passed; `docker`
  skipped (needs `main` push). One non-blocking warning annotation (Node.js 20
  deprecation forcing actions/checkout@v4 and actions/setup-node@v4 onto the
  Node.js 24 runner); no failure.

## 6. Golden corpus

- Generator: `rust/p0/capture_golden.py` (deterministic; no wall clock, no
  `hash()`, fixed seed `42`, fixed `force_now`/`created_at`).
- Output: `rust/corpus/golden.jsonl` (150 records, 24 KB) +
  `rust/corpus/metadata.json` (4 KB). Total 32 KB ≪ 5 MB.
- Captured categories (real functions):
  - GQL escaping: `graph.common._gql_value`, `graph.overgraph_store._esc_literal`
  - τ-decay: `core.tau_decay.TauDecayEngine.compute_tau` (exp/pow/frac × dt ×
    fact_track)
  - SSM/MLP gate: `core.dual_gate.SSMEngine.step`, `MLPGate.forward`
  - confidence calibrator: `core.confidence_calibrator.ConfidenceCalibrator.calibrate`
  - Hebbian: `SparseHebbianUpdater.compute_connection_strength`,
    `prune_connections`, `tau_decay_connections`
  - score fusion: `retrieval.query_router.QueryRouter.hybrid_score`
  - OverGraph write→query round trip (temp store, `SHM_FACT_SUPERSEDE=0`):
    `create_episode`/`create_entity`/`create_atomic_fact` →
    `get_episode`/`get_entity`/`get_entities`/`get_atomic_facts_by_episode`,
    plus deterministic top-k vector retrieval (fixed-seed blake2s encoder).
- Reproduce: `.venv/bin/python rust/p0/capture_golden.py` — `golden.jsonl` and
  `metadata.json` are byte-identical across reruns (verified by `diff`).

## 7. Disk budget (before → after)

| Point | `/home/user` avail |
|---|---|
| Start | 9.3G (96% used) |
| After Python deps + torch/onnxruntime | 9.0G |
| After Verus + Rust 1.100.0 install | 8.1G |
| End (incl. cargo/verus target dirs) | 7.2G (97% used) |

No space blocker; no `sudo`, no `rm -rf` (one stray `rust/crates/shm-core/.git`
created by `cargo new` was removed — it was a nested repo that broke pdd-kit's
project-root detection).

## 8. Risks / notes

- **CI toolchain env**: pdd-kit's account only auto-injects its pinned RUSTUP_HOME
  when the runner has no other `cargo`/`rustc`/`rustup` on PATH. GitHub
  `ubuntu-latest` ships a rustup, so the job sets `RUSTUP_HOME`/`RUSTUP_TOOLCHAIN`
  (and PATH/`VERUS_Z3_PATH`) explicitly to `~/.pdd-kit/tools/rust/1.100.0`. If the
  pinned pdd-kit/Verus versions change, the job and the committed `trust-gate.mjs`
  must be regenerated together.
- **bge-m3 weights not downloaded**: the 3 skipped tests need the model cached; the
  corpus and proofs don't depend on them.
- **CI billing/permission**: if the `rust-verify` run cannot start, the run
  annotation is recorded verbatim rather than pushing retries.

## 9. Next steps (P1 suggestion)

1. Port the corpus's pure functions (τ-decay, SSM/MLP gate, confidence calibrator,
   Hebbian, score fusion, GQL escaping) into `shm-core` inside `verus!{}` with
   `requires`/`ensures`, each with a `pdd_spot`; diff against
   `rust/corpus/golden.jsonl`.
2. Port the OverGraph write→query round trip behind an in-crate trait/interface and
   add `external_fn_specification` contracts for the store boundary.
3. Expand SPOTs into `pdd_refute` twins and run `pdd-kit tool verus mutate`/
   `spec-quality`.
