# SHM Rust 迁移工作区

Python 版（v6.28.2，基线 tag `migration-base-v6.28.2`）保持不变，作为迁移期的 oracle；
Rust 实现在本目录按 crate 逐步落地，当前只有 `crates/shm-core`（P0 冒烟）。

## 环境（pdd-kit 固定版本，别用系统 rustup 的版本跑验证）

| 工具 | 版本 | 位置 |
|---|---|---|
| pdd-kit | 0.0.15 | `~/.local/bin/pdd-kit` |
| Verus | 0.2026.11.29.f823b28 | `~/.pdd-kit/tools/verus/.../verus-x86-linux` |
| Rust（Verus 用） | 1.100.0 | `~/.pdd-kit/tools/rust/1.100.0` |
| TLA+（P2 状态机用） | tla2tools 1.7.4 + Temurin JRE 21 | `~/.pdd-kit/tools/tla2tools`, `~/.pdd-kit/tools/temurin-jre` |
| Node（trust-gate） | v24 | nvm |

缺失时：`pdd-kit tool verus install`、`pdd-kit tool tla install`。

## 日常命令

```bash
./rust/verify.sh            # fmt + clippy -D warnings + test + Verus ready/report/trust + trust-gate
./rust/verify.sh verify     # 只跑 Verus 与 trust gate
./rust/verify.sh test       # cargo test（普通 Rust 测试/SPOT）
./rust/verify.sh clippy     # clippy -D warnings
./rust/verify.sh fmt        # rustfmt --check
```

`verify.sh` 自己导出 `RUSTUP_HOME` / `RUSTUP_TOOLCHAIN` / `PATH` / `VERUS_Z3_PATH`，并清掉
`LD_LIBRARY_PATH`。两个都会踩的坑：
- **系统 rustup 会盖住固定工具链**：普通 shell 里直接 `node .github/pdd-kit/trust-gate.mjs ...`
  会报 `verus --version printed no version` —— 走 `verify.sh` 或显式导出上面的变量。
- **`LD_LIBRARY_PATH` 会让 trust gate 整单拒绝**：本机 Orca/agent 环境常带
  `LD_LIBRARY_PATH=/home/user/.local/lib`，`pdd-kit tool verus trust` 会报
  `BUILD ENV LD_LIBRARY_PATH=...` → `trust account: 1 problem(s)`；验证前 `unset LD_LIBRARY_PATH`
  （`verify.sh` 已做）。
- TLA+（P2 状态机）已装：`pdd-kit tool tla ready` 应 exit 0；`pdd-kit tool tla install` 可重装。

## 新增 crate

```bash
mkdir -p rust/crates/<name> && cargo new --lib rust/crates/<name>
pdd-kit tool verus scaffold --crate rust/crates/<name>
# 把新 crate 加进 rust/Cargo.toml 的 members
```

注意：
- `cargo new` 会生成嵌套 `.git`（坏 pdd-kit 的仓库根识别）——删掉 `rust/crates/<name>/.git`。
- `--crate` 传 crate 目录，不要传 workspace 的 `rust/Cargo.toml`。
- 所有 Verus 单元：规格写在 `verus!{}` 的 `requires`/`ensures` 或 `src/verus_specs.rs`；
  `// TRUSTED: <原因>` 直接写在每个外部假设上方；SPOT 用 `/// pdd_spot:` 标注。

## 格式与 lint

- 固定工具链（1.100.0）带 rustfmt + clippy；系统 stable 也装了 rustfmt/clippy/rust-analyzer。
- `rustfmt` 不认可 `verus!` 语义，可能把空的 `verus! {}` 折叠或重排里面的代码；大的
  `verus!` 块建议用 `verusfmt` 或在块上加 `#[rustfmt::skip]`，再跑 `cargo fmt --check` 确认。
- `clippy -- -D warnings` 是硬门；`verus!` 内只在验证期用到的 import 加 `#[allow(unused_imports)]`。

## CI

`.github/workflows/ci.yml` 的 `rust-verify` job：装 pdd-kit 0.0.15 → 装固定 Verus/Rust →
`pdd-kit tool verus ready` + `node .github/pdd-kit/trust-gate.mjs verus --crate rust/crates/shm-core`。
pdd-kit/Verus 版本变了，要同时重跑 `pdd-kit tool verus trust-gate` 重新生成并提交
`.github/pdd-kit/trust-gate.mjs`。

## pdd-kit 技能与语料

- pdd 的 `pdd-plan` / `pdd-prove` / `pdd-ship` 技能只装到了 codex
  （`~/.pdd-kit/setup.json` → `agents: ["codex"]`）；omp 等其它 agent 只能直接调用
  `pdd-kit tool ...` CLI。
- `rust/corpus/golden.jsonl`：P0 录的 150 条 Python oracle（GQL 转义、τ-decay、SSM/MLP gate、
  confidence calibrator、Hebbian、hybrid_score、OverGraph 写→查/向量检索），重跑：
  `.venv/bin/python rust/p0/capture_golden.py`（在 P0 worktree 有 venv；合并后按需重建）。
- 详细记录见 `rust/P0_REPORT.md`。
