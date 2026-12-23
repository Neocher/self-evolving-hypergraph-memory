#!/usr/bin/env bash
# 统一入口：用 pdd-kit 固定的 Verus + Rust 工具链跑 Rust 侧的全部检查。
# 用法: ./rust/verify.sh [all|fmt|clippy|test|verify]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TOOLS="${PDD_KIT_TOOLS_HOME:-$HOME/.pdd-kit/tools}"
VERUS_VERSION="0.2026.11.29.f823b28"
VERUS_DIR="$TOOLS/verus/$VERUS_VERSION/.verus/verus-x86-linux"
RUST_VERSION="1.100.0"
RUST_DIR="$TOOLS/rust/$RUST_VERSION"

if [ ! -x "$VERUS_DIR/verus" ] || [ ! -x "$RUST_DIR/bin/cargo" ]; then
  echo "pdd-kit 固定工具链不在 $TOOLS（需要 Verus $VERUS_VERSION + Rust $RUST_VERSION）：先跑 pdd-kit tool verus install" >&2
  exit 1
fi

# pdd-kit 只在 PATH 上没有别的 cargo/rustup 时才自动注入固定工具链；
# 本机系统装了 rustup，所以这里显式指定（CI 的 rust-verify job 同理）。
export RUSTUP_HOME="$RUST_DIR/rustup"
export RUSTUP_TOOLCHAIN="${RUST_VERSION}-x86_64-unknown-linux-gnu"
export RUSTUP_AUTO_INSTALL=0
export PATH="$VERUS_DIR:$RUST_DIR/bin:$PATH"
export VERUS_Z3_PATH="$VERUS_DIR/z3"
# 本机 shell（Orca/agent 环境）常带 LD_LIBRARY_PATH，Verus trust gate 会把它判成
# "BUILD ENV ... loader 可能加载别的代码" 而拒绝整套证明；验证时清掉。
unset LD_LIBRARY_PATH

CRATE="rust/crates/shm-core"
MANIFEST="rust/Cargo.toml"

cmd="${1:-all}"
case "$cmd" in
  fmt)
    cargo fmt --manifest-path "$MANIFEST" --check
    ;;
  clippy)
    cargo clippy --manifest-path "$MANIFEST" --all-targets -- -D warnings
    ;;
  test)
    cargo test --manifest-path "$MANIFEST"
    ;;
  verify)
    echo "== pdd-kit tool verus ready"
    pdd-kit tool verus ready
    echo "== pdd-kit tool verus report ($CRATE)"
    pdd-kit tool verus report --crate "$CRATE"
    echo "== pdd-kit tool verus trust ($CRATE)"
    pdd-kit tool verus trust --crate "$CRATE"
    echo "== node .github/pdd-kit/trust-gate.mjs verus ($CRATE)"
    node .github/pdd-kit/trust-gate.mjs verus --crate "$CRATE"
    ;;
  all)
    "$0" fmt
    "$0" clippy
    "$0" test
    "$0" verify
    ;;
  *)
    echo "usage: $0 [all|fmt|clippy|test|verify]" >&2
    exit 2
    ;;
esac
