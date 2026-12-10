"""
FastAPI 应用工厂
================
- 生命周期管理（startup/shutdown）
- 中间件链（trace_id, CORS, 性能监控）
- 所有服务初始化 + 依赖注入
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from config.settings import load_settings, get_settings
from api.routes import router, init_services, Services
from api.routes._deps import qsubmit
import api.routes._deps as _deps
from observability.health import HealthChecker
from observability.metrics import record_request
from shm._version import __version__, __version_name__
from observability.logger import get_logger, configure_logging
from api.dashboard import dashboard_router
from graph.common import CircuitBreakerOpen, EpisodeCache

logger = get_logger(__name__)


def _install_signal_handler(loop, sig: int) -> None:
    """注册单个信号处理器：转发前驱 handler（uvicorn 的 handle_exit）→ 优雅 shutdown。

    uvicorn 在 lifespan startup 前已安装 signal.signal(sig, handle_exit)，
    故此处 signal.signal 返回的前驱即 handle_exit；信号到达时由 handle_exit 置
    should_exit=True → main_loop 退出 → Server.shutdown() → 本 lifespan yield
    后的 shutdown 段执行（drain 写队列 → close → Sled 落盘释放锁），而非进程
    被默认终止。非 uvicorn 环境（前驱非 callable，如 SIG_DFL/SIG_IGN）降级为
    loop.stop() 兜底。
    """
    previous = None
    _sig_received = False

    def _handle(signum, frame) -> None:
        # ⚠️ 信号处理器运行在主线程任意字节码间隙：此处不能 logger.info
        # （若恰在主线程持有 logging 内部锁时到达 → 处理器等锁 → 优雅退出死锁）。
        # 只置标志位（异步信号安全），shutdown 段补记日志。
        _sig_received = True
        if callable(previous):
            previous(signum, frame)  # uvicorn handle_exit → should_exit=True → 优雅 shutdown
        else:
            loop.call_soon_threadsafe(loop.stop)  # 非 uvicorn 兜底

    try:
        previous = signal.signal(sig, _handle)
    except (ValueError, OSError):
        # 非主线程无法 signal.signal（如 gunicorn worker）；uvicorn 主线程正常注册
        logger.warning("Unable to register signal handler for %s (non-main thread?)", sig)


def _register_signal_handlers(loop) -> None:
    """注册 SIGTERM/SIGINT 处理器，让外部 kill 触发既有优雅 shutdown 路径。"""
    for sig in (signal.SIGTERM, signal.SIGINT):
        _install_signal_handler(loop, sig)


def _upsert_system_node(store, node_id: str, payload: str) -> None:
    """SystemNode 幂等 upsert：MATCH 存在性检查 + SET/INSERT（写线程内原子）。

    GraphLite 不支持 MERGE；与原 _persist_dream_state 的
    "MATCH 存在性检查 + INSERT/SET" 语义完全一致。
    """
    if store.execute_cypher(
        "MATCH (s:SystemNode {id: $id}) RETURN s",
        {"id": node_id},
    ):
        store.execute_cypher(
            "MATCH (s:SystemNode {id: $id}) SET s.payload = $payload",
            {"id": node_id, "payload": payload},
        )
    else:
        store.execute_cypher(
            "INSERT (s:SystemNode {id: $id, payload: $payload})",
            {"id": node_id, "payload": payload},
        )


def _extract_system_payload(rows) -> str:
    """从 query_cypher 结果行中取 SystemNode 的 payload 字符串。

    【v6.28.1】OverGraph 把 `RETURN s.payload` 投影为键 **"s.payload"** 而不是
    "payload"；历史代码只读 "payload" → 永远取到 "" → 梦境调度器状态每次重启
    都静默不恢复（run_count 归零、last_dream_time 丢失），且异常只记 debug。
    此处同时容忍别名键 / 原键 / 单值行三种投影形态，取不到返回 ""。
    """
    if not rows:
        return ""
    row = rows[0]
    if isinstance(row, dict):
        for key in ("payload", "s.payload"):
            if key in row and row[key] is not None:
                return str(row[key])
        if len(row) == 1:  # 投影键随查询别名漂移时的兜底
            value = next(iter(row.values()))
            return "" if value is None else str(value)
        return ""
    if isinstance(row, (list, tuple)):
        return "" if not row or row[0] is None else str(row[0])
    return "" if row is None else str(row)


def _persist_dream_state(svc: Services, state: dict) -> None:
    """【H4】将调度器状态写入 GraphLite SystemNode（由调度器在触发/完成时回调）。

    【v5.24】调度器回调在 loop 线程同步执行：有写队列时包 async 闭包 +
    create_task 提交（写线程执行 MATCH+SET/INSERT，事件循环不被阻塞）；
    队列不存在/无 running loop 时降级同步直调（与原实现一致）。
    """
    if svc.graph_store is None:
        return
    try:
        import json as _json
        state_json = _json.dumps(state)
        if svc.write_queue is not None:
            async def _submit() -> None:
                try:
                    await qsubmit(svc, _upsert_system_node, svc.graph_store,
                                  "dream_scheduler_state", state_json, priority="normal")
                except HTTPException:
                    # 队列满/关闭（如 shutdown 竞态）→ 降级记 WARNING，不落 ERROR
                    logger.warning("Dream scheduler state persist deferred (write queue busy)")
                except Exception:
                    # 【v5.25】SDK 异常兜底（execute_cypher 抛 ConnectionError/QueryError
                    # 等）：fire-and-forget task 内不重抛 → 消除 "Task exception was
                    # never retrieved" 噪音；非致命，只记日志
                    logger.exception("Dream scheduler state persist failed (non-fatal)")
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                asyncio.create_task(_submit())
            else:
                asyncio.run(_submit())
        else:
            # 降级：同步直调（与原实现一致）
            _upsert_system_node(svc.graph_store, "dream_scheduler_state", state_json)
    except Exception:
        logger.warning("Dream scheduler state persist failed (non-fatal)")


# 【v6.32 启动预热】固定短查询：前缀保证不可能与真实用户查询碰撞（避免预热
# 结果被真实查询经结果缓存命中 → 语义污染）。FUSION 全链路一次性覆盖 reranker
# 模型 / BM25 索引 / 社区成员 sidecar / 向量编码器 四类冷启动加载。
_WARMUP_QUERY_PREFIX = "__shm_startup_warmup__"
_WARMUP_QUERY = (
    f"{_WARMUP_QUERY_PREFIX} 服务启动预热检索，用于预加载重排模型、"
    "BM25 索引、社区成员 sidecar 与向量编码器。"
)

# 【v6.33 预热阻塞就绪】预热在 lifespan yield 前 await（不再由 _startup_rebuild
# 的 create_task 承载）；此标志在预热步骤结束（成功/失败/被配置关闭）后置位，
# 供 tests/test_warmup_blocking.py 断言「服务就绪时预热已执行，不存在后台预热任务」。
_retrieval_warmup_done: bool = False


def _run_retrieval_warmup(svc: Services) -> None:
    """【v6.32 启动预热】用固定短查询跑一次完整 FUSION 检索。

    把冷启动一次性加载（bge-reranker 模型 / BM25 索引 / 社区成员 sidecar /
    向量编码器）从「首条用户查询」挪到「服务启动」，使首条真实查询落在稳态量级。
    fail-soft：内部任何异常只记 WARNING，不阻断服务启动（预热是优化，非启动前置）。

    finally 恒清空结果缓存：预热查询结果不得留给真实查询（即使预热失败也执行）。
    """
    from retrieval.query_router import RetrievalLevel
    from api.routes._deps import clear_result_cache

    global _retrieval_warmup_done

    try:
        cfg = get_settings()
        if not getattr(cfg.retrieval, "warmup_retrieval_enabled", True):
            logger.info("Retrieval warmup disabled (warmup_retrieval_enabled=False)")
            return
        qr = svc.query_router
        if qr is None:
            logger.warning("Retrieval warmup skipped: query_router unavailable")
            return
        # sidecar 先显式预加载（0.38s 读盘）：避免把它算进社区扩展的单次批量预算，
        # 触发结构性熔断误判（预热本就把这一次性加载挪到启动，不该因此熔断社区扩展）。
        # 之后跑完整 FUSION 检索时社区扩展走「已加载」路径，与真实用户查询同态。
        store = getattr(svc, "graph_store", None)
        if store is not None and hasattr(store, "_load_community_members_index"):
            try:
                store._load_community_members_index()
            except Exception:
                logger.warning("Retrieval warmup: sidecar preload failed (non-fatal)",
                               exc_info=True)
        start = time.monotonic()
        qr.retrieve(_WARMUP_QUERY, level=RetrievalLevel.FUSION)
        logger.info("Retrieval warmup done in %.2fs", time.monotonic() - start,
                    query_prefix=_WARMUP_QUERY_PREFIX)
    except Exception:
        logger.warning("Retrieval warmup failed (non-fatal), first query pays cold-start",
                       exc_info=True)
    finally:
        try:
            clear_result_cache()
        except Exception:
            logger.warning("Result cache clear after warmup failed (non-fatal)", exc_info=True)
        # 预热步骤结束（成功/失败/被配置关闭）即视为「就绪侧不阻塞」；标志置位
        # 供 tests/test_warmup_blocking.py 断言服务就绪时预热已执行。
        _retrieval_warmup_done = True


def make_store(cfg):
    """图存储后端构造（v6.0.0: OverGraph 唯一后端，GraphLite 已移除）。

    svc.graph_store 属性名保留，duck-typing 上层零改动。
    """
    from graph.overgraph_store import OverGraphStore
    store_cfg = type("cfg", (), {
        "database_path": str(cfg.overgraph.database_path),
        "dense_vector_dimension": int(cfg.overgraph.dense_vector_dimension),
        "dense_vector_metric": str(cfg.overgraph.dense_vector_metric),
        # graph.hnsw.ef_search → vector_search(ef_search=) 透传（P2#10）
        "ef_search": int(getattr(cfg.graph.hnsw, "ef_search", 64)),
    })()
    return OverGraphStore(config=store_cfg, cb_config=cfg.circuit_breaker)


def _build_router_config(rcfg):
    """从 RetrievalConfig 构建 QueryRouterConfig。

    【P1-2】MESA 字段用 getattr 显式缺省（非 `and/or`）——`or` 会把合法零值
    （boost=0.0 / threshold=0.0 / max_nodes=0）误替换为缺省值，静默覆盖操作者配置。
    """
    from retrieval.query_router import QueryRouterConfig as QRCfg
    mesa = getattr(rcfg, "mesa", None)
    entity_expansion = getattr(rcfg, "entity_expansion", None)
    scope_recall = getattr(rcfg, "scope_recall", None)
    kwargs = dict(
        tau_weight=rcfg.tau_weight,
        vector_weight=rcfg.vector_weight,
        top_k_l1=rcfg.top_k_l1,
        top_k_vector=rcfg.top_k_vector,
        top_k_keyword=rcfg.top_k_keyword,
        agentic_enabled=getattr(rcfg, "agentic_enabled", False),
        mesa_enabled=getattr(mesa, "enabled", False),
        mesa_boost=getattr(mesa, "boost", 0.4),
        mesa_threshold=getattr(mesa, "threshold", 0.5),
        mesa_max_nodes=getattr(mesa, "max_nodes", 5),
        rerank_enabled=getattr(rcfg, "rerank_enabled", True),
        rerank_input_k=getattr(rcfg, "rerank_input_k", 15),
        # 【长度分桶】getattr 缺省（旧配置对象零回归）
        rerank_length_bucketing=getattr(rcfg, "rerank_length_bucketing", True),
        rerank_buckets=getattr(rcfg, "rerank_buckets", 3),
        rerank_max_length=getattr(rcfg, "rerank_max_length", 512),
        # 【并发闸门】getattr 缺省（旧配置对象零回归）
        rerank_max_concurrency=getattr(rcfg, "rerank_max_concurrency", 1),
        rerank_gate_wait_ms=getattr(rcfg, "rerank_gate_wait_ms", 300),
        hyde_enabled=getattr(rcfg, "hyde_enabled", False),
        hyde_mode=getattr(rcfg, "hyde_mode", "dual"),
        hyde_timeout=getattr(rcfg, "hyde_timeout", 1.5),
        # 【P0 达摩院收敛】FUSION 通道深度/去重透传（getattr 缺省，旧配置对象零回归）
        fusion_vector_topk=getattr(rcfg, "fusion_vector_topk", 100),
        fusion_bm25_topk=getattr(rcfg, "fusion_bm25_topk", 100),
        fusion_entity_topk=getattr(rcfg, "fusion_entity_topk", 100),
        fusion_dedup_enabled=getattr(rcfg, "fusion_dedup_enabled", True),
        fusion_dedup_threshold=getattr(rcfg, "fusion_dedup_threshold", 0.9),
        fusion_dedup_min_len=getattr(rcfg, "fusion_dedup_min_len", 40),
        # 【v6.29 检索超时修复 Part 2】扩展步骤预算熔断透传（getattr 缺省，旧配置零回归）
        step_budget_s=getattr(rcfg, "step_budget_s", 1.0),
        step_breaker_s=getattr(rcfg, "step_breaker_s", 30.0),
        step_budget=getattr(rcfg, "step_budget", None) or {},
        # 【v6.30 检索超时修复 Part 3】扩展步骤总预算守卫透传（getattr 缺省，旧配置零回归）
        total_step_budget_s=getattr(rcfg, "total_step_budget_s", 3.0),
        # 【社区相关性全局词表快路径】getattr 缺省（旧配置对象零回归）
        community_relevance_global_vocab=getattr(rcfg, "community_relevance_global_vocab", False),
        community_relevance_global_vocab_max_docs=getattr(rcfg, "community_relevance_global_vocab_max_docs", 5000),
        community_relevance_global_vocab_refresh_s=getattr(rcfg, "community_relevance_global_vocab_refresh_s", 3600.0),
        # 【高并发显式卸载】getattr 缺省（旧配置对象零回归）
        retrieval_load_shedding_enabled=getattr(rcfg, "retrieval_load_shedding_enabled", True),
        retrieval_load_shedding_threshold=getattr(rcfg, "retrieval_load_shedding_threshold", 4),
    )
    # 【P3c】entity_expansion 嵌套配置透传：getattr 缺省（旧配置对象）→ 不传，
    # 让 QueryRouterConfig 默认 factory 生效（显式传 None 会把字段置 None 破坏读取）
    if entity_expansion is not None:
        kwargs["entity_expansion"] = entity_expansion
    # 【阶段3】scope_recall 嵌套配置透传（同上：缺省不传，默认 factory 生效）
    if scope_recall is not None:
        kwargs["scope_recall"] = scope_recall
    return QRCfg(**kwargs)


def _init_services() -> Services:
    """初始化所有服务组件，单个组件失败不影响整体启动。"""
    import os
    cfg = get_settings()
    svc = Services()
    errors = []

    # 1. 图数据库（v6.0.0: OverGraph 唯一后端）
    try:
        svc.graph_store = make_store(cfg)
        svc.graph_store.connect()
        logger.info("GraphStore initialized",
                    backend="overgraph",
                    path=getattr(svc.graph_store, "_db_path", ""))
    except Exception as e:
        import traceback
        errors.append(f"GraphStore: {e}")
        logger.warning("GraphStore init failed", error=str(e), traceback=traceback.format_exc())

    # 1b. 【v5.23】写串行化队列（所有图写调用收敛到专用写线程串行执行，
    # 事件循环不再被同步写阻塞；队列不可用时写路径回退同步直调）
    # v6.0.0: OverGraph 后端不注入 ping 探针（独立连接共享 WAL 风险，写队列超时兜底）
    try:
        from core.write_queue import WriteQueue
        svc.write_queue = WriteQueue(max_pending=100, wait_timeout=30.0, ping_fn=None)
        logger.info("WriteQueue initialized", max_pending=100, wait_timeout=30.0,
                    ping_probe=False)
        # 【v6.26 锁公平】把写线程 ident 绑给 graph_store 的写线程优先锁——
        # 写线程执行 _locked_upsert_node 时优先于检索读者，杜绝检索洪峰饿死写者。
        _bind_writer = getattr(svc.graph_store, "bind_writer_thread", None)
        if _bind_writer is not None:
            _bind_writer(svc.write_queue.worker_ident)
    except Exception as e:
        errors.append(f"WriteQueue: {e}")
        logger.warning("WriteQueue init failed (fallback: sync direct writes)", error=str(e))

    # 2. FAISS 向量索引
    if svc.graph_store is not None:
        try:
            # ── 编码器初始化（三层降级架构） ──
            # Tier 1: Cloud API / Tier 2: Local sentence-transformers / Tier 3: TF-IDF
            import os
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"

            from embedding.encoder import create_encoder, TfidfEncoder

            try:
                logger.info("Attempting Tier 2 encoder: create_encoder()")
                svc.encoder = create_encoder(
                    model_name=cfg.embedding.model_name,
                    device=cfg.embedding.device,
                    prefer_cloud=False,  # ONNX优先，跳过云端API阻塞
                )
                svc.encoder.load()
                logger.info("TextEncoder (Tier 2) initialized", model=cfg.embedding.model_name)
            except Exception:
                logger.warning("Tier 2 encoder failed, falling back to Tier 3 (TF-IDF)", exc_info=True)
                svc.encoder = TfidfEncoder()
                svc.encoder.load()
                logger.info("TfidfEncoder (Tier 3) initialized as fallback")

        except Exception as e:
            errors.append(f"TextEncoder: {e}")
            svc.encoder = None
            logger.warning("TextEncoder init failed (fallback: embedding disabled)", error=str(e))

        try:
            # v6.0.0: backend 分支 —— overgraph 主通道 = VectorIndexAdapter
            # （OverGraph HNSW，D1）；graphlite 保持 FAISS。视觉 _visual_index
            # 独立 FAISS 空间两后端都保留（D10，只换主通道）。
            backend = str(getattr(getattr(cfg, "graph", None), "backend", "overgraph"))
            dim = getattr(svc.encoder, "dimension", None)
            if not isinstance(dim, int) or dim <= 0:
                dim = cfg.faiss.dimension
            if backend == "overgraph":
                from retrieval.vector_index import VectorIndexAdapter
                svc.faiss_id_map = {}
                adapter = VectorIndexAdapter(
                    store=svc.graph_store, dimension=dim,
                    faiss_id_map=svc.faiss_id_map,
                )
                svc.vector_store = adapter
                svc.faiss_index = adapter      # 保持向后兼容（faiss.Index 鸭子类型）
                svc.faiss_dim = dim
                svc.faiss_index_type = "HNSW"
                svc.faiss_nlist = 0
                logger.info("VectorStore initialized", engine="overgraph-hnsw", dim=dim)
            else:
                from retrieval.vector_store import VisualVectorStore
                store = VisualVectorStore(
                    dimension=dim,
                    index_type=cfg.faiss.index_type,
                    nlist=cfg.faiss.nlist,
                )
                svc.vector_store = store
                svc.faiss_index = store.index      # 保持向后兼容
                svc.faiss_dim = dim
                svc.faiss_index_type = store.index_type
                svc.faiss_nlist = store.nlist
                svc.faiss_id_map = store.id_map
                logger.info("VectorStore initialized", engine="faiss", dim=dim)
        except Exception as e:
            errors.append(f"FAISS: {e}")
            logger.warning("FAISS init failed (fallback: vector search disabled)", error=str(e))

    # 3. HyperedgeManager
    if svc.graph_store is not None:
        try:
            from graph.hyperedge import HyperedgeManager
            svc.hyperedge_manager = HyperedgeManager(graphlite_store=svc.graph_store)
            logger.info("HyperedgeManager initialized")
        except Exception as e:
            errors.append(f"HyperedgeManager: {e}")
            logger.warning("HyperedgeManager init failed", error=str(e))

    # 4. Tau 衰减引擎
    try:
        from core.tau_decay import TauDecayEngine, TauDecayConfig
        tcfg = cfg.tau
        tau_cfg = TauDecayConfig(
            tau_initial=tcfg.tau_initial,
            tau_decay_seconds=tcfg.tau_decay_seconds,
            decay_threshold=tcfg.decay_threshold,
            refresh_on_access=tcfg.refresh_on_access,
            tau_form=tcfg.tau_form,
            alpha=tcfg.alpha,
            frac_K=tcfg.frac_K,
            frac_scale_factor=tcfg.frac_scale_factor,
        )
        svc.tau_engine = TauDecayEngine(config=tau_cfg)
        logger.info("TauEngine initialized", decay_seconds=cfg.tau.tau_decay_seconds)
    except Exception as e:
        errors.append(f"TauEngine: {e}")
        logger.warning("TauEngine init failed", error=str(e))

    # 5. Hebbian 更新器
    try:
        from core.hebbian import SparseHebbianUpdater
        # 【H1】注入 graphlite_store：_persist_batch 由"永不执行"变为真正落库
        # （原实现未注入 store → 重启丢权重；注入后 config.persist_to_graph 生效）
        svc.hebbian_updater = SparseHebbianUpdater(config=cfg.hebbian,
                                                   graphlite_store=svc.graph_store)
        logger.info("HebbianUpdater initialized", k_sparsity=cfg.hebbian.k_sparsity)
    except Exception as e:
        errors.append(f"HebbianUpdater: {e}")
        logger.warning("HebbianUpdater init failed", error=str(e))

    # 6. SSM 门控
    try:
        from core.dual_gate import DualAdaptiveGate, DualGateConfig
        # 从 cfg.ssm 映射公共字段到 DualGateConfig
        dg = DualGateConfig(
            hidden_dim=cfg.ssm.hidden_dim,
            input_dim=cfg.ssm.input_dim,
            gate_threshold=cfg.ssm.gate_threshold,
            ssm_state_decay=cfg.ssm.state_decay,
            feat_mean_activation=cfg.ssm.feat_mean_activation,
            feat_age_hours=cfg.ssm.feat_age_hours,
            feat_access_freq=cfg.ssm.feat_access_freq,
            feat_member_count=cfg.ssm.feat_member_count,
            feat_community_density=cfg.ssm.feat_community_density,
            feat_tau_mean=getattr(cfg.ssm, 'feat_tau_mean', 5),
            feat_tau_variance=getattr(cfg.ssm, 'feat_tau_variance', 6),
            feat_connection_entropy=getattr(cfg.ssm, 'feat_connection_entropy', 7),
            seed=getattr(cfg.ssm, 'seed', 42),
        )
        svc.ssm_gate = DualAdaptiveGate(config=dg)
        logger.info("AdaptiveGate initialized")
    except Exception as e:
        errors.append(f"AdaptiveGate: {e}")
        logger.warning("AdaptiveGate init failed", error=str(e))

    # 7b. 本体验证器（[Ontology] 写时+读时验证层）
    # 7b-0. Schema 自演化 extended 类型：启动加载供 validator 合并（缺失/损坏 → 空 dict 降级）
    ontology_extended_types = {}
    ontology_extended_path = "./data/ontology_extended.json"
    try:
        from core.ontology_evolution import load_extended
        ontology_extended_types = load_extended(ontology_extended_path)
        logger.info("Ontology extended types loaded: %d", len(ontology_extended_types))
    except Exception as e:
        logger.warning("Ontology extended load failed (fallback: native only): %s", e)

    if svc.graph_store is not None:
        try:
            from core.ontology_validator import OntologyValidator
            svc.ontology_validator = OntologyValidator(
                graphlite_store=svc.graph_store,
                encoder=svc.encoder,
                config=cfg.ontology,
                extended_types=ontology_extended_types,
            )
            logger.info("OntologyValidator initialized", enabled=cfg.ontology.enabled)
        except Exception as e:
            errors.append(f"OntologyValidator: {e}")
            logger.warning("OntologyValidator init failed (fallback: no ontology validation)", error=str(e))

    # 7c. 本体 v2（动态类型系统）
    try:
        from core.ontology_v2 import OntologyService
        svc.ontology_v2 = OntologyService()
        logger.info("Ontology v2 initialized", entity_types=len(svc.ontology_v2.entity_types),
                    edge_types=len(svc.ontology_v2.edge_types))
    except Exception as e:
        errors.append(f"OntologyV2: {e}")
        logger.warning("Ontology v2 init failed", error=str(e))

    # 7d. 置信度追踪器 (Step 2)
    try:
        from core.evidence_tracker import EvidenceTracker
        svc.evidence_tracker = EvidenceTracker()
        logger.info("Evidence tracker initialized")
    except Exception as e:
        errors.append(f"EvidenceTracker: {e}")
        logger.warning("Evidence tracker init failed", error=str(e))

    # 8. 溯源链（【FIX】移到了前面，确保dream_pipeline能接收audit_chain）
    try:
        from core.audit_chain import AuditChain
        svc.audit_chain = AuditChain()
        logger.info("AuditChain initialized")
    except Exception as e:
        errors.append(f"AuditChain: {e}")
        logger.warning("AuditChain init failed", error=str(e))

    # 7. 梦境管道 & 调度器（【FIX】移到audit_chain之后）
    try:
        from core.dream_pipeline import DreamPipeline
        from core.confidence_calibrator import ConfidenceCalibrator
        # 【P0-1】LLM 客户端注入
        llm_client = None
        try:
            from core.llm_client import LLMClient
            llm_client = LLMClient()  # 自动从 config/settings.py 读取 llm 段
            logger.info("LLMClient initialized for dream synthesis (endpoint=%s, model=%s)",
                       llm_client.base_url, llm_client.model)
        except Exception as e:
            logger.warning("LLMClient init skipped (dreams will use TF-IDF fallback): %s", e)

        # 【P1b】LLMClient 注入 Services（写路径事实抽取复用；None 也赋值保持语义）
        svc.llm_client = llm_client

        # 7b-1. Schema 自演化（v5.38.0 Ontology-Evolution）— 构造演化器 + 注入 DreamPipeline
        ontology_evolution = None
        try:
            from core.ontology_evolution import OntologyEvolution
            ontology_evolution = OntologyEvolution(
                extended_path=ontology_extended_path,
                llm_client=llm_client,
                graphlite_store=svc.graph_store,
            )
            svc.ontology_evolution = ontology_evolution
            logger.info("OntologyEvolution initialized")
        except Exception as e:
            logger.warning("OntologyEvolution init failed (fallback: no schema evolution): %s", e)

        svc.dream_pipeline = DreamPipeline(
            tau_engine=svc.tau_engine,
            hebbian_updater=svc.hebbian_updater,
            audit_chain=svc.audit_chain,  # ← 现在有值了
            llm_client=llm_client,
            ontology_validator=svc.ontology_validator if hasattr(svc, 'ontology_validator') else None,
            confidence_calibrator=ConfidenceCalibrator(),
            write_queue=svc.write_queue,
            ontology_evolution=ontology_evolution,
        )
        # 【P0-2】梦境候选存储（非破坏性模式）
        try:
            from core.dream_candidate_store import DreamCandidateStore
            svc.dream_candidate_store = DreamCandidateStore()
            logger.info("DreamCandidateStore initialized")
        except Exception as e:
            # 【H2】init 失败从 warning 升为 error：保留回落直接模式，但必须可观测
            logger.error("DreamCandidateStore init skipped: %s", e)
        from core.dream_scheduler import DreamScheduler, DreamSchedulerConfig
        dcfg = cfg.dream
        dream_cfg = DreamSchedulerConfig(
            idle_timeout_seconds=dcfg.idle_timeout_seconds,
            accum_threshold=dcfg.accum_threshold,
            min_interval_seconds=dcfg.min_interval_seconds,
            max_dream_duration_seconds=dcfg.max_dream_duration_seconds,
        )
        pipeline_fn = None
        if svc.dream_pipeline is not None and hasattr(svc.dream_pipeline, "run"):
            pipeline_fn = svc.dream_pipeline.run

        def _persist_dream_state_closure(state: dict) -> None:
            # 【v5.24】委托模块级 _persist_dream_state（可单测；写队列提交在内部）
            _persist_dream_state(svc, state)

        svc.dream_scheduler = DreamScheduler(
            config=dream_cfg,
            pipeline_fn=pipeline_fn,
            state_persist_fn=_persist_dream_state_closure,
        )
        # 【FIX】注入GraphLite引用供梦境调度器拉取数据
        svc.dream_scheduler._graphlite_store = svc.graph_store
        # 注入FAISS引用供梦境后增量更新索引
        svc.dream_scheduler._faiss_index = svc.faiss_index
        svc.dream_scheduler._faiss_id_map = getattr(svc, "faiss_id_map", {})
        from api.routes import incremental_faiss_update
        svc.dream_scheduler._incremental_update_fn = incremental_faiss_update
        # 【P0-2】注入候选存储引用
        if hasattr(svc, 'dream_candidate_store'):
            svc.dream_scheduler._candidate_store = svc.dream_candidate_store
        logger.info("Dream system initialized")
    except Exception as e:
        errors.append(f"DreamSystem: {e}")
        logger.warning("Dream system init failed", error=str(e))

    # 9. 查询路由
    try:
        from retrieval.query_router import QueryRouter
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        class TfidfSearchIndex:
            """包装 TF-IDF 向量化器提供 search() 接口。"""
            def __init__(self):
                # 字符级 2-4gram：兼容中文单字/短文本（默认 \b\w+\b 对 CJK 边界失效）
                self.vectorizer = TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4), max_features=5000
                )
                self._fitted = False
            def fit(self, texts):
                if texts:
                    self.matrix = self.vectorizer.fit_transform(texts)
                    self._fitted = True
                    self.texts = texts
            def search(self, query, k=20):
                if not self._fitted or not hasattr(self, "matrix"):
                    return []
                q_vec = self.vectorizer.transform([query])
                scores = cosine_similarity(q_vec, self.matrix)[0]
                top_k = min(k, len(scores))
                if top_k == 0:
                    return []
                top_indices = np.argsort(scores)[-top_k:][::-1]
                return [(self.texts[i], float(scores[i])) for i in top_indices]

        tfidf_index = TfidfSearchIndex()
        svc.tfidf_index = tfidf_index

        qr_kwargs = {
            "graphlite_store": svc.graph_store,
            "faiss_index": svc.faiss_index,
            "tfidf_index": tfidf_index,
            "encoder": svc.encoder,
            # 【修复】query_router 和 _routes 共享同一个 faiss_id_map 对象
            "faiss_id_map": svc.faiss_id_map,  # 引用传递
            "episode_cache": getattr(svc, "_episode_cache", {}) or EpisodeCache(),  # 【Perf】共享缓存，flush_faiss_buffer 的修改对 query_router 可见
            # 【P2-a V-Mem】services 引用：视觉通道共享 CLIP 嵌入器 + 512→384 投影
            "services": svc,
            # 【v5.50.0 P2】属性别名归一表注入（extended JSON 顶层 attr_aliases；空 → 零回归）
            "attr_aliases": ontology_extended_types.get("attr_aliases"),
        }
        rcfg = cfg.retrieval
        qr_kwargs["config"] = _build_router_config(rcfg)
        svc.query_router = QueryRouter(**qr_kwargs)
        logger.info("QueryRouter initialized")

        # 【自演化】包装检索层，实现检索配置自演化
        try:
            from retrieval.self_evolving import SelfEvolvingRetrieval
            svc.query_router = SelfEvolvingRetrieval(svc.query_router)
            # 启动加载持久化演化参数（无文件/损坏 → 保持 config 初始值）
            svc.query_router.restore_state()
            # 梦境侧检索健康探针信号入口（探针直调内层 _qr，不走 retrieve()）
            if getattr(svc, "dream_pipeline", None) is not None:
                svc.dream_pipeline.retrieval_guard = svc.query_router
            logger.info("SelfEvolvingRetrieval wrapped")
        except Exception as evo_e:
            logger.warning("SelfEvolvingRetrieval init failed", error=str(evo_e))
    except Exception as e:
        errors.append(f"QueryRouter: {e}")
        logger.warning("QueryRouter init failed", error=str(e))

    # 10. 记忆投毒防御引擎（可独立于 GraphLite 运行）
    try:
        from core.defense import MemoryDefenseEngine
        # 【v5.45.0 P2-2】cfg.defense 已是 core.defense.DefenseConfig 实例
        # （settings.py 复用 core 版, 双定义消除）→ 直接传入, 删除手工逐字段映射。
        svc.defense_engine = MemoryDefenseEngine(
            config=cfg.defense,
            encoder=svc.encoder,
        )
        logger.info("DefenseEngine initialized",
                     enabled=cfg.defense.enabled, silent=cfg.defense.silent)
    except Exception as e:
        errors.append(f"DefenseEngine: {e}")
        logger.warning("DefenseEngine init failed (fallback: no defense)", error=str(e))

    # 11. 隔离存储（依赖 GraphLite）
    if svc.graph_store is not None:
        try:
            from core.quarantine_store import QuarantineStore
            svc.quarantine_store = QuarantineStore(graph_store=svc.graph_store)
            # 启动时从 GraphLite 同步已有隔离节点
            q_count = svc.quarantine_store.refresh()
            logger.info("QuarantineStore initialized", quarantined_count=q_count)
        except Exception as e:
            errors.append(f"QuarantineStore: {e}")
            logger.warning("QuarantineStore init failed (fallback: in-memory only)", error=str(e))
    else:
        # 无 GraphLite 时使用纯内存模式
        try:
            from core.quarantine_store import QuarantineStore
            svc.quarantine_store = QuarantineStore()
            logger.info("QuarantineStore initialized (memory-only, no GraphLite)")
        except Exception as e:
            errors.append(f"QuarantineStore: {e}")

    if errors:
        logger.warning("Services initialized with errors", count=len(errors), errors=errors)
    else:
        logger.info("All services initialized successfully")

    return svc


async def _startup_retrieval_prep(svc: Services) -> None:
    """启动期检索就绪准备（在 lifespan yield 前 await，阻塞就绪）。

    把冷启动一次性加载从「首条用户查询」挪到「服务启动」，使首条真实查询落在稳态量级。
    依序：FAISS 索引加载/重建 → BM25/visual/reranker 三段 prewarm → 完整 FUSION 检索预热。
    每段独立 fail-soft：单段失败只记 WARNING，不阻断服务启动（预热是优化，非启动前置）。
    """
    # 重建 FAISS 索引 + TF-IDF 拟合（在 yield 前完成，避免与首条查询抢资源）
    try:
        from api.routes import rebuild_index
        logger.info("Startup: auto-building FAISS + TF-IDF...")
        result = await rebuild_index(svc)
        idx = result.get("indexed_count", 0)
        # 注意: rebuild_index (api/routes/system.py) 内部已做 TF-IDF fit
        # (含 GraphLite 嵌套/b64 兼容解析), 此处无需重复拟合。
        logger.info("Startup: FAISS auto-build complete", indexed=idx)
    except Exception as e:
        logger.warning("Startup FAISS auto-build skipped (non-fatal): %s", e)

    # 【P1-2】启动异步预热 BM25 索引（超时保护；失败静默降级，不阻塞启动）
    qr = svc.query_router
    # SelfEvolvingRetrieval 包装时取内层 QueryRouter（_qr 为私有包装目标）
    inner_qr = getattr(qr, "_qr", qr) if qr is not None else None
    if inner_qr is not None and hasattr(inner_qr, "prewarm_bm25"):
        try:
            await inner_qr.prewarm_bm25()
            logger.info("Startup: BM25 prewarm complete")
        except Exception as e:
            logger.warning("Startup BM25 prewarm skipped (non-fatal): %s", e)

    # 【P2-a V-Mem】启动异步预热视觉索引（失败静默降级，不阻塞启动）
    if inner_qr is not None and hasattr(inner_qr, "prewarm_visual"):
        try:
            await inner_qr.prewarm_visual()
            logger.info("Startup: visual index prewarm complete")
        except Exception as e:
            logger.warning("Startup visual prewarm skipped (non-fatal): %s", e)

    # 【P3a R1】启动异步预热 bge-reranker（冷启动护栏，失败静默降级不阻塞启动）
    if inner_qr is not None and hasattr(inner_qr, "prewarm_reranker"):
        try:
            await inner_qr.prewarm_reranker()
            logger.info("Startup: reranker prewarm complete")
        except Exception as e:
            logger.warning("Startup reranker prewarm skipped (non-fatal): %s", e)

    # 【v6.32 启动预热】固定短查询跑一次完整 FUSION 检索（全链路预热：reranker /
    # BM25 / 社区成员 sidecar / 向量编码器）。默认开、fail-soft、可经配置关闭；
    # 检索是同步链路 → 线程池执行，不阻塞事件循环。预热后清空结果缓存防污染。
    try:
        await asyncio.to_thread(_run_retrieval_warmup, svc)
    except Exception as e:
        logger.warning("Startup retrieval warmup skipped (non-fatal): %s", e)


async def _startup_ontology_sync(svc: Services) -> None:
    """【v6.35 本体同步启动化】把一次性本体同步从「首条检索请求」挪到「启动期、就绪前」。

    根因（Hermes py-spy 实测）：search.py 原 lazy 同步挂在首条用户检索请求上，
    _populate_relationships 是「每 episode × 每对实体」的嵌套循环，逐条
    execute_cypher（MATCH 存在性 + INSERT）——数百次单独 DB 锁，实测首条查询
    ~5-8s。此处与请求路径同样经 qsubmit 走写队列并 await，在 lifespan yield 前
    完成 → 服务对外服务时 _ontology_synced 已为 True，首条查询不再付这笔成本。
    fail-soft：任何异常只记 WARNING 并继续启动，且异常时不置 _ontology_synced=True
    （保留 search.py 请求期幂等兜底）。
    """
    ov = getattr(svc, "ontology_validator", None)
    if ov is None:
        return
    if getattr(ov, "_ontology_synced", False):
        return
    try:
        await qsubmit(svc, ov.sync_entity_types_to_graphlite)
        await qsubmit(svc, ov._populate_relationships)
        ov._ontology_synced = True
        logger.info("Startup: ontology sync complete (entity types + RELATES_TO edges)")
    except HTTPException:
        # 写队列忙/关闭：不阻断启动，保留请求期兜底（首条查询仍会触发 lazy sync）
        logger.warning("Startup ontology sync deferred (write queue busy); "
                       "first query falls back to lazy sync")
    except Exception:
        logger.warning("Startup ontology sync failed (non-fatal); "
                       "first query falls back to lazy sync", exc_info=True)


def _startup_stagger_delay(slot: int) -> float:
    """启动后台任务错峰延迟（秒）。

    【v6.34 首条冷启动】就绪瞬间启动的后台任务（user-profile 扫描 / dream poll /
    embed 队列消费 / hyperedge sweep）与首条用户查询抢 CPU，实测首条 ~6.7s（Batches
    速率逐次衰减 7.6 → 2.86 → 1.53 it/s，典型 CPU 争抢特征）。给各任务在首次执行前
    加 startup_background_stagger_s * slot 初始延迟，错开首条查询窗口。
    0 = 现状行为（立即执行，可回退）。fail-soft：任何读取/换算异常回退 0，
    绝不影响后台任务本身或启动。
    """
    try:
        base = float(getattr(getattr(get_settings(), "api", None),
                             "startup_background_stagger_s", 0.0))
    except Exception:
        return 0.0
    if base <= 0:
        return 0.0
    return base * max(1, int(slot))


async def _staggered_start(slot: int) -> None:
    """后台任务错峰初始延迟（fail-soft；asyncio.CancelledError 照常向上传播）。

    错峰是优化而非正确性前提：任何非取消异常都静默回退为「立即执行」，绝不影响
    后台任务本体或启动；只有 shutdown 的取消信号（CancelledError）照常向上传播。
    """
    try:
        delay = _startup_stagger_delay(slot)
        if delay > 0:
            await asyncio.sleep(delay)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """应用生命周期管理"""
    # startup
    configure_logging()
    app.state.config = load_settings()
    app.state.logger = logger
    logger.info("SHM v%s starting up", __version__,
                config_path=str(get_settings().overgraph.database_path))

    # 注册 SIGTERM/SIGINT 处理器（最早注册，避免启动期信号被默认终止）
    _register_signal_handlers(asyncio.get_running_loop())

    # 初始化所有服务并注入
    svc = _init_services()
    init_services(svc)
    logger.info("Services injected into route handlers")

    # user-profile 构建不影响检索正确性/延迟 → 保留为后台任务（yield 后执行）。
    # 检索相关启动工作（FAISS 加载 + prewarm 三段 + FUSION 预热）已移至模块级
    # _startup_retrieval_prep，在 yield 前 await（见下方调用点）。
    async def _startup_user_profile() -> None:
        # 【v6.34 首条冷启动】错峰：首次扫描前睡 stagger*1，避免与首条查询抢 CPU
        await _staggered_start(1)
        # 【User-Profile】后台扫描节点 → 构建画像 → 落盘 + 注入内存常驻
        # （先读持久画像；扫描/查询失败或空结果 → 保留旧画像，防空覆盖已有 JSON；
        #  仅非空重建结果才覆盖写，失败静默降级，不阻塞启动）
        # 【P2-单租户语义】全库扫描 + 模块级 _USER_PROFILE 全局，不按 namespace
        # 隔离——当前产品单租户部署，跨 namespace 画像共享为已知接受语义；
        # 多租户需按 {namespace: profile} 键控 + 此处按 ns 过滤扫描。
        try:
            from core import user_profile as _up
            from retrieval.query_router import set_user_profile
            profile = _up.load_profile(_up._DEFAULT_PROFILE_PATH)
            if svc.graph_store is not None:
                # 【P3】同步 query_cypher 移入线程池，避免阻塞事件循环；
                # 排除 archived/quarantine 节点（同检索侧过滤语义）
                rows = await asyncio.to_thread(
                    svc.graph_store.query_cypher,
                    "MATCH (e:EpisodeNode) "
                    "WHERE (e.archived IS NULL OR e.archived = false) "
                    "AND (e.quarantine IS NULL OR e.quarantine = false) "
                    "RETURN e LIMIT 10000",
                )
                profile = _up.rebuild_or_keep(profile, _up.scan_rows(rows, store=svc.graph_store))
            if profile:
                _up.save_profile(profile, _up._DEFAULT_PROFILE_PATH)
            set_user_profile(profile)
            total = sum(len(g) for g in profile.values())
            logger.info("Startup: user profile ready",
                        entries=total, groups=list(profile.keys()))
        except Exception as e:
            logger.warning("Startup user-profile build skipped (non-fatal): %s", e)

    async def _cleanup_dream_candidates() -> None:
        """启动时清理过期的梦境候选文件（保留最近50个）。"""
        try:
            import os, glob
            cand_dir = os.path.join(os.path.dirname(__file__), "..", "data", "dream_candidates")
            if not os.path.isdir(cand_dir):
                return
            files = sorted(glob.glob(os.path.join(cand_dir, "*.json")), key=os.path.getmtime, reverse=True)
            if len(files) > 50:
                for f in files[50:]:
                    try:
                        os.remove(f)
                    except Exception:
                        pass
                logger.info("Startup cleanup: purged %d old dream candidates (kept 50)", len(files) - 50)
        except Exception:
            pass

    # 【v6.33】检索就绪准备在 yield 前 await —— 服务在预热完成前不接受任何请求，
    # 消除「首条真实查询与预热抢 CPU/模型/DB」的竞态（Hermes 实测首条 12.73s）。
    await _startup_retrieval_prep(svc)

    # 【v6.35 本体同步启动化】本体一次性同步也在 yield 前 await（fail-soft）——
    # 服务开始对外服务时 _ontology_synced 已为 True，首条查询不再付这笔成本。
    await _startup_ontology_sync(svc)

    # user-profile 构建不影响检索正确性/延迟 → 仍在后台执行
    startup_task = asyncio.create_task(_startup_user_profile())
    cleanup_task = asyncio.create_task(_cleanup_dream_candidates())

    # 启动梦境调度器后台轮询（每60秒检查一次触发条件）
    DREAM_POLL_INTERVAL = 60.0

    # 【P1-3】从 GraphLite SystemNode 恢复梦境调度器状态
    if svc.graph_store is not None and svc.dream_scheduler is not None:
        try:
            rows = svc.graph_store.query_cypher(
                "MATCH (s:SystemNode) WHERE s.id = 'dream_scheduler_state' "
                "RETURN s.payload AS payload"
            )
            payload_str = _extract_system_payload(rows)
            if payload_str:
                import json as _json
                state = _json.loads(payload_str)
                svc.dream_scheduler.load_state(state)
                # 【H5】重启 reconcile：若上次梦境运行中（崩溃中断），标记 interrupted 并允许下次触发
                svc.dream_scheduler.reconcile_after_restart()
                logger.info("Dream scheduler state restored: %s", {
                    k: v for k, v in state.items() if k != "saved_at"})
            elif rows:
                # 有状态行却取不到 payload：这是数据/投影契约问题，不能静默
                logger.warning(
                    "Dream scheduler state row present but payload unreadable: %r",
                    rows[0])
        except Exception as e:
            # 启动期状态恢复失败不应阻断启动，但必须可见（此前 debug 级被淹没）
            logger.warning("Dream scheduler state restore failed: %s: %s",
                           type(e).__name__, e)

    async def _dream_poll_loop() -> None:
        # 【v6.34 首条冷启动】错峰：首次 poll 前睡 stagger*2，避免与首条查询抢 CPU
        await _staggered_start(2)
        logger.info("Dream poll loop started", interval=DREAM_POLL_INTERVAL)
        while True:
            try:
                await asyncio.sleep(DREAM_POLL_INTERVAL)
                # ── API Key 热同步：检查 Hermes 的 .env 文件是否有更新 ──
                try:
                    if hasattr(svc, 'dream_pipeline') and svc.dream_pipeline is not None:
                        llm = getattr(svc.dream_pipeline, 'llm_client', None)
                        if llm and hasattr(llm, 'hot_reload'):
                            if llm.hot_reload():
                                logger.info("API Key hot-reloaded from ~/.hermes/.env")
                except Exception:
                    pass
                # 定期 flush FAISS 缓冲区（每 5 秒，因为写入路径不再同步 flush）
                try:
                    from api.routes import flush_faiss_buffer
                    flushed = flush_faiss_buffer(svc)
                    if flushed:
                        logger.debug("Periodic FAISS buffer flush: %d vectors", flushed)
                except Exception:
                    pass
                if svc.dream_scheduler is not None and hasattr(svc.dream_scheduler, "check_and_trigger"):
                    triggered = await svc.dream_scheduler.check_and_trigger()
                    if triggered:
                        logger.info("Dream triggered by poll loop")
                        # 【H4】状态保存已移至调度器内部（_run_dream finally 保存最新状态），
                        # 此处不再立即保存"梦境运行前"状态
                    # 自动 apply 梦境候选
                    if hasattr(svc, "dream_candidate_store") and svc.dream_candidate_store is not None:
                        try:
                            # 【v5.24】auto_apply 的 _persist_community_nodes（循环
                            # execute_cypher 写）整体入队 → 不在 loop 线程同步写；
                            # 队列积压超阈值时延迟（dream 写量大，避免占满单写者额度）
                            q = getattr(svc, "write_queue", None)
                            if q is not None and q.pending_count() > q.max_pending // 2:
                                logger.warning(
                                    "Write queue busy (%d pending), dream auto-apply deferred",
                                    q.pending_count(),
                                )
                            else:
                                # 【心跳】长写（PRUNE + _persist_community_nodes 可达
                                # 10-17 分钟）期间周期 touch 写队列心跳，避免看门狗
                                # CRITICAL 误报。qsubmit 原样转发 heartbeat_fn →
                                # submit 透传 _WriteTask，写线程侧心跳线程每
                                # _heartbeat_interval（默认 30s）调用一次。
                                hb = q.touch_activity if q is not None else None
                                applied, communities, deleted, summaries = await qsubmit(
                                    svc, svc.dream_candidate_store.auto_apply_candidates,
                                    svc.graph_store, priority="normal",
                                    heartbeat_fn=hb,
                                )
                                if applied > 0:
                                    logger.info("Auto-applied %d dreams: %d communities, %d files cleaned", applied, communities, deleted)
                                    # 【v5.37】Skill-Bridge：auto_apply 返回的社区摘要 → 固化为
                                    # Hermes skill（纯文件 IO，无 LLM 调用，poll loop 不卡）
                                    try:
                                        from core.skill_bridge import sync_from_dream
                                        # 【v5.37】同步文件 IO（大 skills 目录扫描）→ 线程池，
                                        # 不阻塞事件循环
                                        created = await asyncio.to_thread(sync_from_dream, summaries)
                                        if created:
                                            logger.info(
                                                "Skill-Bridge: %d skills from dream: %s",
                                                len(created), created,
                                            )
                                    except Exception:
                                        logger.exception("Skill-Bridge sync error (non-fatal)")
                        except HTTPException:
                            logger.warning("Write queue busy, dream auto-apply deferred")
                        except Exception:
                            logger.exception("Auto-apply error (non-fatal)")
            except asyncio.CancelledError:
                logger.info("Dream poll loop cancelled")
                break
            except Exception:
                logger.exception("Dream poll error (non-fatal)")
        logger.info("Dream poll loop ended")

    async def _hyperedge_sweep() -> None:
        """定时扫描未形成超边的节点，尝试自动创建超边。"""
        import asyncio
        HYPEREDGE_SWEEP_INTERVAL = 600.0  # 每10分钟
        # 【v6.34 首条冷启动】错峰：在既有 600s 启动延迟前再睡 stagger*4
        await _staggered_start(4)
        await asyncio.sleep(HYPEREDGE_SWEEP_INTERVAL)  # 启动后延迟
        while True:
            try:
                await asyncio.sleep(HYPEREDGE_SWEEP_INTERVAL)
                if svc.hyperedge_manager is not None and svc.graph_store is not None:
                    # 扫描长时间窗口内的同源节点
                    cutoff = time.time() - 7200
                    rows = await asyncio.to_thread(
                        svc.graph_store.query_cypher,
                        "MATCH (e:EpisodeNode) WHERE e.created_at >= $cutoff "
                        "RETURN e.id, e.source, e.content ORDER BY e.created_at DESC LIMIT 100",
                        {"cutoff": cutoff},
                    )
                    if rows and len(rows) >= 2:
                        logger.debug("Hyperedge sweep: %d recent episodes found, idle check", len(rows))
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    poll_task = asyncio.create_task(_dream_poll_loop())
    hyperedge_task = asyncio.create_task(_hyperedge_sweep())

    # 【Perf】嵌入队列消费 loop — 每 5 秒 flush FAISS
    async def _embed_poll_loop() -> None:
        # 【v6.34 首条冷启动】错峰：首次消费嵌入队列前睡 stagger*3，避免与首条查询抢 CPU
        await _staggered_start(3)
        logger.info("Embed poll loop started (interval=5s)")
        while True:
            try:
                # 导入 consumer 函数
                from api._routes import _process_embed_queue
                await _process_embed_queue(svc)  # 【v5.24】async：hebbian 写经队列，不阻塞 loop
            except Exception:
                logger.exception("Embed poll error (non-fatal)")
            await asyncio.sleep(5)
    embed_task = asyncio.create_task(_embed_poll_loop())

    yield
    # shutdown
    poll_task.cancel()
    hyperedge_task.cancel()
    # 【v5.23】先 drain 写队列（在途写全部落库），再关 GraphLite——
    # 反序会导致在途写挂在已关闭的 session 上
    if getattr(svc, "write_queue", None) is not None:
        try:
            svc.write_queue.shutdown(drain=True)
            logger.info("WriteQueue drained and shut down")
        except Exception:
            logger.exception("WriteQueue drain failed (non-fatal)")
    if svc.graph_store:
        svc.graph_store.close()
    logger.info("SHM v%s shutting down", __version__)


def create_app() -> FastAPI:
    """创建 FastAPI 应用实例"""
    app = FastAPI(
        title="SHM — 自演化超图记忆系统",
        version=__version__,
        lifespan=lifespan,
    )

    # CORS — 生产环境应配置具体域名（通过 SHM_CORS_ORIGINS 环境变量）
    origins = os.environ.get("SHM_CORS_ORIGINS", "")
    if origins:
        allow_origins = [o.strip() for o in origins.split(",")]
    else:
        allow_origins = ["http://127.0.0.1:8000"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 请求体大小限制（防止 DoS）
    max_body = int(os.environ.get("SHM_MAX_BODY", str(8 * 1024 * 1024)))  # 默认 8MB
    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            # 非整数 / 负数 Content-Length → 400，不抛 ValueError → 500
            try:
                length = int(content_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "bad_request",
                    "detail": f"Invalid Content-Length: {content_length!r}"})
            if length < 0:
                return JSONResponse(status_code=400, content={"error": "bad_request",
                    "detail": f"Invalid Content-Length: {content_length!r}"})
            if length > max_body:
                return JSONResponse(status_code=413, content={"error": "request_too_large",
                    "detail": f"Max body size: {max_body} bytes"})
        return await call_next(request)

    # 认证 + 速率限制（在 observe_request 之前）
    from gateway.auth import create_auth_middleware, is_dev_mode
    dev_mode = is_dev_mode()
    skip_paths = ["/health", "/metrics", "/api/health", "/api/version"]
    app.middleware("http")(create_auth_middleware(dev_mode=dev_mode, skip_paths=skip_paths))

    # ── 只读探活/版本端点（免认证，供负载均衡/监控直接调用） ──
    @app.get("/api/health", summary="轻量探活（免认证）")
    async def api_health() -> dict:
        """只读探活：status 恒为 "ok"；graph/faiss 状态经 HealthChecker 动态检测。

        _services 未初始化（应用尚未完成 startup）时回退 False 并仍返回 200，
        不做 503 失败语义——探活端点必须始终可被调用。
        """
        # 模块属性引用：读取 _deps._services 的实时值（init_services 启动时赋值）
        svc = _deps._services
        if svc is None:
            return {"status": "ok", "graph_connected": False, "faiss_loaded": False}
        result = HealthChecker(
            graph_store=svc.graph_store,
            faiss_index=svc.faiss_index,
        ).check()
        return {
            "status": "ok",
            "graph_connected": result.graph_connected,
            "faiss_loaded": result.faiss_loaded,
        }

    @app.get("/api/version", summary="版本信息（免认证）")
    async def api_version() -> dict:
        """只读版本：从 shm._version 导入，禁止硬编码。"""
        return {"version": __version__, "version_name": __version_name__}

    # 请求级中间件：trace_id + 性能监控
    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        trace_id = request.headers.get("X-Trace-Id", uuid.uuid4().hex[:16])
        request.state.trace_id = trace_id
        start = time.time()
        response = await call_next(request)
        duration = time.time() - start
        # 【G3 安全面】Prometheus endpoint label 用路由模板（去参数化），
        # 不用原始 URL path——否则每个具体 ID 都创建永久序列（无界基数 +
        # 免认证 /metrics 泄露访问过的 ID）。取不到 route 归 other，
        # 绝不回退原始 path。
        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "other"
        record_request(request.method, endpoint, response.status_code, duration)
        response.headers["X-Trace-Id"] = trace_id
        return response

    # 熔断器 open → 503 而非 500（P2-C: 未防护调用方如 communities.py:106
    # 读路径直接用 execute_cypher，跳闸时抛出 CircuitBreakerOpen）
    @app.exception_handler(CircuitBreakerOpen)
    async def _circuit_breaker_open_handler(
        request: Request, exc: CircuitBreakerOpen
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": "circuit_open"})

    app.include_router(router)
    app.include_router(dashboard_router)
    return app
