"""
YAML 配置加载器 + 环境变量覆盖
=============================
从 config/defaults.yaml 加载默认配置，支持 SHM_<SECTION>__<KEY> 环境变量覆盖。

示例:
    export SHM_TAU__TAU_DECAY_SECONDS=3600
    export SHM_KUZU__DATABASE_PATH=/data/shm_prod
    export SHM_API__PORT=8080
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from typing import get_type_hints

from core.ontology_validator import OntologyConfig
# 【v5.45.0 P2-2】复用 core.defense 版 DefenseConfig —— 消除双定义永久漂移
# （同 v5.44.1 OntologyConfig 方案 A）。core.defense 不依赖 config.settings,
# 无循环 import; 字段一致由 _build_settings 的 __dataclass_fields__ 过滤保证。
from core.defense import DefenseConfig
from core.schema_versioning import SchemaVersioningConfig


def _get_defaults_path() -> Path:
    """获取 defaults.yaml 的绝对路径（相对于本文件所在目录）。"""
    return Path(__file__).resolve().parent / "defaults.yaml"


@dataclass
class TauConfig:
    tau_initial: float = 1.0
    tau_decay_seconds: float = 1800.0
    decay_threshold: float = 0.1
    refresh_on_access: bool = True
    tau_form: str = "exp"          # "exp" | "pow" | "frac"
    alpha: float = 0.5             # pow 专用，幂律强度 (0,1]
    frac_K: int = 8                # frac 专用，指数模式数
    frac_scale_factor: float = 10.0  # frac 专用，对数间隔最大尺度倍数


@dataclass
class HebbianConfig:
    k_sparsity: int = 8
    learning_rate: float = 0.1
    decay_constant: float = 0.01
    activation_threshold: float = 0.3
    max_connections_per_node: int = 64
    # v2.0: 持久化配置（与 core.hebbian.HebbianConfig 对齐——注入 graphlite_store
    # 后 _persist_batch 生效；缺字段会在注入时踩 AttributeError 雷，审计 H1）
    persist_to_graph: bool = True
    persist_every_n_updates: int = 1


@dataclass
class SSMConfig:
    hidden_dim: int = 128
    input_dim: int = 8
    gate_threshold: float = 0.5
    state_decay: float = 0.9
    seed: int = 42
    feat_mean_activation: int = 0
    feat_age_hours: int = 1
    feat_access_freq: int = 2
    feat_member_count: int = 3
    feat_community_density: int = 4
    feat_tau_mean: int = 5
    feat_tau_variance: int = 6
    feat_connection_entropy: int = 7


@dataclass
class WriteGateConfig:
    """【D-MEM RPE 写入门控】多巴胺奖励预测误差批判路由（默认关零回归）

    生物原型：多巴胺神经元编码奖励预测误差（RPE）——新信息与已有记忆的
    预测差距（惊奇度）决定记忆深度。批判路由器按惊奇度 + 长期效用三分流：
    深度写入（EpisodeNode 梦境候选）/ 快速缓存（τ 降低加速衰减）/ 忽略。
    """
    enabled: bool = False       # 开关：产品端实验，默认关
    surprise_deep: float = 0.45  # 惊奇度 ≥ 此值 → 深度写入（新信息）
    surprise_cache: float = 0.25  # 惊奇度 ≥ 此值 → 快速缓存（τ 降低）
    utility_min: float = 0.5     # 效用下限（低于 → 忽略，即使高惊奇）
    cache_tau: float = 0.5       # 快速缓存 τ_initial（默认 1.0 的降级）
    top_k: int = 3              # 相似检索候选数
    world_model_alpha: float = 0.0  # P1 世界模型融合权重（0=关闭，零回归）

    def __post_init__(self) -> None:
        if not 0.0 <= self.surprise_cache <= self.surprise_deep <= 1.0:
            raise ValueError(
                f"WriteGateConfig 阈值须满足 0 <= cache({self.surprise_cache}) "
                f"<= deep({self.surprise_deep}) <= 1")
        if not 0.0 < self.cache_tau <= 1.0:
            raise ValueError(f"WriteGateConfig.cache_tau={self.cache_tau} 必须 ∈ (0, 1]")
        if not 0.0 <= self.world_model_alpha <= 1.0:
            raise ValueError(
                f"WriteGateConfig.world_model_alpha={self.world_model_alpha} 必须 ∈ [0, 1]")


@dataclass
class DreamConfig:
    idle_timeout_seconds: int = 300
    accum_threshold: int = 100
    min_interval_seconds: int = 60
    max_dream_duration_seconds: int = 450
    cpu_affinity_low_priority: bool = True
    memory_limit_mb: int = 256


@dataclass
class GraphLiteConfig:
    """【legacy】GraphLite 后端配置——v6.0.0 已由 OverGraph 替代，保留一个发布周期供回滚，下版删除。"""
    database_path: str = "./data/shm_graphlite_db"
    buffer_pool_size_mb: int = 256
    max_threads: int = 4


@dataclass
class HNSWConfig:
    """OverGraph HNSW 索引参数（D11 graph.hnsw.*）。

    仅 ef_search 生效（vector_search(ef_search=) 透传，见 OverGraphStore.
    vector_search_dense）。m/ef_construction 无 SDK 设置 API（open() 拒绝
    未知选项，实证）→ 死配置已移除。
    """
    ef_search: int = 64


@dataclass
class GraphConfig:
    """图后端单开关（v6.0.0: OverGraph 唯一后端）"""
    backend: str = "overgraph"      # overgraph（graphlite 字段保留一个发布周期供回滚）
    hnsw: HNSWConfig = field(default_factory=HNSWConfig)


@dataclass
class OverGraphConfig:
    """OverGraph 引擎配置（design_overgraph_store.md 任务书 8）"""
    database_path: str = "./data/shm_overgraph_db"
    dense_vector_dimension: int = 512
    # R1 P2#9 实证：vector_search score 恒为 cosine —— l2/cosine 双开库同向量
    # 对拍 score 逐位一致（引擎忽略选项）。字段保留仅为引擎 open() 参数兼容。
    dense_vector_metric: str = "cosine"


@dataclass
class FAISSConfig:
    dimension: int = 512
    index_type: str = "IVFFlat"
    nlist: int = 100
    nprobe: int = 10


@dataclass
class CommunityExpansionConfig:
    """社区扩召回配置（v5.41.0 Community-Expansion）"""
    enabled: bool = True        # 开关：关闭时行为 = 现状（bit 级一致）
    boost: float = 0.6          # 扩展分 = relevance × min(种子分) × boost（相对尾分缩放）
    threshold: float = 0.5      # 社区相关度闸口（BM25-on-summary relevance < threshold 丢弃）
    max_members: int = 10       # 每社区最大成员召回数
    budget_s: float = 2.0       # 单次 get_community_members_batch 熔断阈值（秒）；<=0 关闭熔断。2.0 = sidecar 路径实测 ≤36ms 永不误触，真慢路径 8s 照常熔断
    breaker_s: float = 300.0    # 熔断窗口（秒）：打开后跳过社区扩展，到期半开重试（结构性慢 → 长窗口）
    backoff_n: int = 3          # 连续 N 次半开重试仍超预算 → 退避加倍
    backoff_max_s: float = 3600.0  # 退避窗口上限（秒）


@dataclass
class VisualRecallConfig:
    """视觉检索配置（v5.46.0 P2-a V-Mem 模态路由）"""
    enabled: bool = True        # 开关：关闭时行为 = 现状（bit 级一致）
    boost: float = 0.6          # 视觉分 = 1/(1+dist) × min(种子分) × boost（相对尾分缩放，严格低于文本种子）
    max_results: int = 5        # 每查询最多追加的视觉结果数
    visual_limit: int = 10000   # prewarm 拉取 VisualNode 上限


@dataclass
class MesaConfig:
    """MESA 记忆增强检索配置（v5.49.0 MESA 合成节点通道）"""
    enabled: bool = False       # 开关：关闭时行为 = 现状（bit 级一致；默认关，与 community 默认开不同）
    boost: float = 0.4          # 合成分 = relevance × min(种子分) × boost（严格 < community_expansion.boost=0.6）
    threshold: float = 0.5      # BM25-on-summary 相关度阈值（对齐 community_expansion）
    max_nodes: int = 5          # 每查询最多合成节点数

    def __post_init__(self) -> None:
        # 【P2-2】max_nodes 下界校验：0/负数会让 _mesa_synthesis 先 append 再
        # break 仍合成 1 条——配置期 fail-fast 拒绝非法值。
        if self.max_nodes < 1:
            raise ValueError(f"MesaConfig.max_nodes={self.max_nodes} 必须 >= 1")
        # 【P2-3】boost 上界校验：严格 < community_expansion.boost=0.6（取 0.59
        # 与 self_evolving._MESA_BOOST_MAX 对齐，float 精度下不越 0.6）——配置期
        # fail-fast 拒绝非法值；community boost 调低场景由 _mesa_synthesis 运行时
        # clamp（min(boost, community_boost*0.95)）兜底。
        if not 0.0 <= self.boost <= 0.59:
            raise ValueError(f"MesaConfig.boost={self.boost} 超出 [0, 0.59]")


@dataclass
class EntityExpansionConfig:
    """实体扩召回配置（v5.53.0 P3c 跨消息多跳增强）"""
    enabled: bool = True        # 开关：关闭时行为 = 现状（bit 级一致）
    boost: float = 0.9          # 扩展分 = max(种子分) × boost（仅低于最高种子）
    max_results: int = 10       # 每实体最大召回数
    max_entities: int = 3       # 每查询最多提取实体数
    time_filter: bool = True    # 时间锚上界过滤（created_at <= session 时间锚）
    # 【2026-08-23 自适应扩展】频率门控实验：LoCoMo 200 问实测 84.5%（含扩展
    # 86.5%）→ 静态频率门控 -2pp（cat2 时间类 -4.8pp，高频主角时间题需扩展帮助）。
    # 方向错误 → 默认关闭（freq_adaptive=False 保持含扩展最优行为）；如需重试
    # sufficiency 驱动方案，显式开启并先 A/B。
    freq_adaptive: bool = False
    freq_threshold: int = 50    # 实体消息数超过该值判高频（配置化，可按库分位调）
    freq_boost: float = 0.5     # 高频实体降级扩展分系数
    freq_max_results: int = 3   # 高频实体降级最大召回数
    # 【2026-08-23 P0 sufficiency 门控】首轮证据充分（分差+distinct 达标）→
    # 跳过实体扩展；证据不足才全量扩展（替代失败的静态频率门控）。
    sufficiency_gate: bool = True

    def __post_init__(self) -> None:
        # 【R1 P2-1】boost/max_results/max_entities 校验（镜像 MesaConfig 做法）：
        # boost>=1 让扩展分反超最高种子（违反「仅低于最高种子」契约）、max<=0 让扩展
        # 静默空返回——配置期 fail-fast 拒绝非法值。
        if not 0.0 <= self.boost < 1.0:
            raise ValueError(f"EntityExpansionConfig.boost={self.boost} 必须 ∈ [0, 1)")
        if self.max_results < 1:
            raise ValueError(f"EntityExpansionConfig.max_results={self.max_results} 必须 >= 1")
        if self.max_entities < 1:
            raise ValueError(f"EntityExpansionConfig.max_entities={self.max_entities} 必须 >= 1")
        if not 0.0 <= self.freq_boost < 1.0:
            raise ValueError(f"EntityExpansionConfig.freq_boost={self.freq_boost} 必须 ∈ [0, 1)")
        if self.freq_threshold < 1:
            raise ValueError(f"EntityExpansionConfig.freq_threshold={self.freq_threshold} 必须 >= 1")
        if self.freq_max_results < 1:
            raise ValueError(f"EntityExpansionConfig.freq_max_results={self.freq_max_results} 必须 >= 1")


@dataclass
class FactChannelConfig:
    """【P0-③ AtomicFact 事实级中间层】检索通道配置（默认关零回归）"""
    enabled: bool = False       # 开关：评测 Phase A 显式开启
    boost: float = 0.85         # 事实分 = max(种子分) × boost（独立段降权）
    max_facts: int = 5          # 每查询最大事实候选数
    joint_enabled: bool = True  # 【方案 A】AtomicFact×PropertyVerNode 三元组联合通道

    def __post_init__(self) -> None:
        if not 0.0 <= self.boost < 1.0:
            raise ValueError(f"FactChannelConfig.boost={self.boost} 必须 ∈ [0, 1)")
        if self.max_facts < 1:
            raise ValueError(f"FactChannelConfig.max_facts={self.max_facts} 必须 >= 1")


@dataclass
class ScopeRecallConfig:
    """图作用域召回配置（阶段3 D5-D10；仅 overgraph 后端生效，graphlite hasattr no-op）"""
    enabled: bool = True        # 开关：关闭时行为 = 现状（bit 级一致）
    boost: float = 0.9          # 扩展分 = max(种子分) × boost（仅低于最高种子）
    max_depth: int = 2          # 作用域遍历跳数（D7 PoC：共享超边 co-member 需 2 跳）
    max_results: int = 10       # 每查询最多追加的图作用域结果数（硬上限）

    def __post_init__(self) -> None:
        # 镜像 EntityExpansionConfig 校验：boost>=1 让扩展分反超最高种子（违反
        # 「仅低于最高种子」契约）、max_depth<1 空转、max_results<1 静默空返回——
        # 配置期 fail-fast 拒绝非法值。
        if not 0.0 <= self.boost < 1.0:
            raise ValueError(f"ScopeRecallConfig.boost={self.boost} 必须 ∈ [0, 1)")
        if self.max_depth < 1:
            raise ValueError(f"ScopeRecallConfig.max_depth={self.max_depth} 必须 >= 1")
        if self.max_results < 1:
            raise ValueError(f"ScopeRecallConfig.max_results={self.max_results} 必须 >= 1")


@dataclass
class RetrievalConfig:
    top_k_l1: int = 5              # L1 FAISS 检索 top-K
    top_k_vector: int = 20         # L2 向量检索 top-K
    top_k_keyword: int = 20        # L3 关键词检索 top-K
    top_k_episodes: int = 20       # 中粒度：展开的情节数
    top_k_facts: int = 50          # 细粒度：最终返回的事实数
    score_threshold: float = 0.3   # 得分阈值过滤
    use_tau_rerank: bool = True    # 是否使用 τ 值重排序
    tau_weight: float = 0.4        # τ 值权重（混合模式）
    vector_weight: float = 0.6     # 向量相似度权重（混合模式）
    community_expansion: CommunityExpansionConfig = field(default_factory=CommunityExpansionConfig)
    visual_recall: VisualRecallConfig = field(default_factory=VisualRecallConfig)
    mesa: MesaConfig = field(default_factory=MesaConfig)
    entity_expansion: EntityExpansionConfig = field(default_factory=EntityExpansionConfig)
    scope_recall: ScopeRecallConfig = field(default_factory=ScopeRecallConfig)
    agentic_enabled: bool = False   # P0-2 多步锚点检索编排开关（默认关）
    rerank_enabled: bool = True     # bge-reranker 重排开关（默认开；仅 FUSION 生效）
    rerank_input_k: int = 15        # 送入 reranker 的头部候选数（尾部保持原序 append；40→15 压重排延迟）
    # 【长度分桶加速】按 len(content) 排序后连续切桶、逐桶 predict（桶内 padding 减少，
    # 实测 ~1.9-2.3x；cross-encoder 逐对独立，桶只影响 padding，与整批语义等价）
    rerank_length_bucketing: bool = True  # 长度分桶开关（默认开；False → 原整批 predict）
    rerank_buckets: int = 3              # 桶数（默认 3；> 候选数时按候选数截断）
    rerank_max_length: int = 512         # 送入 reranker 的最大 token 长度（512 = 历史默认，严格零行为变更；如需提速可选 384（1.27x / top-5 97.5%））
    # 【并发闸门】进程级 Semaphore 有界等待限制同时进行 reranker.predict 的请求数
    # （1 = 串行；0 = 完全禁用闸门；拿不到闸门 → WARNING + 跳过重排返回完整融合结果）
    rerank_max_concurrency: int = 1     # 闸门容量（并发上限）；0 完全禁用
    # 【并发闸门】有界等待超时（ms），严禁无限等待。Hermes 三配置实测（同口径全新查询）：
    # A 2000ms：并发8 5/8、并发12 12/12、压测后单条 2.98s；B 300ms：并发8 6/8、
    # 并发12 9/12、压测后单条 2.17s；C 关闸门：全超时、压测后单条 6.65s（最差）→ 定 300。
    rerank_gate_wait_ms: int = 300
    hyde_enabled: bool = False      # P3b HyDE 假设文档增强开关（默认关；仅 FUSION 生效）
    hyde_mode: str = "dual"         # P3b HyDE 模式：dual（双路合并）/ replace（仅假设向量）
    hyde_timeout: float = 1.5       # P3b HyDE LLM 生成超时（秒），失败静默降级单路
    # 【P0 达摩院收敛】FUSION 融合路径每通道候选深度独立参数化（默认扩池防
    # top_k_vector=20 截断；仅 FUSION 生效，级联 L1/L2/L3 仍走 top_k_* 零回归）
    fusion_vector_topk: int = 100   # FUSION 向量通道 FAISS 检索深度
    fusion_bm25_topk: int = 100     # FUSION BM25 通道候选深度
    fusion_entity_topk: int = 100   # FUSION 实体通道候选深度（GQL LIMIT 走 k*2）
    # 【P0 达摩院收敛】扩池后跨通道近重复去重（仅 FUSION 生效）：归一化文本字符
    # bigram Jaccard ≥ 阈值判近重复，贪心保留融合分最高代表项；短文本跳过防误杀
    fusion_dedup_enabled: bool = True    # 近重复去重开关
    fusion_dedup_threshold: float = 0.9  # 相似度 ≥ 此值判近重复（∈ (0,1)）
    fusion_dedup_min_len: int = 40       # 短文本跳过（字符数 < 此值不参与去重）
    # RPE 惊奇度信号检索重排（P3-C，默认关零回归；仅 FUSION 生效）
    rpe_rerank_enabled: bool = False  # 开关：write 侧 rpe_surprise → 检索轻 boost/dampen
    rpe_rerank_high: float = 0.7      # 惊奇度 > 此值 → ×1.05 boost（钳制不超种子最高分）
    rpe_rerank_low: float = 0.3       # 惊奇度 < 此值 → ×0.95 dampen
    # P1 世界模型预测残差独立阈值消费（默认关零回归；仅 FUSION 生效）
    rpe_sigma_enabled: bool = False   # 开关：rpe_surprise_sigma → 检索轻 boost/dampen
    rpe_sigma_high: float = 0.7       # 预测残差 > 此值 → ×1.05 boost（钳制不超种子最高分）
    rpe_sigma_low: float = 0.3        # 预测残差 < 此值 → ×0.95 dampen
    # 【v6.29 检索超时修复 Part 2】扩展步骤预算熔断统一兜底：单步耗时超 budget_s → 打开
    # 该步熔断 breaker_s 秒，窗口内跳过并返回原入参（fail-soft）。默认宽松，正常不触发；
    # step_budget_s<=0 关闭（行为逐字节一致）。step_budget 可选 per-step 覆盖
    # {name: {budget_s, breaker_s}}，缺省回落统一兜底值。
    step_budget_s: float = 1.0        # 统一兜底熔断阈值（秒）
    step_breaker_s: float = 30.0      # 统一兜底熔断窗口（秒），到期半开重试
    step_budget: dict = field(default_factory=dict)  # 个别步覆盖 {name: {budget_s, breaker_s}}
    # 【v6.30 检索超时修复 Part 3】扩展步骤总预算守卫：进入 _finish 后已耗时超过
    # 此值 → 跳过后续尚未执行的扩展步骤，直接去重/排序/返回。rerank 与去重属必须
    # 步骤不受此守卫跳过。默认宽松，正常查询（1.6-3.7s）不受影响；<=0 关闭守卫。
    total_step_budget_s: float = 3.0   # 扩展步骤总预算（秒）
    # 【v6.32 启动预热】服务启动时用固定短查询跑一次完整 FUSION 检索，把冷启动
    # 一次性加载（reranker/BM25/社区成员 sidecar/向量编码器）从首条用户查询挪到
    # 服务启动。默认开；False 关闭 → 行为与无预热逐字节一致。
    warmup_retrieval_enabled: bool = True
    # 【社区相关性全局词表快路径】开关默认关（零回归）。ON 时对社区摘要语料（取样
    # ≤ max_docs 条，稳定顺序）惰性构建一次全局 char_wb 2-4gram 词表/IDF，每请求
    # 只 transform（不再 fit）；IDF 仍用本请求子集文档频率（贴近原语义）。超过
    # refresh_s 或社区集变化 → 允许重建。构建/使用任何异常 → WARNING + 回落现有路径。
    community_relevance_global_vocab: bool = False        # 默认 False = 现有行为，逐字节零回归
    community_relevance_global_vocab_max_docs: int = 5000  # 全局拟合取样上限（0 = 全部社区摘要）
    community_relevance_global_vocab_refresh_s: float = 3600.0  # 全局词表最长复用时间（秒）
    # 【高并发显式卸载】超载时主动跳过社区扩展，换取快速且完整的结果（帕累托改进）。
    # 实测：并发 8 时全部请求撞 6s 超时（根因每请求社区相关性 526–900ms 对 553–1509 条
    # 摘要 char-ngram 向量化 + reranker 叠加）。in-flight ≥ 阈值时跳过 _community_expansion
    # （省 ~530ms+），卸载后仍是完整融合结果（20 条）而非超时兜底 9–10 条。in-flight <
    # 阈值时行为与现状逐字节一致；enabled=false 关闭 = 与改动前逐字节一致（可回退）。
    retrieval_load_shedding_enabled: bool = True   # 高并发卸载总开关
    retrieval_load_shedding_threshold: int = 4     # in-flight ≥ 该值 → 触发卸载（<=0 关闭卸载）

    def __post_init__(self) -> None:
        # rerank_input_k 下界校验：0/负数会让 _rerank_results 取空头部分支，
        # 静默跳过重排（配置期 fail-fast 拒绝非法值）。
        if self.rerank_input_k < 1:
            raise ValueError(f"RetrievalConfig.rerank_input_k={self.rerank_input_k} 必须 >= 1")
        # 【长度分桶】桶数/最大长度下界校验：0/负数会让分桶空转或 CrossEncoder 报错。
        if self.rerank_buckets < 1:
            raise ValueError(f"RetrievalConfig.rerank_buckets={self.rerank_buckets} 必须 >= 1")
        if self.rerank_max_length < 1:
            raise ValueError(f"RetrievalConfig.rerank_max_length={self.rerank_max_length} 必须 >= 1")
        # 【并发闸门】并发度/等待超时下界校验：负值会让 Semaphore(负) / acquire(负超时)
        # 行为未定义，配置期 fail-fast 拒绝非法值（0 为合法语义：完全禁用 / 不等待）。
        if self.rerank_max_concurrency < 0:
            raise ValueError(f"RetrievalConfig.rerank_max_concurrency={self.rerank_max_concurrency} 必须 >= 0")
        if self.rerank_gate_wait_ms < 0:
            raise ValueError(f"RetrievalConfig.rerank_gate_wait_ms={self.rerank_gate_wait_ms} 必须 >= 0")
        # 【P3b】hyde_mode 枚举校验：检索路径只分 dual/replace 两分支，非法值会
        # 静默落回单路与操作者意图不符（配置期 fail-fast 拒绝非法值）。
        if self.hyde_mode not in ("dual", "replace"):
            raise ValueError(f"RetrievalConfig.hyde_mode={self.hyde_mode} 必须 ∈ {{dual, replace}}")
        # 【P0 达摩院收敛】FUSION 通道深度/去重配置校验：0/负数会让通道静默空返回、
        # 阈值越界会让去重静默失效或误杀——配置期 fail-fast 拒绝非法值。
        for name in ("fusion_vector_topk", "fusion_bm25_topk", "fusion_entity_topk"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"RetrievalConfig.{name}={value} 必须 >= 1")
        if not 0.0 < self.fusion_dedup_threshold < 1.0:
            raise ValueError(
                f"RetrievalConfig.fusion_dedup_threshold={self.fusion_dedup_threshold} "
                f"必须 ∈ (0, 1)"
            )
        if self.fusion_dedup_min_len < 1:
            raise ValueError(
                f"RetrievalConfig.fusion_dedup_min_len={self.fusion_dedup_min_len} 必须 >= 1"
            )
        # 【P3-C】rpe_rerank 阈值一致性：low > high 会让同节点同时满足两个分支
        # （逻辑矛盾），配置期 fail-fast 拒绝非法值。
        if self.rpe_rerank_low > self.rpe_rerank_high:
            raise ValueError(
                f"RetrievalConfig.rpe_rerank_low={self.rpe_rerank_low} 必须 <= "
                f"rpe_rerank_high={self.rpe_rerank_high}"
            )
        # 【社区相关性全局词表】负取样/负刷新周期会让采样空转或语义颠倒，配置期 fail-fast。
        if self.community_relevance_global_vocab_max_docs < 0:
            raise ValueError(
                f"RetrievalConfig.community_relevance_global_vocab_max_docs="
                f"{self.community_relevance_global_vocab_max_docs} 必须 >= 0"
            )
        if self.community_relevance_global_vocab_refresh_s < 0:
            raise ValueError(
                f"RetrievalConfig.community_relevance_global_vocab_refresh_s="
                f"{self.community_relevance_global_vocab_refresh_s} 必须 >= 0"
            )
        # 【高并发显式卸载】负阈值会让「in-flight >= 阈值」语义颠倒（恒触发），
        # 配置期 fail-fast 拒绝非法值（0 为合法语义：关闭卸载）。
        if self.retrieval_load_shedding_threshold < 0:
            raise ValueError(
                f"RetrievalConfig.retrieval_load_shedding_threshold="
                f"{self.retrieval_load_shedding_threshold} 必须 >= 0"
            )


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-m3"
    device: str = "auto"


@dataclass
class APIConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "WARNING"
    cors_origins: list[str] = field(default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"])
    # 【v6.34 首条冷启动】启动后台任务错峰基准延迟（秒）：就绪瞬间启动的
    # _dream_poll_loop / _embed_poll_loop / _hyperedge_sweep / _startup_user_profile
    # 与首条用户查询抢 CPU（实测首条 ~6.7s），各自在首次执行前睡
    # startup_background_stagger_s * slot 错峰。0 = 现状行为（立即执行，可回退）。
    # 【v6.35 回退】默认 0.0（关闭）：Hermes py-spy 已证伪「后台任务抢 CPU」假设，
    # 错峰生效后首条仍 ~6.87s，未验证的行为变更不应默认开启；代码与配置项保留。
    startup_background_stagger_s: float = 0.0


@dataclass
class CircuitBreakerConfig:
    failure_threshold: float = 0.5
    recovery_timeout: float = 30.0
    half_open_max_requests: int = 1
    window_size: int = 10


@dataclass
class RetryConfig:
    max_attempts: int = 3
    base_delay: float = 1.0
    backoff: float = 2.0
    max_total_timeout: float = 0.0


@dataclass
class CommunityConfig:
    template_threshold: int = 5
    jaccard_threshold: float = 0.8
    max_keywords: int = 10
    retention_enabled: bool = True
    retention_window_days: float = 30.0
    retention_min_interval_s: float = 3600.0

    def __post_init__(self) -> None:
        # 非法值回落：窗口 ≤0 → 视为禁用（不归档）；间隔 <0 → 0（每梦都允许扫描）
        if self.retention_window_days <= 0:
            self.retention_enabled = False
        if self.retention_min_interval_s < 0:
            self.retention_min_interval_s = 0.0


@dataclass
class LLMConfig:
    """LLM 客户端配置（梦境·本体·关系抽取）"""
    endpoint: str = "http://127.0.0.1:11434/v1/chat/completions"
    model: str = "llama3"
    api_key: str = ""
    timeout: float = 60.0
    max_retries: int = 3
    fallback_endpoints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """空 API key 时发出警告（防止从 Ollama 切换到云服务时静默无认证）。"""
        if not self.api_key and self.endpoint and "ollama" not in self.endpoint.lower() and "127.0.0.1" not in self.endpoint:
            import logging
            logging.getLogger(__name__).warning(
                "LLMConfig: api_key is empty but endpoint '%s' is not a local service. "
                "Set SHM_LLM__API_KEY or configure api_key in defaults.yaml.",
                self.endpoint,
            )

    def __repr__(self) -> str:
        masked = (self.api_key[:6] + "..." + self.api_key[-4:]) if len(self.api_key) > 10 else ("*****" if self.api_key else "")
        return (
            f"LLMConfig(endpoint={self.endpoint!r}, model={self.model!r}, "
            f"api_key={masked!r}, timeout={self.timeout}, "
            f"max_retries={self.max_retries}, "
            f"fallback_endpoints={self.fallback_endpoints!r})"
        )


@dataclass
class SHMClientConfig:
    """SHM 服务端点（供 MCP/CLI/SDK 客户端连接）"""
    base_url: str = "http://127.0.0.1:8000"
    timeout: float = 15.0
    mcp_http_port: int = 8222


@dataclass
class HealthConfig:
    """健康检查阈值（内存监控）"""
    memory_warning_mb: int = 6144
    memory_critical_mb: int = 8192


@dataclass
class Settings:
    """SHM v4.0 全局配置聚合。"""

    tau: TauConfig = field(default_factory=TauConfig)
    hebbian: HebbianConfig = field(default_factory=HebbianConfig)
    ssm: SSMConfig = field(default_factory=SSMConfig)
    dream: DreamConfig = field(default_factory=DreamConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    graphlite: GraphLiteConfig = field(default_factory=GraphLiteConfig)
    overgraph: OverGraphConfig = field(default_factory=OverGraphConfig)
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    api: APIConfig = field(default_factory=APIConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    community: CommunityConfig = field(default_factory=CommunityConfig)
    ontology: OntologyConfig = field(default_factory=OntologyConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    shm_client: SHMClientConfig = field(default_factory=SHMClientConfig)
    health: HealthConfig = field(default_factory=HealthConfig)
    # 【D-MEM RPE 写入门控】（v6.4.0 实验，默认关）
    write_gate: WriteGateConfig = field(default_factory=WriteGateConfig)
    # 【schema 级版本化演化】（MINDSET 能量+迟滞，默认关零回归）
    schema_versioning: SchemaVersioningConfig = field(default_factory=SchemaVersioningConfig)


def _env_override(raw: dict[str, Any], prefix: str = "SHM") -> dict[str, Any]:
    """
    用环境变量覆盖 YAML 配置值。

    环境变量格式: SHM_<SECTION>__<KEY>
    示例: SHM_TAU__TAU_DECAY_SECONDS=3600 覆盖 raw["tau"]["tau_decay_seconds"]

    支持类型推断：字符串 'true'/'false' → bool，纯数字 → int/float。
    """
    result: dict[str, Any] = dict(raw)
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(f"{prefix}_"):
            continue
        parts = env_key[len(prefix) + 1 :].lower().split("__")
        if len(parts) != 2:
            continue
        section, key = parts[0], parts[1]
        if section not in result:
            result[section] = {}
        typed_val = _coerce_value(env_val)
        result[section][key] = typed_val
    return result


def _coerce_value(raw: str) -> Any:
    """将环境变量字符串推断为适当的 Python 类型。"""
    low = raw.lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _build_settings(raw: dict[str, Any]) -> Settings:
    """从原始字典构建 Settings 实例。"""
    section_map: dict[str, type] = {
        "tau": TauConfig,
        "hebbian": HebbianConfig,
        "ssm": SSMConfig,
        "dream": DreamConfig,
        "graph": GraphConfig,
        "graphlite": GraphLiteConfig,
        "overgraph": OverGraphConfig,
        "faiss": FAISSConfig,
        "retrieval": RetrievalConfig,
        "embedding": EmbeddingConfig,
        "api": APIConfig,
        "circuit_breaker": CircuitBreakerConfig,
        "retry": RetryConfig,
        "community": CommunityConfig,
        "ontology": OntologyConfig,
        "llm": LLMConfig,
        "shm_client": SHMClientConfig,
        "defense": DefenseConfig,
        "health": HealthConfig,
    }
    kwargs: dict[str, Any] = {}
    for section, cls in section_map.items():
        section_data = raw.get(section, {})
        flds = {k: v for k, v in section_data.items()
                if k in cls.__dataclass_fields__}
        # 嵌套 dataclass 字段（如 retrieval.community_expansion）：YAML dict → 实例。
        # 用 get_type_hints 解析真实类型（settings.py 有 from __future__ import
        # annotations，field.type 是字符串，不能直接 hasattr）。
        hints = get_type_hints(cls)
        for fname, fval in flds.items():
            ftype = hints.get(fname)
            if isinstance(fval, dict) and hasattr(ftype, "__dataclass_fields__"):
                flds[fname] = ftype(**{k: v for k, v in fval.items()
                                       if k in ftype.__dataclass_fields__})
        kwargs[section] = cls(**flds)
    return Settings(**kwargs)


def load_settings(yaml_path: Optional[Path] = None) -> Settings:
    """
    加载配置：YAML 文件 + 环境变量覆盖。

    Args:
        yaml_path: YAML 文件路径（None = 使用 config/defaults.yaml）

    Returns:
        构建好的 Settings 实例
    """
    path = yaml_path or _get_defaults_path()
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    overridden = _env_override(raw)
    return _build_settings(overridden)


# 模块级单例：首次导入时自动加载
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    获取全局 Settings 单例（惰性加载）。

    首次调用时自动从 config/defaults.yaml 加载并应用环境变量覆盖。
    """
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def reload_settings(yaml_path: Optional[Path] = None) -> Settings:
    """
    强制重新加载配置（不读取缓存）。

    测试或运行时热更新时使用。
    """
    global _settings
    _settings = load_settings(yaml_path)
    return _settings
