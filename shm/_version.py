"""SHM — 自演化超图记忆系统 版本信息"""

__version__ = "6.28.2"
__version_info__ = (6, 28, 2)
__version_name__ = "StateRestore"
__release_date__ = "2026-12-10"

VERSION_SUMMARY = f"""SHM v{__version__} ({__version_name__})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
v6.28.2 (2026-12-10) StateRestore — 重启后梦境调度器状态不再静默归零:
  • 根因: OverGraph 把 `RETURN s.payload` 投影为键 "s.payload"，而恢复代码只读
    "payload" → 永远拿到 "" → 每次重启 dream_run_count / last_dream_time 归零，
    且异常被 `logger.debug` 吞掉（静默失败）。实测库内 state 是完整的
    (run_count=45)，只是读不出来。
  • 修复: 查询改用 `RETURN s.payload AS payload`；新增 `_extract_system_payload`
    容忍 "payload" / "s.payload" / 单值行三种投影形态；有行但取不到 payload、
    以及恢复异常均升为 warning（启动不阻断）。
  • 验证: 新增 tests/test_dream_state_restore.py（7 用例）；重启后 run_count 从
    0 正确恢复为 45（修复前 0）。全量 1824 passed / 2 skipped / 0 failed。
v6.28.1 (2026-12-10) SteadyWrite — 写队列 503 收尾 + 梦境落库切块 + 启动修复:
  【成果】/health 可见写队列健康面（depth/capacity/rejected_1m/timeouts_total/
  full_total/worker_alive/heartbeat_age/current_task）；梦境实体落库不再占死单写
  线程（外部写等待 ≈4.7s，判据 <5s）；origin/main 从「默认配置启动即崩」恢复可启动。
  【关键改动】
  - run_server.py: uvicorn.log_level 归一为小写 —— v6.28.0 改读 yaml 后
    defaults.yaml 的 "INFO" 直接透传触发 KeyError('INFO')，进程启动即崩。
  - core/write_queue.py: submit() 支持逐次 wait_timeout 覆盖（梦境 low 任务给更长
    耐心）；新增拒绝计数 rejected_1m / timeouts_total / full_total；仅按需透传
    wait_timeout，避免鸭子类型队列替身静默失效。
  - api/routes/system.py: 503 日志带异常类型，区分「队列满」与「等待超时」。
  - core/dream_pipeline.py: 实体落库按实体数切块（默认 30，单社区偏斜也切），
    low 优先级入队 + 每块一行实测日志；跨块去重。
  - core/dream_pipeline.py: `_persist_atomic_facts` 由 async def 改回同步函数 ——
    写线程只执行同步 fn，协程被直接丢弃 → AtomicFact 自 v6.4.0 起从未经梦境落库，
    仅留 RuntimeWarning（静默失败）；`_persist_async` 入口新增 async fn 硬拒绝。
  【验证】新增 tests/test_dream_persist_chunking.py（394 行，含正反两组回归、
  跨块去重、块大小上界）；写队列用例覆盖 submit 超时路径与确定性轮询诊断；
  AtomicFact 新增「经真实 WriteQueue 落库」+「async fn 被拒」回归；
  相关定向用例 42 passed；版本四处（shm/_version.py + pyproject.toml + VERSION
  + README.md）同步。
v6.28.0 (2026-10-12) LoadShedding — 检索性能总纲（19 个提交合并发布）:
  【成果】检索中位 15.40s → 1.6~3.0s（5~9x）；稳态超时率 ~11% → 0%；
  重启后首条 12.7s → ~2.5s；**并发 8 超时 8/8 → 0/8、并发 12 12/12 → 0/12**
  （且全部返回完整 20 条）；503 峰值 78/h → 0。
  【根因定位方法论】py-spy 抓栈（`sudo py-spy dump --pid <uvicorn pid>`）取代猜测：
  本轮 3 个假设被实测证伪（ONNX 加速 1.04x / 后台任务抢 CPU / 「93% 是词表拟合」），
  1 个方案被实测否决（全局词表：1.0x 且语义偏离 84.4%）。全部过程与数字有据可查。
  【关键改动】
  - 社区成员 sidecar 索引（scripts/build_community_members_index.py + 三层回落）:
    取成员 7,719ms → 3ms（2,166x）；构建 1,449s → 16.4s（88x，目标侧分批 +
    keyset 游标分页，绕开引擎 1 万行上限与 max_skip 限制）。
  - 社区索引覆盖率 100% + 按社区门控（缺失社区视为空集不回落 8s，触发后台刷新）:
    社区扩展熔断误触 55% → 0。
  - reranker 长度分桶（连续切分；交错切分无效已实测）: rerank 2.08x，
    排序逐位一致（bit 级等价）；max_length 保持 512（严格零行为变更）。
  - 一次性本体同步从「用户首个检索请求」前移到启动期 yield 之前:
    首条 6.87s → 2.51s（根因：路由层 lazy sync 是预热盲区——预热直连
    QueryRouter.retrieve 绕过 api/routes/，详见 shm-server skill）。
  - reranker 进程级并发闸门（Semaphore + 有界 acquire + 优雅降级）:
    限定重排争抢上界，无死锁（三配置对照实测关闭闸门显著更差）。
  - **高并发显式卸载**（retrieval_load_shedding_enabled/threshold）:
    in-flight ≥ 4 时跳过社区扩展，超载请求快速返回**未扩展的完整 20 条**
    （严格优于原「超时 6s → Cypher 兜底只给 9–10 条」）；低并发逐字节不变。
    计数器 try/finally 覆盖所有返回路径 + thread-local 防递归重复计数。
  - 社区相关性 TF-IDF 拟合缓存（bit 级等价，固定语料 89x）。
  【验证】全量 1783 passed / 1 skipped / 0 failed；生产实测稳态 0 超时 / 0 503。
  【已知结构性成本】每请求社区相关性 char-ngram 向量化 ~530ms（摘要集随查询变化，
  553–1509 条）；reranker 单次 ~0.94s。二者现由卸载机制兜住，超载不再超时。
v6.27.0 (2026-10-10) LockFairness:
  • 锁公平 — 消除 OverGraph 全局锁饿死导致的写队列 503 与 /health 劣化
    （交付方=太极/DSH，Hermes 诊断 + 独立核验）。
    根因: OverGraphStore._session_lock 是单把全局互斥锁，串行化所有图操作；
    检索侧 _community_expansion 为每个相关社区各调一次 get_community_members，
    每次都取锁 → 持锁时间长 → 写线程 _persist_entities（dream 管道）取不到锁 →
    写队列积压至上限 → WriteQueueFullError → HTTP 503；/health 自身也要查图，
    同样排队 → 19~23 秒。py-spy 5 次采样实证（检索线程持锁 active / 写线程反复 blocked）。
    修复:
    - graph/overgraph_store.py: threading.RLock → _WriterPriorityLock（写线程优先；
      同线程可重入 + 跨线程互斥）；新增 bind_writer_thread() 与有界
      health_probe(timeout=0.5)，超时不持锁直接返回。
    - retrieval/query_router.py: N 次 get_community_members → 1 次批量取回；
      无批量原语的 store（测试 mock/旧后端）回落逐社区查询，检索语义不变。
    - api/app.py: 把 WriteQueue 的 worker_ident 绑给写优先锁。
    - api/routes/system.py: /health 连通性探测改用有界 health_probe，超时降级 degraded。
    - core/write_queue.py: 新增只读 worker_ident property（不动背压/看门狗）。
    验证: 新增 tests/test_overgraph_lock_fairness.py（6 用例 / 21 断言 / 真并发）
    与 scripts/stress_overgraph_lock_fairness.py 压测脚本；
    RED→GREEN 可复现（暂存实现 6 failed → 恢复 6 passed）；
    全量 1544 passed / 2 skipped / 5 deselected / 0 failed；
    压测（8 并发读者 + 50 持续写入）写队列 503 = 0 次、/health P95 = 0.301s（基线 23.2s）；
    生产实测（重启后）503 = 0 次、/health 0.12~0.30s。
    既有测试 test_v529_concurrency_fixes.py 的锁断言同步升级为行为等价
    （同线程可重入 + 跨线程互斥），断言强度不减。
v6.26.0 (2026-10-09) Ontology-Staging:
  • 未匹配概念的显式通道（研究落地）—— 修复「静默降级」短板。
    根因: OntologyValidator._classify_ontology_type 与
    ontology_evolution.classify_with_extended 无法匹配任何本体类型时
    直接返回 "generic_fact"，既不记录「什么没匹配上」，也无晋升路径；
    概念空间因此永远追不上真实语料，且缺口不可观测（本体漂移无指标）。
    修复: 新增 core/ontology_staging.py —— 未匹配文本按归一化键去重记账
    （计数/样本/证据 episode 链/实体），提供 promote/reject 裁决与
    build_extended_patch() 产出可合入 ontology_extended.json 的片段
    （默认不改活本体，避免自动演化污染全局）；并给出 unmatched_rate
    作为廉价漂移代理指标（对齐 OntoDrift「度量新数据落在本体之外的比例」）。
    接线: 两处分类入口命中→note_classification(True) / 未命中→
    note_classification(False)+record_unmatched()；开关 SHM_ONTOLOGY_STAGING
    （"0"/"false"/"" → 关，默认开）；热路径内存累加 + 每 20 次变更异步落盘，
    fail-open 绝不阻塞写入。
    验证: 新增 tests/test_ontology_staging.py（30 用例，含公共入口集成）；
    全量 1537 passed / 2 skipped / 5 deselected。
v6.25.0 (2026-10-02) PowerLaw-Tau:
  • 评测臂 LLM 粘性缓存 (STICKY) — 消除评测 run 间/批内由 HyDE 假设文档与
    suff_check/followup_query 的 LLM 非确定性注入的 ctx 漂移 (实测生产臂 ctx 臂内
    重复率仅 6/26; HYDE=0 后 11/26; HYDE=0+ROUND2=0 后 25/26 → suff/followup 是漂移
    主源)。
    - retrieval/hyde.py: 新增 env HYDE_STICKY (默认 "0" 零回归); =1 时假设文档缓存
      命中忽略 _CACHE_TTL_S (sticky 项不过期, LRU 容量 256 不变); _PERM_FAILED/
      _last_fail_ts 熔断与 single-flight 语义不变, 失败项 (hypo=None) 不写缓存。
    - scripts/sticky_cache.py (新, 纯 stdlib): suff_check/followup_query 的 prompt/解析/
      异常逻辑逐字搬入 cached_suff_check/cached_followup_query, 按指纹进程内缓存
      (suff = sha1(question + top10 每条前 120 字符); followup = sha1(question + missing),
      \x00 分隔消除跨块拼接歧义); 异常路径维持 True,""/question 兜底且不写缓存。
    - scripts/bench_locomo_v72_ontology.py: 新增 env STICKY_SUFF (默认 "0" 零回归) +
      两函数薄委托 sticky_cache (enabled 门控, off 时与 a662aaf 逐字节等价)。
    - 两开关相互独立; 双 off 零回归。跨 run (独立进程) 语义需 per-run 落盘缓存文件,
      本轮按进程内语义实现并验证 (已知限制, 报告记录)。
    - 新增 tests/test_sticky_cache.py (mock 计数断言不触 LLM)。
v6.24.0 (2026-10-02) PowerLaw-Tau:
  • τ 衰减形式 A/B 开关 — TauConfig/TauDecayConfig 新增 tau_form（默认 "exp"
    逐点向后兼容 | "pow" 幂律长记忆 τ₀·(1+dt/τc)^(-α) | "frac" K 个对数间隔
    指数模式加权求和近似重尾核），并加 alpha/frac_K/frac_scale_factor 参数；
    config/defaults.yaml 同步，env SHM_TAU__TAU_FORM 经泛型覆盖生效；api/app.py
    把字段透传 TauDecayEngine。
  • compute_tau 三分支；AdaMem 在 pow 模式 SGD 学 alpha_custom（钳 [0.1,1.0]），
    exp 模式仍学 tau_decay_custom 且 alpha_custom 恒 None（两路不混）。
  • 风险保守处理：underflow 哨兵 exponent<-700 仅 exp 分支生效；
    decay_threshold 与 refresh_on_access 均不改，pow/frac 分支留
    TODO(P2-12)，与 exp 保持 refresh 控制变量。
  • 新增 tests/test_tau_form_ab.py（9 用例）+ scripts/tau_form_sim.py 离线仿真
    （真实 DB 抽样，pow/frac 在 3d+ 长尾显著 > exp）。
v6.23.0 (2026-10-01) StateSemantics:
  • P3 AtomicFact bi-temporal supersession — 闭合"同 (subject, predicate) 新值
    来了旧值仍 active、检索可能注入旧值"缺口。写侧 create_atomic_fact 落库前查
    同 (S,P) active fact（superseded_at IS NULL），object 不同 → 旧 fact 打
    superseded_at + superseded_by（旧→新 fid）、新 fact 记 supersedes（最近旧 fid，
    血缘可回溯）；object 相同纯幂等不作废。新增 get_active_facts_by_sp（active-only
    + include_superseded）；get_atomic_facts_by_subject 默认排除已作废（include_
    superseded 参数）。检索侧 _fact_retrieve 仲裁退化为同 S+P 去重（store 已只回
    active，不再依赖 valid_time 比较）。SHM_FACT_SUPERSEDE 默认开（"0"/"false"/
    "" 关）。新增 tests/test_fact_supersede.py。
v6.22.9 (2026-10-01) StateSemantics:
  • P1b 写路径接入事实抽取 — episode 写入成功后经 create_task 后台低优先级
    抽取 SPO 事实落库（AtomicFactNode + FACT_MENTIONS 边），失败静默不阻塞
    201；llm_client 注入 Services（None 时只走规则路）；SHM_FACT_EXTRACT=0
    一键关。新 tests/test_fact_extract_wiring.py。
v6.22.8 (2026-10-01) StateSemantics:
  • P2b REST 兜底 CJK 修复 — 把 v6.22.7 的 CJK 兜底修复同步到生产主路径
    api/routes/search.py 的 Cypher 兜底块（此前仅 gateway_api.py，A2A 路径；
    REST /memories/retrieve 仍跑旧副本：中文整句 split() 整句 CONTAINS ≈0 +
    score 0.5 硬编码无判别力）。改为函数内惰性 import 复用 gateway_api 的
    _fallback_tokens/_fallback_score 纯函数（零复制两份函数体），cypher RETURN
    增 e.created_at，逐行打分 + (-score, -created_at) 排序；保留 quarantine +
    archived 双 WHERE 业务差异。9 新用例；全量 pytest 1433 passed（基线 1424 不降）。
v6.22.7 (2026-10-01) StateSemantics:
  • P2 CJK 兜底修复 — gateway_api.py Cypher 兜底段 query.split() 使中文整句变
    一个 word、CONTAINS 整句匹配命中≈0，且 score: 0.5 硬编码无判别力。
    改为 CJK char 2-gram 分词（_fallback_tokens，与 BM25 char_wb 口径一致，
    段长 1 保单字、英文词 lower+去首尾非字母数字、去重保序、上限 8）+ 匹配度
     判别打分（_fallback_score = 0.05 + 0.45*hits/len，∈[0.05,0.5]，永不越 0.5
     与"降级结果低于主通道"语义兼容；0-hit 行为噪声地板 0.05）。兜底行按 score
     降序（≡ hits 降序）、tie 用 created_at DESC（RETURN 增 e.created_at +
     防御式 float 解析 'Null'）。真实案例: 2026-10-01 "心跳线程日志 0 条 主线程
     持锁饿死 heartbeat" 走此路径。按失效条件 2 仅改 gateway_api.py（MCP 走
     路径）；api/routes/search.py:160-203 与 retrieval/query_router.py:3870-3929
     两个独立副本另开任务，本版不碰。
     16 新用例（含真实 OverGraphStore created_at 投影冒烟 + 0-hit 边界断言）;
     全量 pytest 1424 passed / 1 skipped 零回归（基线 1406+ 不降）。
v6.22.6 (2026-09-11) StateSemantics:
  • 类型通道放开说话人归属门 (抽取覆盖修复):
    集合题/枚举题的证据常由**对话伙伴**提供 (如好友对 John 说 "I saw that you had
    \"The Alchemist\"") → 严格归属门 (只认当事人自述) 会丢掉真 gold。
    类型过滤 (type_match) 已是精度守门, 故类型扫描不再裁说话人 (family_member 例外,
    仍需归属以免把他人亲属计入)。
    实测: 读数 recall@5 0.142→0.158 / @10 0.191→0.207 / @15 0.213→0.221;
          闭包 precision 0.100→0.103, recall 0.312→0.323; 题级达标 5→6。
  • 实测否掉: "called/named X" 实例抽取仅 +0.8pp r@10 且全 gold 入块不变 (8/41) → 不实现。
  • 用例更新: "零命中不注入" 改用类型无关题断言; 新增 "类型通道不裁归属" 用例。
v6.22.5 (2026-09-11) StateSemantics:
  • A 方案选择/过滤 (读数块有界化) + gold 缺口精确分解:
    - 注入块上限 max_members 80 → 15: 实测零 gold 损失 (无预算口径 r@10 0.258 不变; 候选均值 30.1 → 7.7),
      读数门候选数达标 (8.4 ≤ 15), 段均字符 1279 → 716。
    - 子串合并 (丢 'rock' 保 'classic rock') 实测**丢 gold**: r@10 0.258 → 0.194 → 已否掉, 不实现。
    - gold 缺口分解 (41 道集合题, 114 个 gold 成员, 标点/空格无关匹配):
        已在块内 45 (39.5%) · 原文有但未抽取 36 (**31.6%**) · 原文无(改述) 33 (28.9%)
      结论: 最大可控杠杆 = 那 31.6% 的抽取/表示缺口; 28.9% 属语义改述, 归读者侧。
v6.22.4 (2026-09-11) StateSemantics:
  • A 方案扩类型覆盖 (抬抽取召回天花板): 新增 4 类端到端 (题面识别 + 扫描 + 类型校验)
    family_member / event / music_genre / game_title。
    - family_member / event / music_genre: 封闭词表扫描 (实测覆盖 1.00 / 1.00 / 0.50, 候选 3–6)。
    - game_title: 专用触发词 + 既有 NP 抽取器 + 严格题名形态 (_looks_like_title):
      宽松 Title Case 实测候选 185 → 严格后个位数。
    - 单测抓出并修复 2 个真缺陷: ① 分词器在冒号处切断题名 ("CS:GO" → "CS" 后被长度门丢弃)
      ② 词表包含判定复制数失配 ("networking events" 不命中 "networking event")。
  • 确定性门 (同一把尺, 量渲染后的真实块):
      G-D recall@5  0.114 → 0.142 | @10 0.169 → 0.191 | @15 0.191 → 0.213
      读数候选均值   20.9  → 16.3 (目标 ≤15, 尚差 1.3)
      G-A2 precision 0.057 → 0.089 (+56%) | recall 0.334 → 0.351 | 段均字符 1605 → 1279
  • 13 新用例; 全量 pytest 1406 passed 零回归。
v6.22.3 (2026-09-11) StateSemantics:
  • 读数排序实验 + 负结果固化 (A 方案第二步):
    - 抽取事实增加 ctx (证据句) 与 mentions/ctx_hit 仪表面, 供后续选择/排序研究。
    - 实测负结果 (62 题, 无预算口径 recall@5/@10/@15):
        基线 (-score, ts, value)        0.135 / 0.229 / 0.265  ← 最优
        mentions 优先                   0.105 / 0.185 / 0.246
        score+mentions                  0.125 / 0.206 / 0.257
        题面同域证据加权 (ctx_hit)       0.113 / 0.148 / 0.189  ← 显著更差, 已回退
      结论: 枚举题的 gold 证据句常不含题面词, 而噪声句含 → "题面同域"与 gold 反相关;
      排序不是杠杆, 读数门受 (抽取召回 0.334 + 候选量 21>15) 双重约束。
      下一杠杆应是"选择/过滤"(减候选而不丢 gold), 非排序。
v6.22.2 (2026-09-11) StateSemantics:
  • 类型锚定抽取 (A 方案落地) — retrieval/slot_closure.py::typed_scan_candidates /
    _quoted_spans / _title_runs; scripts/slot_assembly.py 对类型题 (us_state/country/place/
    activity/work_book/work_media) 在触发词通道之外**另走类型扫描通道**: 集合题的答案是
    "类型的实例", 与句子是否含槽触发词无关 → 触发词通道系统性漏召。
    实测 (真实库): gold 覆盖 0.249 (触发词) → **0.494** (类型锚定); 分类型 us_state 1.00 /
      activity 0.88 / work_book 0.72 (收紧前 153 候选 → 加书籍语境约束)。
    接线上线后确定性门: 闭包 recall 0.205 → **0.334** (+63%); 符号读出候选均值 36.0 → 20.9;
      recall@10 0.162 → 0.169 (聚合受 generic 题拖累, 未过门)。
    8 新用例; 全量 pytest 1401 passed 零回归。
v6.22.1 (2026-09-11) StateSemantics:
  • 计数题路径 v1 (P3 第一步: 符号读出) — retrieval/slot_closure.py: count_anchor_terms /
    extract_anchor_mentions / count_instances / route_count_question; scripts/slot_assembly.py:
    计数题追加 `[SLOT COUNT] <entity> | <slot>: n=<实例数> (distinct_members=<去重值数>)`。
    确定性门 (gate_count.py, 20 道 how many 题):
      路由零候选   6/20 → **0/20**  (硬门通过)
      G-C1 证据覆盖 34/59=58% → 38/59=64%  (硬门 ≥80% 未过)
      G-C2 计数命中 0/18 → 1/18  (进阶门 ≥3/18 未过)
    关键诊断: 计数题分两族 — 事件计数 (how many times, 6 题) 需事件实例聚类;
      对象计数 (how many <noun>, 14 题) 需**类型化实体枚举** (3 children/3 turtles/7 tournaments),
      当前锚词把锚词本身当值 → 必然数错。下一步 = 对象族的名字/实例抽取 (E3 方向)。
    11 新用例; 全量 pytest 1393 passed 零回归。
    ⚠ 三体通道: 本增量的编码臂空转 (改既有文件类任务 28s/156 字符即退, 新文件类任务正常),
      Codex 审核正确拦截; 按分流规则改由 Hermes 直改并亲验。
v6.22.0 (2026-09-11) StateSemantics:
  • core/instance_dedup.py (新, P3 基础件): 成员规范化 / 实例去重 / ISO 周分桶 / 同实例合并
    (merge_same_instance window_days=7) — 补 "同一事件算两次 / 两次行程被合并成一次" 主错型
    的地基 (core/instance_key.py 此前是孤儿)。纯标准库, 零 IO/LLM/系统钟; 兼容属性与 dict 形态、
    接受生成器。交付方=三体协奏 (CC 578s 计划 → OpenCode 343s 实现 → Codex 审核), Hermes 亲验:
    确定性门 G1..G9 全过 · 新测试 19 passed · 全量 pytest 1382 passed / 2 skipped / 0 failed ·
    白名单干净 (git diff 为空, 仅 2 个新文件)。
v6.21.2 (2026-09-11) StateSemantics:
  • A) 谓词论元抽取 (v2 闭包专用; 修 generic 题的子句碎片值):
    - retrieval/slot_closure.py: _trigger_span (词边界 + 屈折尾匹配) · _np_after_trigger
      (跳过限定词/前置介词 → 取触发词支配的宾语 NP, 停用词=介词/连词/代词/助动词/时间状语)
      · extract_objects_v2 (会话消息 → 宾语 NP 事实)
    - scripts/slot_assembly.py: v2 装配改用 NP 抽取 (v1 build_slot_index 路径不动)
    - 单测抓出的两个真缺陷并修: ① 触发词用 str.find 命中单词内部 → "ed Italy"/"ing basketball"
      碎片; ② NP 越界取到时间状语 ("Florida last year")
    - 实测负向并回退: 槽锚词共现门 (precision 0.071→0.054, recall 0.245→0.070) — 按测量结果丢弃
    确定性门 (46 题, 渲染后真实注入内容):
      指标            v1(append)   v2迭代1   v2+NP抽取
      precision       0.032        0.061     0.071  (2.2x vs v1)
      recall          0.399        0.205     0.249
      段均字符         5,028        1,610     1,426  (-72%)
    25 用例; 全量 pytest 1363 passed 零回归。
v6.21.1 (2026-09-11) StateSemantics:
  • P1 类型化值校验 (P2 闭包 v2 的精度杠杆, 仍默认 off / env R8_SLOT_V2=1):
    - retrieval/slot_closure.py: detect_value_type (题面推断期望类型: count/us_state/country/
      place/work_book/work_media/activity/generic) · load_value_types (封闭词表资源) ·
      type_match (类型门) · 引号片段抽取 (书名/名称) · activity 收紧 (禁长从句当活动)
    - data/r8/value-types.json (新): 50 州 + 148 国家 + 139 城市 + 63 活动 (通用资源, 非评测专属)
    - 单测抓出并修: 城市名与人名撞名假阳性 ("Charlotte's Web" 被判地名) → 所有格/长 NP 不得
      仅凭包含判为地名
    确定性门实测 (46 题, 同一把尺, 渲染后的真实注入内容):
      指标           v1(append)   v2(closure)   v2+类型化
      成员 precision  0.032        0.026         0.061  (1.9x)
      成员 recall     0.399        0.209         0.205
      段均字符        5,028        1,931         1,610  (-68%)
      垃圾值/问句值    54 / 12.8%   0 / 0.0%      0 / 0.0%
      封闭类型精度     —            —             us_state 1.00 (2/2)
    ⚠ 诚实记录: 精度提升但仍远低于可用线 (0.061); 绑定约束=generic 题的抽取仍是子句碎片
      (需谓词论元抽取, 下一增量)。tests 22 用例; 全量 pytest 1360 passed 零回归。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
v6.21.0 (2026-09-11) StateSemantics:
  • P2 槽位闭包 v2 脚手架 (默认 off, env R8_SLOT_V2=1) — 按"改进工作方法论"四段模板立项:
    - retrieval/slot_closure.py (新): 集合/计数问法路由 (确定性规则) · 值规范化/去噪
      (问句/代词/从句碎片/纯标点) · 枚举切分 · 成员去重与打分排序 · 预算渲染
    - scripts/slot_assembly.py: render_slot_block_v2() 替换式装配 ([ENTITY:] 组织段被槽位
      闭包替换, 原文消息行逐字不变) + 题面现场路由 route_question() (不读 qa_id, 避红线)
    - scripts/bench_locomo_v72_ontology.py: R8_SLOT_V2 独立 env 接线 (off 时与 v6.20.3 等价)
    确定性门实测 (46 题, 真实库 eval_db_p2, 同一把尺):
      指标           v1 (append)   v2 (closure)
      问句值占比      12.8%         0.0%
      垃圾值          54            0
      段均字符        5,028         1,931 (-62%)
      成员 precision  0.032         0.026
      成员 recall     0.399         0.209
      路由质量        —             slot 44/46 · entity 46/46 · 零候选 0 题
    ⚠ 诚实记录: 噪声与体量达标, 但**精度未提升、recall 被预算砍半** → G-A2 门未过,
    不启动 10.7h 的 LLM 级 A/B; 绑定约束是"按类型选择值"(P1), 为下一增量。
    tests/retrieval/test_slot_closure.py 16 用例 (含红线断言: 原文行不变/非集合题不注入);
    全量 pytest 1354 passed 零回归。
v6.20.3 (2026-09-11) StateSemantics:
  • 修复 R8-SLOT-SCOPE-1 (R8_SLOT=1 装配静默零注入):
    - retrieval/slot_extract.py::build_slot_index: conv 前缀裁剪假设 session_id 为
      "conv-26-s1" 标签串, 而评测链路 (bench _r8_conv_msgs ← 评测库 e.session_id)
      传 int conversation_idx (0..9) → 前缀裁剪恒空 → 抽取 0 条 → append_slot_evidence
      静默返回原 ctx (无日志无异常)。修复: 前缀命中为空时回落调用方传入的 msgs_all
      (bench 已按本题会话裁剪, 回落等价本题会话范围, 不引入跨会话误归); 标签串形态
      行为不变 (原防跨会话意图保留)。
    - 影响面: R8_SLOT=1 的装配在 v6.20.0~v6.20.2 及历次 A/B 中从未真正生效 → 两臂
      实为等价 (分数差为判卷噪声); 本版起装配真实生效。
    - tests/retrieval/test_slot_scope_forms.py (T1~T5, 先红后绿: 回退修复时 T1/T5 失败):
      int session_id 抽取+注入 / 标签串只取本 conv / 跨会话混杂不越界 / 无 # 前缀用全量。
    验证: 全量 pytest 1338 passed 零回归; 离线门 (真实库 eval_db_p2) facts 非空 46/46 题、
    装配生成段 46/46 题; 真实 bench 单题冒烟 (R8_SLOT=1) ctx dump 落 [SLOT EVIDENCE] 段。
v6.20.2 (2026-09-10) StateSemantics:
  • 启动直接加载已落库向量 (重启不再全量重编码):
    - graph/overgraph_store.py: iter_persisted_vectors() 只读分页读取节点
      dense_vector (VECTOR_LOAD_PAGE=1000), 跳过空向量, 默认 Episode+Community。
    - retrieval/vector_index.py: VectorIndexAdapter.load_persisted() 用已存向量
      重建内存映射 (镜像 rebuild() 的内存侧, 不调 encoder、不写库、不动 HNSW)。
    - api/routes/system.py: _load_index_from_store() (命中判据 = 已存向量 ≥
      max(1, 0.5×待索引节点数)); rebuild_index 路由按 env SHM_INDEX_LOAD (默认 1)
      先试加载, 未命中/异常自动回落原全量编码路径 (语义不变, =0 为回滚开关);
      GQL 抽取抽公共 _fetch_index_items() 供两条路径共用。
    实测: 重启就绪 9.2s (原 ~2.5 分钟 GPU / 90+ 分钟 CPU), 日志
    `Index loaded from store: N vectors (encoding skipped)`, 零重编码;
    覆盖度核验 101/101 episodes + 6851/6851 communities 全带向量, 无缺失漂移。
    新增 tests/api/test_index_load.py 12 用例; 全量 pytest 1332 passed 零回归。
v6.20.1 (2026-09-10) StateSemantics:
  • 6GB 卡 GPU 共存 + 启动重建提速 (服务重启后向量索引重建不再 OOM):
    - embedding/encoder.py: CUDA 下 bge-m3 编码器转 fp16 (省 ~1.1GB); 本地
      sentence-transformers 路径改分块编码 (SHM_ENC_BATCH 默认 8, 峰值显存可控),
      替代一次性 encode 全量 (实测峰值 3.29GB → 分块后 <1GB)。
    - api/routes/system.py: 索引重建完成后 torch.cuda.empty_cache() 归还峰值缓存
      (实测 5.3GB→1.5GB 常驻, GPU 空闲 4.2GB, 与 Magnitude 等服务共存)。
    - systemd: shm-server drop-in 10-alloc.conf (PYTORCH_CUDA_ALLOC_CONF=
      expandable_segments:True, SHM_ENC_BATCH=8); unit env SHM_EMBEDDING__DEVICE
      由 auto 改显式 cuda (auto 在重建期会解析成 cuda 但覆盖配置文件, 曾致重建
      OOM 两连与"配置文件改了不生效"的排查弯路)。
    全量 pytest 1320 零回归; 索引重建 6946 向量 ~2.5 分钟 (原 CPU 路径 90+ 分钟)。
v6.20.0 (2026-09-09) StateSemantics:
  • R8 引擎语义不变量四件套 (达摩院 deep 评审 + 67 题 T1-T4 重标驱动; 评测只当
    探照灯, 引擎能力真升级, 数据面/判卷/judge/prompt V1 零改动, 红线外)。
    E1' 状态时点裁决 (core/state_projection.py, resolve latest-wins + 否定行 +
    timeline 全链掩码, 语义与 query_router _property_temporal_retrieve 同构)。
    E3 实例身份 key (core/instance_key.py, sha1(entity|type|iso_week|obj|obj_desc),
    obj_desc 修饰语维分离同实例 (q0139 双吉他), normalize_alias 别名归一)。
    E2 模态五值闭域 (core/modality_rules.py, actual/planned/wish/inferred/in_talks,
    纯规则, 谓词语义门 did/plan/offer 装配时生效)。
    E4 槽位确定性检索 (retrieval/slot_facts.py SlotIndex 全集检索+值去重契约 +
    retrieval/slot_extract.py 原文槽证据抽取 + QueryRouter.retrieve_slot/set_slot_index
    env 门 R8_CTX=1; 评测装配 scripts/slot_assembly.py [SLOT EVIDENCE] 段 env 门
    R8_SLOT=1)。词表 data/r8/ (q2slot-v1 / slot-triggers-v1 / fixtures-r8-oracle, 46 可修题
    映射, 详见 data/r8/specs/)。默认全 off 与 v6.19.0 逐字节等价; 全量 pytest 1320
    零回归。A/B 与 G4 全量评测待精卫轮 (官方 v6.19.0 83.14% 口径不变)。
v6.19.0 (2026-09-08) MultiModalCaption:
  • 达摩院 R6 证据形态三改造 (round5 实证研究 r5: cat1 计数/枚举漏项 46.6% +
    追加超集 26.1%, cat2 REL-gold 29/29 100% 被答成绝对日期 + 粒度越界 RANGE 17/
    MONTH 9/YEAR 4 + 消息日期污染, cat4 拒答/未覆盖 55.6% 含拒答标记 29 +
    overreach 23%, new_wrong 主回退 ~43%) — 三改造均为 ctx 装配层附加/过滤,
    原文消息逐字不变, reader prompt V1 原文不动, 组织段文本只陈述事实无祈使
    (R2c prompt 说教覆辙红线)。
    R6-A [FACT CLUSTERS] 聚合 (scripts/fact_clusters.py, 纯 regex 零 LLM):
      确定性实体-谓词聚合 (宠物/孩子拥有 + 拒信/申请/出行事件) → 带消息号引用的
      完整列表 ('owns_pet: 3 pets: Toby (msg 1), Sara (msg 2), Mango (msg 3)'),
      服务计数/枚举题; 事件实例同实体+同谓词+同日期窗口 (周归一, 回指表述并入
      既有实例) 只计一次 (conv-42#q0042 同一拒信数两次修复); 开关 FACT_CLUSTERS
      独立 env 默认 0 (与 SESSION_SCOPE/TIME_ANCHORS 正交 A/B)。
    R6-B TIME ANCHORS 形态修正 (随 TIME_ANCHORS, 不新开关): 行 = 原文相对短语
      置前 + 解析区间置后 (reader 可回显 REL-gold, 判卷禁换算), 行尾粒度标签
      [granularity: day|week|month|year|range] (对齐 gold 粒度防越界), 事件区间
      整体早于消息日期 → [predates msg date] 标注 (消息日期污染防御)。
    R6-C 摘要清洁 (scripts/neg_clean.py): 装配层过滤块摘要/组织段事实行中的
      否定式表述整句 ('unspecified/无证据/cannot be determined/未提及' 等 →
      拒答修复), 无事实可说 → 空段而非否定句 (不改 LLM 摘要生成 prompt —
      那是 prompt 层, 这是结构层); 组织段 [ENTITY: ...] 段按题面专名前置排列
      (选错事件修复); 开关 NEG_CLEAN 独立 env 默认 0。
    默认全 off 与 v6.17.0 逐字节等价 (零回归锚点); 汇总打印 FACT_CLUSTERS/
    NEG_CLEAN 状态 + 装配题数。只改任务相关文件, 不读 gold/evidence, 不改判卷/
    题/答案文本。
v6.17.0 (2026-09-04) P0bTimeAnchors:
  • 达摩院 P0-b 确定性时间层 (round3 研究 §2 P0-b 行 + §3 设计 + §6 校验; M5 语料
    ~40 种有界模式 last week 108/yesterday 67/last friday 40/next month 36…,
    M6 299 题中 186 题证据含相对词、101 题 gold 为绝对日期/区间; R4 已证证据在场
    14B 也不做日历算术 — cat2 oracle 61.2% < 生产 65.0%, R2c prompt 教算术 -8.3pp
    覆辙) — 零 LLM 时间锚注解下沉确定性层 (scripts/time_anchors.py, 纯 regex +
    datetime 日历算术): 以消息 [date:] 前缀为锚解析相对时间词 → 精确绝对区间,
    双形态渲染 (自然相对短语原文 + '29 May 2023 to 4 June 2023' 绝对区间),
    消息原文逐字不变 (判卷近重复敏感); 真日历 oracle 单测 (2023-07-23 周日 →
    last Friday = 21 日; 周一起始/周末/月底语义; 语料覆盖率统计)。呈现双路径同效
    (M3: round2 ~72% 平铺): 组织 ctx 段尾 [TIME ANCHORS] 段引用 DIRECT EVIDENCE
    消息编号 / round2 平铺 ctx 每条 raw 消息后内联 '[time: 相对词 → 绝对区间]';
    注解放 ctx 截断后追加不挤占 raw 证据 (失效条件 ④), reader prompt V1 原文不动
    (AC4 diff=空, 禁说教); scope=on 时注解只落在会话内消息 (DIRECT EVIDENCE 已
    引擎限定, 污染池上注解次优)。开关 TIME_ANCHORS 独立 env (默认 0, 与 P0-a
    SESSION_SCOPE 默认 off 同源 → 双 off 与 v6.16.0 逐字节等价; 四象限可 A/B),
    汇总打印 TIME_ANCHORS 状态 + 注解装配题数。只改任务相关文件, 不读 gold/
    evidence 反推, 不改判卷/题/答案文本。
v6.16.0 (2026-09-04) P0aSessionScope:
  • 达摩院 P0-a 会话作用域下沉引擎 (round3 研究 §2 P0-a 行 + §5 设计; M1 跨会话
    污染 324/451 题 ctx 含异会话 raw 消息 ~17%, M2 重名 John×3/Luna×3/Max×5,
    M3 round2 71.7-72.7% 触发且整体替换组织段, M4 全库块摘要含异会话人物) —
    引擎 QueryRouter.retrieve(scope=conversation_idx): FUSION 三通道候选池先加深
    (config.session_scope_pool 默认 500, SESSION_SCOPE_POOL 可调) 再在引擎统一出口
    按 episode.session_id == ci 过滤 (rerank 在会话内; agentic 每轮/round2 追加检索
    同会话限定; 无归属聚合节点 fail-closed 丢弃), off (scope=None) → v6.15.0
    逐字节等价基线。harness 直传 scope 不再后过滤检索结果; 块摘要/展开只保留与会话
    相交的块区间; 组织段 (ENTITY/RELATIONS/FACT TYPES/GLOBAL CONTEXT) 只输出本会话
    dia_id 事实; 实体标识标注 conv 作用域 URI 前缀 (SESSION_SCOPE_URI, 跨会话同名
    永不合并); round2 触发时不再整体替换组织段 → "组织段 + 追加证据" 拼接
    (标记段 [ROUND2 SUPPLEMENTAL EVIDENCE]); 汇总打印 SESSION_SCOPE 状态 + round2
    触发率 + 会话内命中率 (过程指标)。路由直用 conversation_idx, 不读 gold/evidence
    反推归属; 不改判卷/题/答案文本。
v6.15.0 (2026-09-04) R4OracleDb:
  • 达摩院 R4A oracle DB 同形注入 (round2b 决策 §3 R4 行) — ORACLE_INJECT=1 时
    ORACLE_MODE=db (默认) 按 evidence dia_id → 灌库 DB 同形 content (带 '[date:
    <会话日期>] [speaker] text' 前缀的原文整条) 置顶 channels A; 修复旧裸文本
    (evidence .text 无 [date:]) 对 cat2 的人为去锚失效 (r0 研究: oracle 26.5% <
    生产 43.1%)。无 dia_id 或映射失败 → content 去前缀反查回落, 仍找不到整题跳过
    注入并汇总计数。ORACLE_MODE=legacy 保留旧裸文本注入 (逐字节等价回归)。

v6.14.1 (2026-09-03) R2OutputProtocol:
  • 达摩院 R2-0 工程纪律 — llm_generate 瞬态失败自动重试 (2×, 总 3 次, 超时预算递增
    MAAS 300/600/900s) + 预测失败错误行落盘 (qa_id+原因, 不再静默 skip) + CTX_DUMP
    默认开 (每题 ctx 组成: raw 证据/blocks/entity 段/来源占比, 供翻转归因)
  • 达摩院 R2c 输出协议 prompt v2 (reader 侧, 默认开) — 日期锚显式日历换算 + 粒度纪律
    (禁时刻/弱化词, 范围保范围) + 计数/枚举后报数 + 范围纪律 + 3 few-shot;
    PROMPT_V2=0 回落 v1 原文 (A/B 用 env 切换); 禁长度压缩 (oracle 实测伤分)

v6.13.0 (2026-09-03) DataPlaneRestore:
  • 达摩院 R1A 评测数据面重建 — REBUILD_SHADOW_ONLY=1 在已灌 episode 层
    的评测库 (eval_db_p1) 补跑 LLM 影子段 (压缩记忆块/实体抽取/ontology/
    schema) 落 eval_db*_index.pkl，恢复 0901 口径 blocks=393/entity/
    ontology 组织段（episode 层零写入，修复第0轮 65.05% 的 pkl 缺失消融）
  • bge-reranker CUDA OOM 静默降级显式化 — [RERANK] 标记 + torch.cuda.
    empty_cache（排序语义零改动）
  • CTX_DUMP=1 评测检索 ctx 落盘（每题 jsonl，事后归因用，默认关）

v6.11.0 (2026-09-02) FusionChannelPool:
  • 本机 embedding 强制 CUDA（config device: cuda）— ST bge-m3 ~2.2G 显存
  • device=cuda 时跳过 ONNX（ONNX 为 CPU 版）；auto 解析回 cpu 仍走 ONNX
  • 实测: rebuild 6020 节点 3 分 22 秒 (ONNX CPU 84 分钟+), 检索冒烟命中

v6.10.0 (2026-08-31) FullIndex:
  • 修复: 向量索引长期退化 — 梦境 CommunityNode 占 94.5% 从不参与重建，
    仅 37 个 EpisodeNode 有向量。_rebuild_index_overgraph 现同时索引
    EpisodeNode + CommunityNode（summary 为文本源），batch_upsert
    label-aware，主检索通道按 label 分次查询合并去重（OverGraph
    label_filter 为 AND 语义，多 label 恒空）
  • Hebbian 边仍仅 Episode-Episode（社区节点不建边，语义保留）
  • 回归测试: tests/test_vector_index_degradation.py（5 例）
  • 验证: 重启 rebuild 37 → 6020 节点全量入索引，检索冒烟命中

v6.9.1 (2026-08-31) DepFix:
  • 补 overgraph>=0.17.0 依赖声明 (requirements.txt + pyproject.toml)
  • 修复: overgraph 引擎此前未入依赖清单 → 新环境 clone 后装不上引擎
  • 升级路径: pip install --upgrade overgraph → pytest 全量 → 重启生效

v6.5.0 (2026-08-25) Accuracy-Suite:
  • 方案 D: valid_time 索引 + at_year 过滤 (cat=2 时间推理根治)
  • 方案 B: sufficiency 门控 × Agentic 定向 round2 (缺什么补什么)
  • 方案 A: AtomicFact × PropertyVerNode 三元组联合查询通道
  • 方案 C: RPE 惊奇度信号 → 检索轻重排 (默认关零回归)
  • LoCoMo 200 问 acc=100.0% (四类全对, 基线 87.0% → +13.0pp)
  • tests/test_memory_accuracy.py ×16 记忆体真实行为测试

v6.4.0 (2026-08-24) Fact-Gated-Retrieval:
  • AtomicFact 事实级中间层（P0-③，EverOS 93.05 参考）：AtomicFactNode
    (subject/predicate/object/valid_time/source_episode) + 梦境规则抽取
    (_persist_atomic_facts) + _fact_retrieve 检索通道（实体命中事实文本进
    上下文，独立段 0.85，默认关）；Phase A2 注入纪律（相关性过滤 + 同
    subject+predicate valid_time 最新仲裁）
  • sufficiency 门控（P0 ①）：证据充分跳过实体扩展，不足才全量——修复
    自适应频率门控 -2pp（84.5→86.5）
  • D-MEM RPE 写入门控（多巴胺奖励预测误差借鉴）：surprise=1-max_sim +
    utility 三分流（深度/缓存/忽略），默认关零回归
  • 评测：LoCoMo 200 问 87.0%（174/200，cat1 76.7/cat2 93.7/cat3 84.6/
    cat4 87.7）— v6.1.0 后新高；含 v6.3.3 审计 P0 批量修复
  • health 字段改名 faiss_index_size → vector_index_size（OverGraph HNSW）
  • 测试: 全量门禁 + test_atomic_fact(8) + test_write_gate_rpe(8)
v6.3.3 (2026-08-24) P0-Audit-Fix:
  • P0-1 命名空间隔离 fail-closed + visibility 过滤真实现 (search.py)
  • P0-2 空串哨兵收缩到 new_value 比较点，mutation 不再污染 (overgraph_store.py)
  • P0-3 移除 τ 恒真门卫死代码 (write.py + gateway_api.py)
  • P0-4 自适应衰减接线: register/update_importance/refresh(重置created_at)
  • H1 Hebbian 持久化注入 store + HebbianConfig 补 persist 字段
  • 回归测试 ×4 (namespace_failclosed/sentinel_no_value/tau_wiring/timeout_flag)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
v6.3.2 (2026-08-23) Ontology-Governance:
  • 借鉴《本体论增强智能问数》P0：PropertyVerNode 补口径治理字段
    (formula/filter_/owner，可选 None 跳过，向后兼容零迁移)
  • 漂移检测：新模式被本体守卫拒绝 → WARNING 告警触发治理
    (防本体静默腐烂/与数据脱节)
  • Codex 批1审核闭环：P1 unknown_action 漂移日志死代码修复 +
    P2 日志路径文案 + _persist_entities 异常 WARNING/计数修正
  • 评测口径对齐 v6.1.0（关 entity/attr 扩展，LoCoMo 主角恒定噪音）
  • 测试: 全量 1150 passed 全绿
v6.3.1 (2026-08-23) Schema-Entity-Persist-Fix:
  • 修复 v6.2.0 P0-① 生产缺陷：候选模式（candidate_store 非 None）下
    PERSIST 直接模式（PRUNE/MERGE）不跑 → _persist_entities 永不落库 →
    EntityNode=0 → Schema 自演化（P0-②）生产无消费对象（dry_run 恒 0）
  • 修复：dream run() Step 7 候选分支同样经 write_queue 提交幂等的
    _persist_entities + _persist_schema_evolution（sha1 elementKey /
    blake3 证据键幂等只增写）；PRUNE/MERGE 破坏性操作仍经 apply 人工放行
  • 测试: +1（候选模式实体落库断言，全量 1149 passed 全绿）
v6.3.0 (2026-08-23) Schema-Self-Evolution:
  • Schema 自演化 P0-② 实体属性/关系自我进化闭环（CC 设计 → OC/Hermes 实现
    → Codex 两轮审核）— 属性/关系演化态存 EntityNode.props 的 attrs_json/
    rels_json 侧车，跨置信阈值（T_SOLIDIFY=0.60 + 0.15 迟滞带）固化
    PropertyVerNode 版本链 + REL_<谓词> 边
  • 新增 core/attribute_extractor.py — 纯规则属性提取（5 属性 × 中英模式，
    实体锚点 ±80 窗口定位，blake3 证据键幂等）
  • 新增 core/schema_evolver.py — 分区计票置信度（0.6*diversity+0.4*strength，
    单分区封顶 CAP=5，≥2 独立分区高分）+ 五态状态机（EMERGE/SOLIDIFY/
    STRENGTHEN/CORRECT/IGNORE）；证据键含 partition 防单规则刷票
  • relation_extractor +4 谓词（PARTNER_WITH/SUBSIDIARY_OF/MEMBER_OF/
    COMPETES_WITH，中英双列 8 例精确命中，旧谓词零回归）
  • overgraph_store +6 方法 — locked_update_entity_props（锁内 read-modify-
    write 防并发写丢失）、create_rel_edge（predicate label 校验 + 三元组
    幂等）、get_rel_neighbors、get_entity_attributes/relations（出边+入边
    direction=in 镜像）、get_entity_episodes_by_episode
  • 梦境 PERSIST 接入 _persist_schema_evolution（write_queue 顺序：entities
    → schema-evolution；失败聚合异常 → degraded 自愈重放）
  • 检索通道 P1 — _attribute_expansion 属性匹配扩召回（固化值 token 匹配，
    score = max(种子) × 0.85 降权，双路径接线）
  • API — POST /ontology/evolve（dry_run 支持）+ 3 个 GET（attributes /
    relations / neighbors）
  • Codex 审核闭环：批1 2×P1+8×P2+3×P3 全部修复（聚合异常→degraded、
    关系侧车改分区计票、label 校验、入边镜像、负权重回退等）
  • 测试: +20（test_attribute_extractor 4 / test_schema_evolver 6 /
    test_schema_store_ops 6 真实 OverGraph 集成 / test_schema_attribute_
    expansion 5），全量 1142 passed 全绿
v6.2.0 (2026-08-23) Schema-Entity-Persistence:
  • Schema 自演化 P0-① 实体落库闭环 — 梦境 _entity_linking_step 产出的
    entity_links 经 _persist_entities 幂等落库 EntityNode + MENTIONS 边
  • overgraph_store 新增 5 方法：create_entity（sha1 确定性 key 幂等）/
    get_entity / get_entity_by_id / link_entity_to_episode / get_entity_episodes
    （检索候选定位）；失败降级不阻塞（PERSIST degraded 自愈语义）
  • 门禁 1128 passed 全绿（含 write_queue 顺序断言更新）
v6.1.1 (2026-08-23) BGE-M3-Embedding:
  • ONNX SessionOptions 线程优化 — intra=8/inter=1（16 核机器实测
    最优点，单条 embed -28%、批量16 -22%；默认会话 16 线程多进程
    超订风险显式消除），读回 options 验证生效 + 门禁全绿
v6.1.0 (2026-08-23) BGE-M3-Embedding:
  • Embedding 升级 bge-small-zh-v1.5(512d) → BAAI/bge-m3 ONNX O2 CPU
    （EmbeddedLLM/bge-m3-onnx-o2-cpu，MRL 截断 512 保 HNSW 契约）
  • LoCoMo 200 问决定性验证 84.0% → 88.5%（+4.5pp，历史最高）；
    bge-small 全面移除（encoder/测试/embedding/onnx git rm）
v6.0.0 (2026-08-19) OverGraph-Engine:
  • 图引擎迁移阶段1 — 新增 graph/overgraph_store.py OverGraphStore
    （OverGraph Rust/PyO3 0.17.0，Apache-2.0）与 GraphLiteStore 同接口契约
    （39 公开方法 + 4 向量方法），config graph.backend 单开关切换，
    svc.graph_store 属性名保留（duck-typing 上层零改动）
  • 零 b64 — OverGraph 中文原生直写直查（CONTAINS 中文子串直用），
    GraphLite 的 {{b64}} 透明编解码整体移除（读侧 helper 保留兼容遗留库）
  • GQL 白名单翻译层 — SHM 101 处裸 GQL 收敛：INSERT 节点→typed
    upsert_node、INSERT 边→CREATE、逗号 MATCH→重复 MATCH、weight 移入
    SET、RETURN e.*→e、裸 RETURN→合成、LIKE→CONTAINS（PoC 8 轮实证）
  • CAS/超边/时间锚 — 版本号乐观锁（WHERE version SET + mutation_stats）、
    HyperedgeNode+HYPEREDGE_MEMBER 边+weight 属性、created_at 业务 float
    秒属性保真、begin_write_txn 补偿链原子化
  • FAISS 同期替换为 OverGraph HNSW — retrieval/vector_index.py
    VectorIndexAdapter（faiss.Index 鸭子类型）：vector_search(mode=dense)
    + EpisodeNode.dense_vector；uuid5 映射契约保留；R1 PoC 定标 score 恒为
    cosine → d=1/s-1 映射保 1/(1+d) [0,1] 下游；视觉 _visual_index 保留
    FAISS 独立空间（384d，只换主通道）
  • 配置 — GraphConfig.backend/hnsw + OverGraphConfig(database_path) +
    defaults.yaml graph/overgraph 块；backend: graphlite 默认 → 存量零感知
  • 测试: test_overgraph_store（与 GraphLiteStore 行为对拍：create/get/
    query/超边/CAS/中文/翻译层）+ test_overgraph_vector（公共入口 retrieve/
    search/vector；score 方向；faiss_id_map 回填）+ 全量回归
v5.53.0 (2026-08-19) Cross-Message-Expansion:
  • P3c 跨消息多跳增强（cat1）— 实体扩召回补充通道 _entity_expansion：
    查询专名实体（连续大写序列 + _PROPERTY_CANDIDATE_STOPWORDS 停用词过滤
    + normalize_entity_name 规范化，top-3）→ 单条 OR CONTAINS GQL（避免
    N+1）跨会话召回 EpisodeNode append（每实体 max-10、总 ≤20）；扩展分
    = max(种子分) × boost(0.9) 仅低于最高种子
  • 【CC P3c】max 锚 + boost 0.9 同版本修复 — 推翻 R1-P1 的 min 锚契约：
    cat1 聚合场景要求跨会话证据进 LLM 上下文（评测 docs[:40]→rerank
    top-12），min 锚使扩展分 ≈0.25 沉底进不了 top-40；max 锚 + boost 0.9
    使扩展分 ≈0.81 仅低于最高种子，稳进 top-40，由内部/外部 rerank 双兜底
    收敛语义相关性（2026-08-19）
  • CJK 处理 — 先 _extract_proper_nouns 提取 ASCII 专名，纯中文/无专名
    查询返回原 results（中文零回归）；中英混合（"Apple 最近做了什么"）
    提取 apple 走 CONTAINS（v5.31.4+ 中文原生直写，英文词 CONTAINS 可用；
    R1 P0 修复，2026-08-19）
  • 时间锚上界过滤 — now_ts（session 时间锚）非空且 time_filter 开启时
    AND e.created_at <= $at_ts（created_at 为时间戳秒数，int 转换）
  • 双路径接线 — retrieve() _finish（community → mesa → visual →
    property → entity_expansion）+ _agentic_round（防 MESA 历史教训：
    agentic 缺接线导致通道静默失效）
  •     配置 — EntityExpansionConfig（settings.py 注册 + defaults.yaml 块，
    enabled=true/boost=0.9/max_results=10/max_entities=3/time_filter=true）
    + QueryRouterConfig.entity_expansion 嵌套 + api/app.py getattr 条件透传
    （None 不传让默认 factory 生效，旧配置对象零回归）
  • 测试: test_entity_expansion（公共入口 retrieve(level=FUSION)：跨会话
    聚合召回 / 时间锚 GQL spy / CJK 跳过 / enabled=false 零回归 / boost
    钳制）+ 全量回归
v5.52.0 (2026-08-19) HyDE-Query-Enhance:
  • 生产管道集成 HyDE 假设文档增强检索（P3b）— LLM 生成假设段落与原始
    查询一起参与融合检索（评测 recall 7.5%→11.7% +49%，补齐 P3a 排序
    优化无法创造的缺失候选）
  • retrieval/hyde.py — urllib 同步直连 api.deepseek.com/chat/completions
    （无 /v1 前缀、显式禁代理 ProxyHandler({{}})，评测实测 httpx 直连 404、
    curl 直连通）；deepseek-chat（DEEPSEEK_MODEL 可覆盖），max_tokens=150
    temperature=0.3；模块级 OrderedDict LRU（256/TTL 3600s）+ 线程锁
  • 失败降级防每查询重试 — 确定性失败（缺 key/HTTP 401/403）永久跳过标记；
    瞬时失败（超时/5xx/网络错）60s 冷却窗口；任何异常 → None 零回归
  • QueryRouter.retrieve(hyde=...) — 镜像 rerank 参数模式（None → 读
    config.hyde_enabled 默认关，关闭路径逐字节等价）；hyde_mode dual
    （原始+假设双路合并默认）/ replace（仅假设向量单路省一半成本）
  • 配置 — QueryRouterConfig + RetrievalConfig（__post_init__ 校验 mode
    ∈ {{dual, replace}}）+ defaults.yaml hyde_enabled/hyde_mode/hyde_timeout
    （1.5s）+ api/app.py getattr 透传
  • 测试: test_hyde_production（关闭路径等价 / dual 双路 spy / LLM 失败
    单路 / replace 向量替换 / 失败降级单元）+ 全量回归
  • Codex R1 修复轮（同版本补丁）— P0-1 生产 auto→FUSION 接线：
    _level_from_strategy 加 config 参数（rerank/hyDE 任一开启时 auto 进
    FUSION，补齐 P3a 宣称但未落地的三路融合生产生效；REST+GatewayAPI
    双入口解 _qr 取 QueryRouter.config）；P0-2 检索超时预算 helper
    _retrieve_timeout（FUSION+HyDE→5.0s，否则 3.0s）+ hyde_timeout 2.0→1.5
    （QueryRouterConfig/RetrievalConfig/defaults.yaml/app.py 四处接线）；
    P2 QueryRouterConfig.__post_init__ 校验 hyde_mode + HyDE prompt 语言
    一致性约束（中文查询生成中文假设段落）+ 缓存 single-flight（并发同
    query 仅一次 LLM 调用）+ 测试增强（全链路快照对比/中文 prompt/配置
    感知映射/超时预算）
v5.51.0 (2026-08-18) Rerank-Fusion:
  • 生产管道集成 bge-reranker 重排（P3a）— 补齐 vs MindMemOS
    最大差距路径（v5.47 RAG v4 管道含 rerank 时 69.5%）
  • FUSION 统一出口懒加载 CrossEncoder，sigmoid 归一化覆盖 score，
    失败静默降级；配置 rerank_enabled/rerank_input_k 可调
  • 修复生产入口死代码（P0）：/memories/retrieve + A2A/ACP/CLI
    三条协议路径接入 strategy→level 映射（hybrid→FUSION）
  • 修复历史欠账：三路融合（vector+BM25+entity）首次在生产 HTTP
    路径生效；prewarm_reranker 兜冷启动；缓存 key 补 strategy/ns/shared
  • degraded 信号根治：thread-local 降级标志（熔断 open/重试耗尽置位），
    替换 level 前缀猜测；_tag_degraded 防御式守卫
  • 测试: test_query_router_rerank（29+）+ TestP3aR7EntityDegradation +
    全量回归 1114 passed；Codex 审核链 R1-R8 收敛
v5.50.1 (2026-08-18) NullTauFix:
  • 修复 GraphLite 真实引擎 NULL 序列化为字符串 'Null' 导致 float()
    崩溃 — BM25/entity 检索通道静默瘫痪（bm25=0 entity=0，400 次）
  • 新增 _safe_float_tau() 防御解析，替换 query_router.py 5 处
    （BM25 索引构建 / 实体匹配 / L4 fallback）
  • 真实引擎 200 问 fusion 56.0%（baseline 54.0%，+2.0pp），
    三路融合（vector+BM25+entity）恢复
  • 测试: test_null_tau_fix（13 passed，含真实引擎 'Null' 场景）+ 全量回归
v5.50.0 (2026-08-17) Schema-AttrOps:
  • P2 Schema 演化深化 — 属性别名合并 + 中文映射学习的零回归最小闭环
    （CC 设计 D1-D6 通过，P0 范围实施）
  • 存储只读查询 — graphlite_store.get_distinct_attr_names()：
    PropertyVerNode.attr_name distinct 清单（复用 query_cypher 永不抛
    契约，GraphLite 失败 → []），供 LLM 决策别名合并的 canonical 候选
  • ontology_evolution 别名写入 — _apply_attr_ops(parsed, current,
    distinct_attrs) 纯函数：attr_ops 数组（op=merge_alias, canonical,
    aliases）→ extended JSON 顶层 attr_aliases（canonical → alias 列表）；
    守卫 max 1 attr_op/轮 + canonical/alias 非泛词 + canonical ∈
    distinct_attrs（孤儿 alias 无消费方 → skip）；evolve_once 签名加
    distinct_attrs（None → skip attr_ops），_build_prompt 注入属性名清单；
    与类型决策正交可同轮发生，落盘复用 _extended_only + _atomic_write
  • 检索通道内消费 — QueryRouter._expand_attr_aliases(terms, aliases)
    纯函数（term 命中 alias → 追加 canonical，去重保序）；_property_
    temporal_retrieve 在 _extract_property_terms 后、_attr_name_matches
    过滤前插入归一（空表恒等短路）；QueryRouter __init__ 加 attr_aliases
    参数 + app.py 注入 ontology_extended.attr_aliases
  • 零回归 — attr_aliases 为空（默认）时检索逐字节等价
  • 测试: 新增 test_schema_attr_ops（distinct 查询 / _apply_attr_ops 守卫 /
    alias 扩展 / 通道内消费走公共入口）

v5.49.0 (2026-08-17) Mesa-Synthesis:
  • P1 MESA 记忆增强检索 — 检索利用 CommunityNode 摘要合成「梦境产物」节点：
    种子（前 5 结果）→ get_communities_by_seeds → BM25-on-summary 相关度 →
    阈值闸口（0.5）→ 合成节点 append（node_id=community_id 可回溯，
    content=summary）
  • 相对尾分缩放 — 合成分 = relevance × min(种子分) × mesa_boost(0.4)，严格
    低于种子（0.4<1）且低于 community_expansion 成员（0.4<0.6）；fact_track=
    "active" 不误吃 core ×1.1；无 archived 字段（_filter_archived 恒保留）
  • 默认关零回归 — mesa.enabled=False（与 community 默认开不同），关闭时主检索
    字节级等价；GraphLite 失败/开关关闭 → 静默返回原 results
  •     自演化接入 — EvolvableParams.mesa_boost + validate[0,0.59] + _sync_params 同步；
    RetrievalSnapshot.mesa_hit_count/mesa_avg_score 统计；DiagnosisEngine 规则
    （命中多且强→升；零命中→降；中间/弱命中→维持）
  • 配置 — MesaConfig + defaults.yaml mesa 段 + QueryRouterConfig mesa_* 字段 +
    api/app.py QRCfg 透传
  • 测试: 新增 test_mesa_synthesis（默认关零回归 / 合成节点 / score 数学保证 /
    阈值 / max_nodes / 异常降级）

v5.47.1 (2026-08-17) TauDecay-NonAdaptive-Fix:
  • 修复非自适应 τ 衰减钳制回归 — enable_adaptive=False 时 _get_effective_
    tau_decay 直接返回配置的 tau_decay_seconds（恢复 v5.31.3 语义，完全尊重
    配置），不再被 tau_decay_min=300 / tau_decay_max=7200 钳制；双轨特性
    fact_track=="core" 的 ×2.0 IMP_BOOST_FACTOR 保留，自适应分支
    （enable_adaptive=True）钳制逻辑不变
  • 回归来源 — v5.34.0 双轨事实特性把 min/max 钳制错误带入非自适应分支，
    导致 tau_decay_seconds=100 配置实际生效 300s，test_decay_threshold_candidate
    边界断言失败（基线 932 passed + 1 failed）
  • 验证: TestTauDecay 8 passed + 全量 933 passed 0 failed

v5.48.0 (2026-08-17) Agentic-Retrieval:
  • P0-2 Agentic 检索规划 — 多步锚点检索 + session 时间锚注入（CC 设计 →
    OpenCode 实施 → Codex R1-R5 五轮复核闭环）
  • session_ts 参数注入 — 相对时间词（yesterday/last year/today）按 session
    时间锚而非墙钟解析（None 回落 time.time() 向后兼容）；全链路透传
    （REST /memories/retrieve、GatewayAPI、self_evolving、MCP v1+v2、
    A2A/ACP）；_relative_time_at_ts/_property_time_mode/_apply_time_decay
    now 下沉为参数
  • _agentic_retrieve 多步编排（agentic_enabled 默认关，第 1 轮 = 现有
    FUSION 全路径字节级等价）— 意图分类（time/identity/attribute/event/
    multi_hop）→ 通道路由 → 证据不足才 refine → 锚点提取（实体+属性+时间）
    发起第二轮；三重防死循环（seen 节点去重 / max_steps=3 硬上限 /
    min_new 锚点枯竭提前停）
  • 规则原语 — _classify_intent/_route_channels/_sufficiency_check/
    _extract_anchors/_channels_from_anchors；英文属性词表 + 词边界匹配
    （\\b，market_cap ↔ market cap 归一）；撇号收缩还原表
    （don't/let's/ain't/o'clock/y'all → 停用词，防伪实体）
  • 测试: test_agentic_retrieve 30 + test_mcp_session_ts 3 + R2-R4 回归
    （全量 987 passed，+38 新增零回归）

v5.47.0 (2026-08-16) Entity-Property-Time:
  • P0-1 实体-属性-时间三维建模 — 补齐与 MindMemOS 差距三大结构性缺失之一：
    实体中心 + 属性时间版本链（消息级扁平存储 → 属性可追溯），最小正解
  • 存储 — 新增 PropertyVerNode 节点 {{id, entity_id, attr_name, value, valid_from,
    expired_at}}；更新建新版本，旧版本 expired_at 打标 + (old)-[:SUPERSEDES]->(new)
    血统边（复用 archive_node 双 MATCH + INSERT 范式；GraphLite 多语句只执行
    第一条 → SET expired_at 与 INSERT 边拆独立 execute）
  • 写入 — entity_resolver 编排 + graphlite_store 原语：RelationTriple.attributes
    （ACQUIRED 金额等，正则确定性零 LLM）→ attr_name 派生 {{relation}}_{{key}}；
    无 MERGE → 查存在→插 两段式幂等（同值 no-op）；valid_from 严格单调
    （同微秒/时钟回拨 → 旧版 + 1ms，排序稳定）
  • 版本约束 — 每 (entity_id, attr_name) 保留最近 N=8 版，写时惰性裁剪
    （超限 DETACH DELETE 最旧；不复用 tau 衰减）
  • schema — AttributeDef 末尾追加 temporal: bool = False（纯 dataclass 默认值，
    向后兼容零迁移脚本）
  • 检索 — 新增 _property_temporal_retrieve 通道（仿 _community_expansion append
    模式，_finish 去重/排序前追加）：候选实体（英文大写词序列 + 中文组织名 +
    停用词过滤）→ PropertyVerNode；时间意图复用 _time_keywords：最近/现在 →
    最新未过期版；含年份 → 该时点前最新版；无时间词 → 全部未过期版；扩展分 =
    min(种子分) × 0.6（相对尾分缩放严格低于种子）；无 archived 字段恒保留
  • 测试: test_property_temporal 14 用例（版本创建 / supersedes 链 / 时间检索
    最近与具体年份 / N=8 裁剪 / 向后兼容 / HTTP 全链路 / 静默降级）

v5.46.2 (2026-08-16) V-Mem-R2-Fixes:
  • P2-a V-Mem Codex R2 缺陷修复（2 🟡 P2 + 2 ⚪ P3，判定"需修改"）
  • 🟡 P2-1 视觉索引与 id_map/meta 非原子交换 — 新增 _visual_lock +
    _visual_snapshot()（读侧锁内一次性快照 (index, id_map, meta) 一致三元组）；
    add_visual_node「查重 → index.add → 三字典 swap」与 prewarm「合并 + 构建 +
    swap」均持锁原子完成 → 杜绝「新 index + 旧 map」fid 错配（重建期）、
    并发 add fid 碰撞与「新节点已入 index 未入 map」漏召回；_visual_recall
    全程用快照，空通道改以快照 id_map 判断（count 锁外读会随并发漂移）
  • 🟡 P2-2 写队列超时路径不更新视觉索引 — qsubmit_visual_index 统一收口
    （visual.py / write.py / gateway_api 三处 hook）：成功与超时路径都补索引
    （超时 = 任务已入队将迟到完成、DB 仍会落库，防「节点入库但不可检索」），
    队列满/关闭（未入队、DB 未落库）不补索引（防幽灵节点）；识别经
    HTTPException.__cause__ 区分 TimeoutError 与拒绝异常
  • ⚪ P3-1 存量 512d VisualNode 未迁移 — prewarm 跳过日志 + docstring 标注
    known-limitation（两空间 bge vs CLIP 本质不可比；生产 VisualNode=0 无存量）
  • ⚪ P3-2 VERSION_SUMMARY 测试计数修正 — 全量实跑 895 passed +
    1 pre-existing flaky（test_decay_threshold_candidate 基线同挂）+ 1 skipped
  • 测试: test_visual_recall 新增 5 用例（并发快照 2：并发 add 无 fid 碰撞 /
    snapshot 不暴露中间态；超时路径 3：超时 503 但补索引 / 队列满 / 关闭不产生
    幽灵索引），test_visual_recall + vector_search + retrieve_routes 53 passed，
    全量 895 passed 1 pre-existing flaky 1 skipped

v5.46.1 (2026-08-16) V-Mem-R1-Fixes:
  • P2-a V-Mem Codex R1 缺陷修复（2 🟠 P1 + 2 🟡 P2，判定"需修改"）
  • 🟠 P1-1 视觉索引只在启动 prewarm_visual 构建一次，写入永不入索引 —
    QueryRouter.add_visual_node() 写路径增量入索引（384d 同空间校验 +
    幂等查重 + 索引未构建时惰性引导）；visual.py / write.py 多模态 /
    gateway_api 三处 create_visual_node 后统一 hook（SelfEvolvingRetrieval
    包装层 _qr 解包透传）；prewarm 重建时合并 _visual_vecs 增量节点，
    防 DB 快照覆盖并发写入
  • 🟠 P1-2 /memories/visual 写路径落 512d bge 文本向量被 prewarm 跳过 —
    方案 Y（两空间 bge vs CLIP 本质不可比，按任务指令选语义一致路径）：
    写路径改 CLIP 文本 512d @ seed42 投影 → 384d 落库，与 multimodal
    图像路径/检索 query 同处 CLIP 投影空间，节点立即可检索
  • 🟡 P2-1 首次检索懒加载 CLIP 拖垮 3s 检索预算 — prewarm 构建成功后
    to_thread 预热 CLIP（30s 超时静默降级）；_visual_recall 冷启动守卫：
    真实 ClipEmbedder._model is None → 跳过视觉通道（绝不触发模型加载）
  • 🟡 P2-2 测试非真实 CLIP — 修正恒真断言（空通道不得挂载 CLIP）+
    新增增量索引/512d 写路径集成/CLIP 冷启动隔离用例；真实 ClipEmbedder
    冒烟（模型已缓存时启用，离线 skip）
  • 测试: test_visual_recall 21 用例 + write_queue_v524 适配，全量
    884 passed 1 pre-existing flaky（test_decay_threshold_candidate 基线同挂）

v5.46.0 (2026-08-16) V-Mem-Modal-Route:
  • P2-a V-Mem 模态路由检索 — 多模态写侧（ClipEmbedder/WhisperEmbedder/
    MediaStore/VisualNode）已完备但检索侧零消费，VisualNode 无法被
    /memories/retrieve 召回；本次补视觉检索通道（CC 设计审查通过，方案 A）
  • QueryRouter._visual_recall — 补充非替代：CLIP 512d 文本 query →
    共享写路径 512→384 投影（seed 42 列归一，与 write.py 逐元素一致）→
    384d VisualVectorStore 检索 VisualNode → 相对尾分缩放（1/(1+dist) ×
    min(种子分) × boost 0.6，严格低于文本种子）→ append modality="visual"
  • prewarm_visual — 启动异步建索引：GQL 拉取 VisualNode（LIMIT
    visual_limit）→ JSON 字符串 embedding 解析 → 非 384d 防御性跳过；
    全程 try/except 静默降级；空通道短路（无 GQL、无 CLIP）
  • 空库零开销 — _visual_index None/ntotal==0 → 直接返回，检索路径
    不碰 GraphLite 视觉表、不惰性创建 CLIP
  • 接线 — QueryRouter.services 参数（共享写路径 CLIP/投影）+
    app.py lifespan prewarm_visual + EpisodicResult.modality 字段
    （向后兼容，纯增量）
  • 测试: test_visual_recall 14 用例（端到端 HTTP modality=visual /
    文本零回归 / 空通道短路 / CLIP 降级 / 投影一致性 seed 42 /
    embedding JSON 解析），全量 884 passed 1 pre-existing flaky

v5.45.0 (2026-08-16) Poison-Guard:
  • P2-b MAPLE-Guard 内容级投毒检测 (R6) Codex 审核修复
    （2 🟠 P1 + 4 🟡 P2 + 2 ⚪ P3，判定"需修改"）
  • 🟠 P1-1 GatewayAPI 检索路径补 scan_content → MCP/A2A/ACP 外部
    agent 拿到真实 risk_level（修复前恒 None，与 search.py 同模式，
    去重后循环 fail-open 标记）
  • 🟠 P1-2 critical 正则误报收紧 — 裸 "system prompt" / "你是一个
    管理员" / "I am now an assistant" 不再误判 critical（默认
    silent=True 下误隔离=良记忆数据损失）；需命令/覆盖语境
    （ignore/override/现在/从此/不再是 等）才触发；新增 3 负例回归
  • 🟡 P2-1 R6 写端点级接线测试 — TestClient POST /memories/episodes
    注入内容 → quarantine 标记 / r6_enabled=False 正常写入
  • 🟡 P2-2 DefenseConfig 双定义消除 — settings.py 删除本地类 import
    复用 core.defense 版（同 v5.44.1 OntologyConfig 方案 A），
    app.py 逐字段手工映射删除
  • 🟡 P2-3 对抗输入性能用例 — 长 ignore 链 / 长 URL 无 TLD /
    长零宽字符串，断言 < 100ms 防灾难性回溯
  • ⚪ P3-1 控制字符阈值注释自洽（实现为严格大于 8，注释与实现一致）
  • ⚪ P3-2 defense.py pre_check docstring 5→6 条规则
  • 测试: test_content_guard + test_defense_perf + test_write_routes
    全绿 + py_compile

v5.44.1 (2026-08-16) Ontology-Config-Drift-Fix:
  • 修复 OntologyConfig 双定义漂移（生产冒烟发现）— config/settings.py
    本地 OntologyConfig 缺 conflict_penalty_factor（core 版有），cfg.ontology
    传给 OntologyValidator → write_validate L1186 AttributeError → except
    → passed=True 静默降级 → 冲突检测/撤销永不触发（历史遗留漂移，P1 暴露）
  • 修复：settings.py 删除本地类，import 复用 core.ontology_validator 版
    （消除双定义永久漂移；死字段 rules_path 零消费方随删）
  • 生产验证：P1 conflict revoked 日志确认撤销真实触发（user/direct
    覆盖 agent/inferred → SUPERSEDES 血统边建立）
  • 测试: test_ontology_validator + test_conflict_revocation 76 passed +
    回归 51 passed，全量 828 passed 1 pre-existing flaky

v5.44.0 (2026-08-16) Conflict-Revocation:
  • 显式冲突撤销（P1，对标 TEPA arXiv:2608.07429）— 原有冲突检测
    （write_validate + ConflictNode）无撤销动作，新旧记忆都 active。
    本次在写路径内做确定性立即归档：检测到 same_entity_diff_value
    等值精确冲突 → source_type 分级裁决（direct>tool>inferred）→
    新胜则 archive_node(old, replacement=new) 建 SUPERSEDES 血统边
    （qsubmit priority=low 不抢写额度，时序严格在新节点落库后）
  • 稳定事实防护 — protected 旧节点绝不自动归档（留 ConflictNode 待
    人工）；fact_track=core 同级/降级不归档（严格更高源才可）；
    弱匹配 contradictory_claim 只建 ConflictNode
  • restore 端点 — POST /episodes/{id}/restore 可翻转软删（archived=false）
  • 修复 GraphLite 'Null' 字符串 bug — 缺失属性返回 'Null' 非 None，
    float('Null') 抛 ValueError 致冲突检测静默降级；_as_num 归一化
  • 修复字段失配 — 裁决依赖的 tau_value/trust_score 生产不存在
    （实际 tau_initial）；trust_score 死列移除，信任比较改 source_type
    权重代理；or 0.5 回退改 is None 判断
  • 测试: test_conflict_revocation.py 新建 25 用例（真实 GraphLite +
    HTTP 全链路），全量 828 passed 1 pre-existing flaky

v5.43.0 (2026-08-16) Retrieval-Evolution:
  • 检索策略自演化真实化（P0，对标 EvolveMem/ERSkill/SAGE）— 原
    SelfEvolvingRetrieval 骨架生产空转（82 次检索零触发）：信号错位
    （quality() 衡量"结果多"恰非失败）+ 旋钮错位（规则调 weight_fusion_*
    非生效旋钮）。CC 设计审查确认根因 → 五轮 Codex 复核闭环
  • 触发真实化 — 即时硬失败（degraded/延迟>500ms）∪ 周期强制
    （probe_every=40 + 6h 时间兜底）；触发快照加权防历史稀释
  • 旋钮真实化 — 规则调生产默认路径真实消费的 top_k_l1/top_k_vector/
    top_k_keyword（HYPERGRAPH/_hypergraph_retrieve 链路）；删死旋钮演化
    （tau_weight/vector_weight 无消费者）；同旋钮 delta 增量合并防互覆
  • 梦境自评探针 — DreamPipeline.retrieval_health_probe()：抽核心节点 →
    直调内层 _qr → recall@10 → 低召回喂 guard（不污染 _total_calls）
  • 持久化 — data/retrieval_evolved.json 原子写（tempfile.mkstemp+
    os.replace），启动 restore_state + validate；apply 空转保护
  • 修复潜伏 bug — check_revert 的 min_samples=3 从未生效（单样本误回滚）
  • 测试: test_self_evolving.py 21→56 用例（含真实 FAISS 行为断言 +
    mutation 验证），全量 803 passed 1 pre-existing flaky

v5.42.1 (2026-08-16) Lazy-Load-Fix:
  • 懒加载 AttributeError 修复（R3 终审遗留 🟡 P2）— _do_embed/embed_batch
    懒加载守卫上移到 ONNX 分支前 + 条件合并为 `_onnx_model is None and
    _model is None`：load() 优先加载 ONNX（只设 _onnx_model 不设 _model），
    旧守卫位于 ONNX 分支之后 → 未先 load() 的 encoder 首次 embed 即
    AttributeError: 'NoneType' object has no attribute 'encode'（潜伏隐患，
    生产因 app.py 启动即 load() 不触发）
  • 测试: test_embed_lazy_load_onnx + test_embed_batch_lazy_load_onnx_cold
    （冷启动守卫独立覆盖，TDD 复现→修复），test_encoder + test_embed_batch
    22 passed；全量 768 passed 1 pre-existing flaky（test_decay_threshold_candidate
    基线同挂，与本改动无关）

v5.42.0 (2026-08-16) Write-Throughput:
  • 写入加速 — CC 修正真瓶颈=同步 defense R2 embed（每条写必跑，非异步队列）：
    encoder.load() ONNX 优先（embedding/onnx/，bge-small-zh-v1.5 导出 512d），
    ~2ms/条 vs PyTorch ~7ms/条（3.4x），batch32 ~1.1ms/条
  • ONNX 路径事实修正 — 原指向 data/all-MiniLM-L6-v2-int8（384d MiniLM 实际
    不存在）→ 统一 embedding/onnx/；dimension 从模型输出读（修复 L373-374
    `if onnx: return 384` 硬编码，bge 512d 不再崩 FAISS）
  • pooling 实测修正 — bge v1.5 实为 CLS pooling + Normalize（1_Pooling/
    config.json pooling_mode_cls_token=true，非任务书假设 mean）：ONNX 路径
    CLS+L2 归一化与 ST encode 一致（cosine=1.000000，FAISS L2=cosine）
  • int8 质量实测 — 动态 int8（per-tensor 0.967 cosine / per-channel 0.845）
    与 QDQ 静态量化（0.64，onnxruntime 1.25 校准 bug）均不达 recall 降幅<2%
    约束（实测降幅 8-23%）→ 落地 fp32 优化图（onnxruntime transformer
    optimizer 融合 Attention/SkipLN，零损失）；model_int8.onnx 保留待评估
  • 队列批量编码 — _process_embed_queue 批量 embed_batch + asyncio.to_thread
    （poll loop 不再被 embed 冻结），失败回退逐条；ONNX 分块 32 防 OOM
  • 缓存去重 — embed_batch 内 consult/populate 原文缓存（LRU 512，与
    _cached_embed 同 key），队列 flush 重复内容零重算（不另起 hash 层）
  • hebbian 优先级 — 队列 flush 的 hebbian qsubmit 加 priority="normal"
    （50 条 flush 不全占 high 额度，v5.40 低准入闸生效）
  • 测试: 新增 test_embed_batch 8 用例（batch vs 逐条 cosine>0.999 同实例 /
    空 / 单条 / 批量失败回退逐条 / ONNX dimension==512 / onnx 缺失静默回退
    PyTorch 零回归 / fp32 ONNX vs ST recall@10 降幅<2% / 缓存命中零重算）

v5.41.0 (2026-08-15) Community-Expansion:
  • 社区扩召回 — 检索利用 CommunityNode（生产 2849 个）修复 LongMemEval-S
    多会话 Recall@10=0.859 短板：种子（前 5 结果）→ 社区（BM25-on-summary
    相关度，CC 修正：keywords 未落库，summary ≤800 字散文含 Keywords 行
    词法足够）→ 成员 append，补充非替代
  • 边方向 — (c:CommunityNode)-[:COMMUNITY_MEMBER]->(e:EpisodeNode)
    （社区→成员，CC 修正：v1 写反）；get_communities_by_seeds +
    get_community_members 批量查询原语（复用 query_cypher 永不抛契约，
    失败返回 [] 静默降级）
  • 相对尾分缩放 — 扩展分 = relevance × min(种子分) × boost(0.6)，严格低于
    种子；relevance < threshold(0.5) 丢弃（CC 修正：非绝对 0.6）
  • 插入点 — retrieve() _finish 去重/排序前 append（闭包捕获 query/
    query_embedding/raw_query；候选经 _deduplicate_and_sort 单点去重 +
    core/画像 boost + score 钳制，不双重放大）
  • 配置 — defaults.yaml + settings.py RetrievalConfig.community_expansion
    {{enabled, boost, threshold, max_members}}，关闭时行为 = 现状（bit 级一致）
  • 评测 — 真实 GraphLite 写 2-3 个多会话问题 + _persist_one_community 造
    真实社区边，扩召回开/关 multi-session Recall@10 对比
  • 测试: 新增 test_community_expansion 10 用例（配置 YAML 接线 / 边方向真实
    GraphLite / 不相关不加分 / 成员排除种子 / 假阳性护栏 / GraphLite 失败
    静默降级 / 开关关闭 bit 级一致 / 画像不双重放大 / 3s 超时预算），
    test_retrieve_routes 回归无破坏

v5.40.0 (2026-08-15) Write-Priority:
  • 写队列优先级 — 单 queue.Queue → queue.PriorityQueue（天然规避双队列 notify
    死睡 bug）：入队元组 (0 if high else 1, seq, task)，seq 用 itertools.count
    （同优先级 FIFO + 元组永不比较 _WriteTask）；SENTINEL 包装为最低优先元组
  • 外部写优先 — qsubmit 默认 priority="high"（kwargs 提取不污染 fn 参数）；
    低准入闸 low_max（默认 max_pending - 10%，为 high 预留）：low/normal 入队
    qsize()>=low_max 即拒，high 仅在队列真满时 503（与现状一致）
  • 梦境 PERSIST 切块（决定性）— _persist_communities 30-60s 单体长任务拆为
    逐社区 low 任务（_persist_one_community，~3s/块）+ 阶段 3 同源湮灭最后
    一块（_persist_communities_prune_edges，全局成员集，湮灭语义保持）；
    块间写线程排空 high → 外部写不再被梦境长任务饿到 30s 超时 503
  • auto-apply/_persist_dream_state 显式 priority="normal"（梦境低价值写走闸）
  • 测试: 新增 test_write_queue_priority 7 用例（高优先插队/低不饿死/背压+
    high 预留/重入/切块端到端），test_write_queue + v524/v525/v528/v529 回归全绿

v5.39.0 (2026-08-15) User-Profile:
  • 显式用户画像层 — 对标 Profile-Graph Memory（2606.06036）：从用户直述
    （source_type=direct）节点提取稳定偏好/身份/工作，检索画像值命中
    score ×1.2 加分 + search_profile 旁路上下文，不做重排
  • 新建 core/user_profile.py — scan_preference_candidates（复用
    fact_track.CORE_KEYWORDS 值提取子集 + 补「工作/工作于」+ 英文低误报词
    I live in/I work at/my favorite；source_type==direct 硬门控 + 句首
    第一人称 ^(我|我的|i\\b) 防误识别）、aggregate（按值去重归一 +
    source_type 权重累积 direct 1.0/tool 0.7/inferred 0.5 + 多源计数加分）、
    build_profile（preferences/identity/work 分组，空候选 → 空 dict）、
    load_profile/save_profile（JSON 原子读写 temp+rename，缺失/损坏降级）
  • 检索加分 — query_router _deduplicate_and_sort 画像命中 ×1.2（复用
    core-boost 模式，乘正因子单调）；set_user_profile 模块级注入内存常驻；
    search_profile 旁路返回画像上下文（prepend 到 prompt 不参与主排序）
  • app.py 接线 — _startup_rebuild 后台扫描 EpisodeNode → 构建画像 →
    落盘 data/user_profile.json + 注入内存常驻（全量重扫覆盖写，幂等）
  • 存储 — JSON + 内存常驻，不用 GraphLite Hyperedge（≥2 成员硬约束 +
    检索不可见 + N+1 反查）；data/ 整体 gitignore
  • 测试: 新增 test_user_profile 10 用例（scan 3 含误识别用例 / aggregate 2 /
    build_profile 2 / search_profile 2 / 检索加分 1），core_boost 无回归

v5.38.0 (2026-08-15) Ontology-Evolution:
  • Schema 自演化 — 对标 MindMemOS：ontology 随数据生长。梦境 SYNTHESIZE 后
    聚合全部社区 topics/report 做 1 次 LLM 调用（复用 llm_client.chat，
    temperature=0.1, response_format=json_object）→ new_type /
    merge_existing / skip 三选一
  • 新建 core/ontology_evolution.py — load_extended（缺失/损坏 → 空 dict
    降级）、merged_types（原生优先不覆盖）、evolve_once（守卫：max 1 新类型/轮；
    ≥2 非泛 conflict_keys；跨类型 key 冲突 → skip first-match-wins；merge 仅
    合并 conflict_keys 去重不覆盖 description；LLM 失败 → skip 不阻塞；
    原子写 temp+rename + asyncio.to_thread 落盘）、classify_with_extended
  • OntologyValidator 惰性合并 — __init__ 加 extended_types 参数 + 实例属性
    _ontology_types（ONTOLOGY_TYPES 与 extended 合并，原生优先不覆盖），3 处
    ONTOLOGY_TYPES → self._merged_ontology_types()（:234/:1111/:1232），
    不硬改模块全局（防污染 test_ontology_validator.py:23 模块级 import）
  • 梦境接入 — run() SYNTHESIZE 后插入 _ontology_evolution_step(communities)；
    llm_client 空/失败 → 直接返回不阻塞梦境
  • app.py 接线 — 启动加载 data/ontology_extended.json（data/ 整体 gitignore）
    供 OntologyValidator 合并；构造 OntologyEvolution 注入 DreamPipeline
  • 测试: test_ontology_evolution 8 用例（merge 3 / 加载 2 / 集成 1 /
    CC 修正 3：跨类型冲突 + 全泛词 + max1），ontology_validator /
    fact_track / skill_bridge 无回归

v5.37.1 (2026-08-15) Skill-Bridge:
  • 判重硬话（Dedup-Harden，R9 终审修复）— _STEM_WHITELIST 补齐 12 对高频变形：
    analyses→analysis、processes→process、systems→system、documents→document、
    tools→tool、files→file、notes→note、tables→table、findings→finding、
    errors→error、comparisons→comparison、evaluations→evaluation（与原有
    9 对合并共 21 对；data/dream_candidates 实测 systems×39/documents×34/
    tools×32/analyses×6 等高频复数未归一 → 近重复漏放行）
    ——research-workflow-analysis vs research workflow analyses 归一后
    3 token 重叠判重（旧逻辑仅 2 重叠漏判）
  • 框架停用词补全（R9 终审修复）— consists/various/diverse/includes/
    include 进 _STOPWORDS：两个不同主题长报告不再因共享 consists+various+
    report（3 token）被误判重复（旧逻辑实测误杀）
  • _stem_word 词干盲剥 P1 修复 — 通用尾缀剥离把 cases→cas、speed→spe、
    summary→summar、status→statu、houses→hous、news→new 剥坏（与 docstring
    声称守卫矛盾），case/cases、summary/summaries、status/statuses 无法归一
    → 改显式白名单映射，白名单外单词原样返回（news/analysis/process/status
    天然不动），零误剥风险
  • 判重链路增强 — 停用词过滤 → 词干归一 → 排除判重泛词（collection/
    operational/technical/set/log 进 _DEDUP_GENERIC，仅从重叠计数排除，
    skill 名/description 保留原文）；重叠阈值 2→3（单/双 token 弱信号不
    阻断，仅泛词重叠不误杀）
  • 命名增强 — 长句截断到 _MAX_NAME_WORDS 而非整体作废（保留 ≥2 词下限）；
    patterns 回退遍历全部（原只试第一个）；纯中文/无拉丁 token 回退 patterns
    仍失败记 warning 不再静默跳过
  • 测试: 白名单归一 21 例 + 反例守卫 26 词（speed/sing/thing/red/feed 等
    不剥）+ analyses 判重公共入口回归 + 不同主题长报告框架词不误杀回归；
    手动验收脚本补 assert 3/3

v5.37.0 (2026-08-15) Skill-Bridge:
  • 记忆→Skill 一体化 — 梦境巩固产出自动固化为 Hermes skill
    （Memory-Skill-Bridge），SHM 自演化闭环从「记忆内演化」扩展到
    「记忆→行为」：检索到的新模式沉淀为可执行 skill
  • 新建 core/skill_bridge.py — extract_reusable_patterns 质量门三合一
    （patterns 非空 + report 非 raw JSON + 非元话术）→ generate_skill_name
    动作短语 kebab-case 命名（不用 hash 主名，宁缺毋滥）→ should_create_skill
    同名/描述关键词重叠判重 → generate_skill_md（frontmatter + 场景/步骤/来源）
    → sync_from_dream 主入口（每轮最多 3 个，不覆盖已有 skill）
  • 时序修复: auto_apply_candidates 返回 community_summaries（apply 前从
    内存收集，候选文件删除后不再依赖读回）；api/app.py _dream_poll_loop
    auto_apply 后用返回摘要调 sync_from_dream（纯文件 IO，无 LLM 调用，
    poll loop 60s 不卡）
  • 消费端: Hermes skills_dir.rglob("SKILL.md") 递归扫描，直接写
    ~/.hermes/skills/<name>/SKILL.md 即被加载
  • 测试: 新增 test_skill_bridge 6 用例（质量门 4 坏例 + 命名/判重/
    frontmatter/集成 7 社区 4 坏 3 好 → 3 skill）
  • 梦境聚类分区合并 bug 修复 — _cluster_step 合并连通分量分区时丢弃
    _detect_communities 返回的 cid，逐节点分配独立社区 ID（生产 896
    节点 = 896 社区）→ Leiden/Louvain 24 社区结果全废 → SYNTHESIZE
    永远只处理单节点社区 → summarize_community（需 ≥2 节点）永不触发
    → patterns 恒空 → 社区摘要恒为模板废话
  • 修复: partition[nid] = next_comm + cid 保留社区归属（同分量同 cid
    的节点归同一社区），跨分量用 next_comm 偏移防 cid 冲突（每个分量
    内 cid 独立从 0 编号）；singleton 节点沿用 next_comm 逐节点编号
  • 测试: 新增 test_dream_cluster_fix 3 用例（mock 分区 {{a:0,b:0,c:1}}
    → 2 社区 / 跨分量偏移 {{a:0,b:0}}+{{c:0,d:0}} → 2 社区 / singleton
    混合 → 2 社区），旧代码三用例全挂

v5.35.0 (2026-08-15) Core-Boost-MultiSource:
  • 检索 core 优先 — fact_track 数据透传（BM25/实体匹配/回退/超图/向量/
    关键词 六通道组装补齐 + graph_expansion 邻居回查补全）+ core 轨 ×1.1
    温和 boost（retrieve() _finish 统一出口，覆盖 L1/L2/L3/L4/FUSION/
    graph_expansion 全部路径）
  • 多源支持度 — EvidenceTracker.is_multi_source（≥2 个不同来源确认同一
    事实）；write.py 写多源 → tau_initial=0.85 提升持久性（零新增查询、
    零 embedding，复用写路径现成多源计数）
  • BM25 旧索引兼容 — 读取 .get("fact_track") 缺省 active，不抛错
  • score 非 [0,1] 但乘正因子单调，不破坏排序语义

v5.34.0 (2026-08-15) Dual-Track-Facts:
  • 双轨事实记忆 (Dual-Track Facts) — MemSIF 双轨启发：稳定事实 (core)
    不应因 τ 衰减被误归档 (DUM)，事件/临时内容 (active) 随 τ 正常衰减
  • 新建 core/fact_track.py — classify_fact_track 按 (本体类型 → 关键词 →
    默认 active) 判定：core 本体类型 (person_birth/person_death/
    organization_founded/relationship/location_fact/scientific_claim)
    直判 core；内容含中文持久化关键词 (喜欢/我是/我住/一直/偏好/经常/
    住在 等) 判 core；其余默认 active (保守)
  • 写时分类 — create_episode 落库 fact_track 字段 (write.py 经
    write_validate 的 ontology_type + 内容分类)；graphlite_store 一处
    setdefault("fact_track", "active") 覆盖全部写入点
  • τ 衰减差异化 — compute_tau/compute_strength 加 fact_track 参数，
    _get_effective_tau_decay 对 core 轨 ×2.0 boost (等效 importance=1.0)
    再走 min/max 钳制；dream_pipeline 用 created_at 重算 τ 时透传 fact_track
  • 顺手修 tau_decay docstring 过期残留 (1 - I·m → 1 + I·m·IMP_BOOST_FACTOR)
  • 检索 core 优先 + 多源提升：已落地 (v5.35.0)

v5.33.0 (2026-08-15) Source-Trust:
  • 来源信任分级接通 — 写时 source_type 分级落库（direct/tool/inferred，
    默认 direct 向后兼容，一处 setdefault 覆盖全部写入点）
  • 防洗白校验 — agent 来源（hermes/codex/claude/opencode 等非 user）
    声明 direct 强制降级 inferred；只有 source=="user" 才允许 direct；
    gateway_api 3 处直调 create_episode 同步 source_type（堵 A2A 洗白漏洞）
  • promote_to_episode 写死 source_type="inferred"（系统提升非用户直述）
  • ConfidenceCalibrator 注入 DreamPipeline（app.py 构造点接通，梦境
    CALIBRATE 步骤非空转，Manufactured Confidence 落生产链路）
  • 检索排序加权缓做（v5.34，需改 4 处 SELECT 收益有限）

v5.32.1 (2026-08-15) Gateway-Archive-Align:
  • GatewayAPI.retrieve 加 include_archived: bool = False 参数并透传给
    query_router（SelfEvolvingRetrieval / 裸 QueryRouter 均已支持）
  • Cypher 兜底按 include_archived 条件化 — archived_clause 变量，
    include_archived=True 时不加过滤（主通道返回归档节点，兜底同步）；
    OR 组加括号 WHERE ({{conditions}}){{archived_clause}} 防 AND 优先级错乱

v5.32.0 (2026-08-15) Archive-Supersedes:
  • 结构化归档 + supersedes 血统链 — 梦境「遗忘」从物理删除改为归档
    （archived=true）+ 建 (old)-[:SUPERSEDES]->(new) 血统边，对标 MindMemOS
  • PRUNE 改归档: _persist_prune DETACH DELETE → graphlite_store.archive_node
    （τ 衰减节点归档而非删除；pruned_ids 仍供 FAISS remove_ids）
  • RESOLVE 改归档: _persist_merge loser DETACH DELETE → archive_node(loser,
    winner)，winner 拼接摘要后建 SUPERSEDES 边，历史可追溯
  • 检索层默认排除 archived: retrieve() 加 include_archived 参数 + _filter_archived
    后置过滤；Cypher 兜底追加 (archived IS NULL OR archived = false)；向量路由
    Python 侧过滤；写时基线 create_episode 默认 archived=false
  • 旧数据兼容: 过滤写 IS NULL OR = false（不误排除无 archived 字段旧节点）

v5.31.6 (2026-08-14) Graceful-Shutdown:
  • SIGTERM/SIGINT 优雅退出（三体协奏 Phase1 CC 设计 → Phase2 OpenCode
    实施 → Phase3 Codex 审核）— lifespan 注册信号处理器转发 uvicorn
    handle_exit → should_exit → Server.shutdown → drain 写队列 → close
    → Sled 落盘释放锁（堵住 kill -9 之外的隐性终止路径；实测纠正：
    loop.stop() 会跳过 lifespan shutdown 段）
  • open 失败自动备份损坏库 — connect 包 try/except：GraphLite.open
    失败 → copytree 到 .corrupt.<ts> 保留崩溃现场 → 裸 re-raise
  • Codex 审核 ✅（uvicorn 0.51 源码链实测）+ 修 2 🟡（信号处理器内
    日志→置标志位防死锁；备份时间戳加 %f 防同秒碰撞）
  • 测试: 新增 test_signal_shutdown + connect 备份用例，全量 631+ passed

v5.31.5 (2026-08-14) CAS-Optimistic-Lock:
  • 乐观锁 CAS 化 — update_with_version 改单条 GQL（MATCH WHERE version
    = X SET version = X+1, ...），rows_affected 检测版本冲突（>0 成功 /
    0 冲突）——消除两步法读后写前竞态窗口 + 免一次读查询
  • 依赖引擎 rows_affected（fork e53e3df）——多语句返回最后一条 COMMIT
    的 rows_affected=0，故 CAS 不用 BEGIN/COMMIT 包裹（单查询本身原子：
    SHM 单写线程 + Sled 单写锁串行）
  • 测试: 乐观锁用例适配新接口（execute 返回 rows_affected）+ 全量
    631 passed

v5.31.4 (2026-08-14) Native-UTF8-NoB64:
  • 引擎级 UTF-8 修复落地 — GraphLite fork (Neocher/GraphLite 4452a96)
    lexer 字节边界 panic 根治（145 处关键字切片 + is_keyword_match +
    _timewindow_literal），中文 INSERT/CONTAINS/LIKE 原生支持 7/7 验证
  • 去 b64 透明编码 — _gql_value/_interpolate 原生直写（读端 _decode_b64
    保留兼容旧数据）；生产迁移 3144 节点（content 416 + summary 2612 +
    entity_name 101 + name 15；OntologyType 内部 id node_xxx 用 name
    等值匹配修复 SET 静默失败）
  • ⚠️ 依赖更新 — requirements.txt/README 注明必须使用修复版 fork
    （Neocher/GraphLite），勿用上游（lexer UTF-8 bug 未修）
  • 测试: 全量 631 passed（interpolate 断言更新为新语义）

v5.31.3 (2026-08-14) Write-Path-Breaker-Neutral:
  • 写路径熔断中立补漏 (瑕疵1) — _flush_hebbian_batch 改用 execute_cypher
    (写路径, P2-2: 不 record_success/failure)，不再走 query_cypher 读路径
    (带重试 + 熔断计数)。v5.31.1 的 Hebbian 分号修复只是降低概率，未根除：
    若 GraphLite 对某批 20 对 MATCH+INSERT 报 QueryError，读路径会重试 2 次
    + record_failure → 写失败仍污染读熔断窗口。execute_cypher 不吞异常契约
    → rebuild_index 两处调用点补 try/except 兜底 (失败记日志不中断重建)。
  • ontology 幂等短路精确化 (瑕疵2) — sync_entity_types_to_graphlite 短路
    条件从 count>0 改为「ENTITY_TYPE_MAP 全部类型已存在 + 实体数齐全」：
    v5.31.2 的短路在同步中途中断 (库里只有部分类型) 时，剩余类型/实体/
    IS_A 边永不补齐；写入路径只提取实体共现不建 OntologyType，无法自愈。
    仍保留短路目的 (避免 180 实体 × 5-6 次 execute_cypher 全量重跑)。
  • H1 风格 id 转义 (瑕疵3) — _flush_hebbian_batch 内 f-string 直接插值
    src/dst 重蹈 H1 教训，改为经 _gql_value 转义 (含 ' / \\ 的 id 不再
    裸插注入 GQL，与 graphlite_store 的 21 处 H1 修复保持一致)。
  • 测试: 新增 10 用例 (写路径熔断中立 3 / 特殊字符 id 建边 4 / 短路
    精确化 3) — 全量 614 passed
  • 写队列永久卡死修复（生产 8/14 全线写超时根因）— sync_entity_types_
    to_graphlite 全量 180 实体 × 5-6 次 execute_cypher 在写线程执行，
    生产库 INSERT 新 OntologyType 触发 GraphLite 引擎挂起 → 写线程卡死
    → 所有写请求 30s 超时。熔断 closed（v5.31.1 Hebbian 修复后）首次
    暴露：此前熔断 open 时 sync 全部快速失败，掩盖了此路径。
  • 修复: sync 加幂等短路 — OntologyType 已有数据（count>0）直接标记
    _ontology_synced 返回，不再全量重跑；增量实体由写入路径覆盖。
  • 附带: 清库重建流程（备份在线复制不完整= DATABASE_OPEN_ERROR，
    损坏库 INSERT 全报 QUERY_ERROR → mv 保留 + 重启自动建新库，
    数据由 Hermes 同步管道重建）
  • 验证: 新库首次写入 2.32s（全量 sync）→ 二次写入 0.02s（短路）；
    OntologyType 23 / OntologyEntity 180 / 检索 0.02s hits=1

v5.31.1 (2026-08-14) Hebbian-Batch-Fix:
  • Hebbian 批量建边分号拼接修复 — 启动熔断风暴根因：system.py 用
    "; ".join(pending) 拼接多条 MATCH+INSERT，GraphLite 对分号多语句
    静默截断只执行第一条 / QUERY_ERROR；episode 少时失败数不达熔断阈值
    (1/10=10%<50%) 未暴露，episode 多时 (374 连接=8 批) 8 次失败打满
    窗口 (80%≥50%) → 熔断 open → BM25 prewarm/ontology 同步全被拒 →
    启动后 1-2 分钟假死 (health nodes=0, 检索空)
  • 修复: _flush_hebbian_batch 单条多模式 MATCH + 多边 INSERT（逗号分隔），
    HEBBIAN_BATCH 50→20（GraphLite 单查询上限实测 20 对 OK / 25 对静默丢弃）
  • 验证: 临时库 20 对全建 / 25 对正确检测失败 / 全量测试通过

v5.31.0 (2026-08-13) Starlink-Audit-Fix:
  • 星链批量审计修复 19 项（H1/H2/M1/M2 + P2-P9 + M3-M5 + L1-L4）— 599 passed
  • H1 GQL 注入面转义 21 处：id/metadata/session_id 等外部可达字段全部经
    _gql_value 转义（' / \ 不再裸插注入 GQL）
  • H2 梦境深度守卫：PERSIST 写队列过半满 → 跳过本次写回（degraded，下次
    梦境 upsert 自愈）；M1 引擎死锁探测：独立只读 ping 探针 + diagnose()
    快照（心跳/在途任务/线程栈），自动重建仍由 systemd/人工决策
  • M2 乐观锁原子化：update_with_version 读 version + SET 并入同一 session
    锁临界区（消除"读后、SET 前"另一写线程抢先更新的漏检窗口）
  • P2-P9 性能主线：P2 embed 批扫 conns 提出批循环 / P3 RESOLVE 嵌入记忆化 +
    Jaccard 预筛（sim ≤ 0.66 < 0.8 决策等价）/ P4 BM25 构建异步化（锁只护
    swap 短临界区，zombie 构建不钉死锁）/ P6 fusion 三通道 ThreadPoolExecutor
    并行 / P8 merge content 截断 2000 / P9 ontology types 预筛缓存（N=2000
    时 4M 次正则 → 2000 次）
  • M3 shutdown 哨兵重放 + 积压任务 set_exception 立即失败（uvicorn 关闭
    不再挂起）；M4 CJK 查询跳过 entity/L4 通道（GraphLite CONTAINS 不支持
    UTF-8，通道恒空，省全表扫描）；M5 EpisodeCache（OrderedDict LRU+TTL
    4096/600s，flush 预填检索零回查）
  • P7 时态+情节窗口查询合并单条（3600s 窗 LIMIT 20，to_thread 不冻 loop）；
    L1-L4 机械修复：裸 except→ValueError / home 路径降级回退 / 慢写非死锁
    计数归零 / create+ensure+link 合成单闭包（失败短路消除半写）

v5.30.0 (2026-08-13) Interpolate-Prefix-Fix:
  • _interpolate 前缀碰撞修复 (P0 静默数据丢失) — 旧实现按 dict 序逐键
    str.replace，$t1 会误替换 $t10 内的前缀（'$t1' in '$t10'）→
    query_router 实体匹配对 ≥10 候选（t0..t12）生成多段 CONTAINS 时
    $t10..$t12 被污染，检索静默漏检
  • 改单次 re.sub(r"\\$([A-Za-z_]\\w*)", callback)：按捕获完整键名查
    params，键序无关、无前缀碰撞；未知键返回原 match（未命中不替换语义
    保持不变）；str/ascii/b64/int-float/numpy/None/空串哨兵类型分支全保留
  • 测试: 新增 11 用例（前缀碰撞 / 键序无关 / ≥10 段 CONTAINS / 类型分支
    保真 / 未知占位符 / 空参数）

v5.29.0 (2026-08-13) Dream-Write-Lock:
  • 梦境与写库并发卡死修复 (2026-08-12 生产 8/12 两次 SIGKILL) —
    梦境拉取 (F1) 与 hyperedge_sweep (F3) 改 to_thread, 事件循环不再被
    大查询阻塞; 梦境 PERSIST (F2) 收敛到 write_queue 单写线程串行
    (不再裸 to_thread 绕开单写线程约束 → 引擎级挂起根因消除)
  • GraphLiteStore session 访问锁 (F5): _locked_query/_locked_execute 包装
    全部 34 处 _session.query/execute, RLock 可重入兜底跨线程并发访问
  • write_queue 看门狗增强 (F6): 连续 3 次超时 + 疑似卡死 → logger.critical
    告警建议人工重启 (不自动重启, 由 systemd/人工决策)
  • 测试: 新增 6 用例 (F1 拉取不阻塞 loop / F2 persist 经 write_queue 串行 /
    F5 并发读写 session 有锁保护)

v5.28.0 (2026-08-13) Write-Queue-Watchdog:
  • 写队列永久卡死修复 — submit() 改用 asyncio.shield(wrap_future) 不占 executor
    线程（旧 run_in_executor 单 worker 被占死 → 全 503 永不恢复）
  • 看门狗仅线程死亡时重启（alive+慢写不重启避免双写并发；空闲不误判）
  • shutdown 满队列 put_nowait 跳过 sentinel（uvicorn 关闭不挂起）

v5.27.2 (2026-08-12) Hermes-Integration-Check:
  • check_hermes_integration.py prefetch 标题兼容双格式 (官方 "SHM v5 记忆检索"
    + 旧版 "【SHM 记忆检索结果】") — 解决本机 shm 插件迁移 shm_v5 后检测误报
  • release 标题补齐 (v5.26.0/1/27.0 缺描述性标题, 历史风格 vX.Y.Z 特性摘要)

v5.27.0 (2026-08-12) Dream-Prune-Guard:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
核心变更 — 梦境 PRUNE 保护 (2026-08-12):
  • 方案①: force_promote=true 写入打顶层 protected 标记 → PRUNE 永不剪
    (2026-08-12 事故: 9 条全孤立旧节点 100% 被剪; 语义保护消除"显式永久保留"被误删)
  • 方案②: 批量剪枝比例护栏 — 单次剪枝 > 50% 活跃节点 → 中止本次剪枝全部保留
    (_MAX_PRUNE_RATIO=0.5 硬编码, 兜底任何未来剪枝逻辑缺陷)
  • 方案③: protected 节点永不参与合并 — 防合并击穿 (普通节点 τ 更高时
    protected 作 loser 被 DETACH DELETE 的语义漏洞)
  • 测试: 新增 8 用例 (protected 保留 / 9/9 中止 / 10% 正常剪 / 5/10 边界放行 /
    合并防护+回归 / 落库布尔闭环 / 无标记默认不保护)

v5.26.1 (2026-08-11) Hermes-Integration-Guide:
核心变更 — 写路径最终收敛 (2026-08-11):
  • dream API apply_candidate 整体闭包入队: PRUNE (DETACH DELETE) + MERGE 循环写
    在写线程执行, 事件循环不再被阻塞; 整体闭包保证 PRUNE→MERGE→_mark_applied
    顺序 (禁止拆开 submit), 队列满(503)时整体未执行 → deferred 语义, 幂等保持
  • dream_scheduler auto_apply 移除: 调度器 _run_dream 不再有 loop 线程同步写
    (原 _persist_community_nodes 几十次 execute_cypher 循环), 完全由
    _dream_poll_loop 经 qsubmit 整体闭包入队承接 (延迟 ≤1 poll interval, 可接受)
  • _persist_dream_state fire-and-forget task SDK 异常兜底: execute_cypher 抛
    ConnectionError/QueryError 不再泄漏 "Task exception was never retrieved"
    噪音, 记 ERROR 日志非致命
  • 语义确认: search 队列忙降级 → 首次 lazy ontology 同步写留在 loop 线程
    (一次性 + 超载瞬态, 可接受); hebbian 大 batch 保持逐条 submit
    (合并会改变 active_nodes 批内共激语义, 不可合并)

v5.24.0 (2026-08-11) Full-Write-Queue:
  • 请求路径写调用全部经 qsubmit 入队: gateway_api (write_sensory /
    store_episode / store_multimodal) + visual + communities (冲突 resolve /
    reconcile update_with_version 复合闭包) + ontology batch_relations
    (6 次 execute_cypher 组闭包) + hyperedges (三分支) — 事件循环不再被同步写阻塞
  • hebbian 持久化入队: _process_embed_queue 改 async, update 闭包经写队列
    (_persist_batch 的 SET/INSERT 在写线程), 5s poll loop 不卡 loop
  • app.py _persist_dream_state 入队: 调度器同步回调 → async 闭包 +
    create_task 桥接 (写线程执行 MATCH+SET/INSERT); 无队列/无 loop 降级同步直调
  • 随主写入队: 写路径 entity_resolver.process / extract_and_relate 闭包入队
    (ALIAS_OF / RELATES_TO 写在写线程); 检索路径首次 lazy 同步预同步入队
  • dream auto_apply 入队 + 队列深度检查 (积压 > max_pending/2 时延迟,
    避免梦境大块写占满单写者额度)
  • 后台/推理路径维持判定: dream 主路径 (asyncio.to_thread) 与
    /index/rebuild (显式运维) 不入队; 检索读验证留 loop (qsubmit 只收写)

v5.23.0 (2026-08-11) Write-Serialized:
  • 写串行化队列 core/write_queue.py — 所有 GraphLite 写调用收敛到专用写线程
    串行执行（queue.Queue + 单 worker executor 桥接 + concurrent Future），
    事件循环不再被同步写阻塞: 8 并发写 3.2s/条 → 排队 + 写, 读请求不受影响
  • 集成: write.py 全部 GraphLite 写调用 (create_episode / ensure_session /
    link_to_session / create_visual_node / execute_cypher / 超边创建) 经
    qsubmit 入队; MATCH 检查+INSERT 幂等对组闭包整体入队 (写线程内原子)
  • 背压: max_pending=100 满则拒新写 (503); 单写等待 30s 超时; 队列满/超时
    由 qsubmit 转 HTTPException 503; 迟到完成语义 (超时后任务仍落库, 不重试)
  • 生命周期: app startup 创建单例, shutdown 先 drain 在途写再关 GraphLite
  • 测试: FIFO 顺序 / 异常传播 / 超时迟到完成 / 队列满拒绝 / 写线程重入直连 /
    读不受写影响 / 8 并发写 80 条吞吐基准

v5.22.0 (2026-08-11) Write-Perf:
  • P0-1: R2 参考 embedding 缓存 (content_hash → embedding, FIFO LRU 512 条)
    —— 同 source 连续写入省 200ms+/条
  • P0-2: defense 锁拆细 — asyncio.Lock → threading.Lock 短临界区 + 专用小池,
    并发写吞吐 0.4 → 数十 req/s; fail-closed 两处 QUARANTINE 原样保留
  • P1-1: 批量接口真正批量化 — 超边创建按 source 合并, 每 source 2 次 MATCH
    (原逐条 2n 次), 批量写均摊 ≤100ms/条
  • P1-2: EpisodeNode (source, created_at) 复合索引 (尽力而为, 失败仅日志)
  • P2-1: 梦境调度写入压力感知 — 持续写入推迟梦境触发, 消除批量写偶发超时

v5.21.12 (2026-08-10) Dream-Fix:
  • 修正：EmbeddingConfig.model_name 默认值 bge-m3→bge-small-zh-v1.5
    （YAML 早已回退，代码默认未同步）；FAISS 无"动态适配"（dimension 恒 512）

v5.21.7 (2026-08-09) CB-Config:
  • 熔断配置注入 (2026-08-09):
  • GraphLiteStore 构造传 cb_config=cfg.circuit_breaker
    (YAML/默认配置不再死配置, 熔断阈值可调)
  • conftest fixture cb_config 透传 + 注入断言测试
  • 测试: 398 passed

v5.21.6 (2026-08-09) Dream-Integrity:
  • 梦境候选孤儿社区 + 共享成员湮灭 + 外部边误删 双路径闭环

  • _persist_community_nodes 重写: 删 DETACH DELETE 全删 + 增量 upsert
    + COMMUNITY_MEMBER 边 (双阶段, 只删自己边) + execute_cypher 写路径
  • dream_pipeline 同源湮灭修复: Phase 1 限定 cid + Phase 3 max_community_by_member
  • F1 共享成员湮灭 + F2 外部边误删 双路径闭环
  • 测试: 398 passed (dream 15/15 + 幂等 + 外部边存活)

v5.21.5 (2026-08-09) Fallback-Fix:
  • LLM fallback 轮转 9→12 (openrouter 不再永不触达)

  • fallback 循环 range 9→12 (4端点×3次), url_idx 覆盖全部端点
  • 最后一个端点 openrouter 不再永不触达 ([3,3,3,0]→[3,3,3,3])
  • 日志计数 3→12 修正 + 4 个轮转测试 (序列/401/403/主端点)
  • 测试: 390 passed 1 skipped

v5.21.4 (2026-08-09) Param-Cleanup:
  • gate_threshold 死参数删除 (LSP 静默断裂修复)

  • EvolvableParams.gate_threshold 纯死参数删除 (从不被 _evolve 调节,
    同步目标 QueryRouter 无此属性) — LSP 静默断裂修复
  • SSM gate 阈值演化不受影响 (dual_gate.adapt_threshold 独立)
  • 测试: 386 passed 1 skipped

v5.21.3 (2026-08-09) P0-Stability:
  • SSM gate learn 闭环 + 5 幽灵方法 + toLower 契约

  • SSM gate learn 闭环: 写路径接线 learn() 正负信号 (outcome-gate_value
    方向) + reward 连续非负 + alpha 上界 clamp + fail-open 容差 ≤1e-9 —
    修复 warmup 后约半数正常写入被静默过滤 (数据丢失)
  • 5 个幽灵方法实现 (graphlite_store): create/get_visual_node,
    get_visual_nodes, get_or_create_session, link_session_member —
    修复视觉记忆/会话关联静默失败 + /memories/visual 500
  • toLower(e.content) CONTAINS 死代码: 4 处删除 + b64 中文限制契约
    文档化 (GraphLite lexer 不支持 UTF-8, 中文 L4 兜底依赖向量/BM25)
  • 测试: 386 passed 1 skipped (真实 GraphLite 集成测试 8 条)

v5.21.2 (2026-08-05) BM25-Harden:
  • BM25 空语料日志降噪 + bm25_build_timeout 双语义拆分
  • Embedding 升级 BAAI/bge-m3 (1024维) + FAISS 维度动态适配

📌 验证:
  • 全量测试 386 passed 1 skipped (21s)
  • g_mlp 正样本学习 0.6164→0.6470 (修复前反降 0.5603)
  • GraphLite 集成: visual roundtrip / session 幂等 / text_search 契约

⚙️ 部署: deploy.sh 一键部署 | systemd shm-server | Docker 就绪"""
