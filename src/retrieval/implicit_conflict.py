from __future__ import annotations

from datetime import date, datetime
import json
import math
import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple
import jieba

from src.models.schema import ConflictAlert, RetrievalCandidate
from src.retrieval.graph_debias import cosine_similarity

# Strip header/date stamps before numeric claim extraction so document timestamps never create false numeric diffs
DATE_STAMP_RE = re.compile(
    r"(?:19|20)\d{2}[-/年\.][01]?\d(?:[-/月\.][0-3]?\d日?)?|\b(?:19|20)\d{2}年?"
)
HEADER_BRACKET_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")

# Evolution / supersession cues (CN + EN)
EVOLUTION_CUES_CN: Tuple[str, ...] = (
    "废弃", "弃用", "迁移", "替换", "升级", "改为", "重构", "下调", "上调", "收紧", "放宽",
    "修正", "淘汰", "切换至", "切换为", "取代", "不再使用", "不再采用", "移除", "停用", "放弃",
    "替代", "调整为", "改用", "变更为",
)
EVOLUTION_CUES_EN: Tuple[str, ...] = (
    "deprecated", "replaced", "migrated", "switched to", "supersedes", "superseded",
    "no longer", "discontinued", "removed", "dropped", "changed to", "reduced to",
    "increased to", "tightened to", "upgraded to", "instead of", "abandoned", "obsolete",
    "replaced by", "migrated from",
)

# Direct polarity pairs (affirmative vs negative)
POLARITY_POS_RE = re.compile(r"(开启|启用|打开|允许|强制开启|默认开启|\benabled?\b|\ballow(?:ed)?\b|\bactive\b|\bon\b)", re.IGNORECASE)
POLARITY_NEG_RE = re.compile(r"(关闭|禁用|停用|禁止|取消|默认关闭|不再开启|\bdisabled?\b|\bforbid(?:den)?\b|\bdisallowed\b|\bturned\s+off\b)", re.IGNORECASE)

# Mutually exclusive technical architecture slots (used purely on text content, ZERO metadata)
TECH_SLOTS: Dict[str, Tuple[str, ...]] = {
    "vector_db": ("chromadb", "chroma", "qdrant", "milvus", "faiss", "weaviate", "pinecone", "pgvector", "lancedb", "elasticsearch", "opensearch"),
    "quantization": ("fp32", "fp16", "bf16", "fp8", "int8", "int4", "nf4", "awq", "gptq", "q4_k_m", "q8_0", "gguf"),
    "rpc_protocol": ("grpc", "rest", "http/1.1", "http1", "http/2", "http2", "http/3", "quic", "thrift", "graphql", "websocket"),
    "message_queue": ("kafka", "pulsar", "rabbitmq", "rocketmq", "nats", "redpanda"),
    "llm_engine": ("vllm", "sglang", "tensorrt-llm", "trt-llm", "ollama", "llama.cpp", "tgi", "lmdeploy"),
    "consensus": ("raft", "paxos", "multi-paxos", "zab", "gossip", "pbft"),
    "index_algo": ("hnsw", "ivf-pq", "ivf-flat", "ivf_flat", "ivf", "diskann", "scann", "flat"),
    "cache_policy": ("s3-fifo", "w-tinylfu", "tinylfu", "lru", "lfu", "arc", "fifo"),
    "auth_scheme": ("mtls", "oauth2", "oidc", "jwt", "kerberos", "session", "api-key", "rbac", "abac"),
    "serialization": ("protobuf", "flatbuffers", "msgpack", "avro", "json", "yaml"),
    "storage_engine": ("rocksdb", "leveldb", "wiredtiger", "innodb", "clickhouse", "tidb", "postgresql", "postgres", "mysql", "sqlite", "mongodb", "cassandra", "scylladb", "etcd", "zookeeper", "consul", "redis", "dragonfly"),
    "stream_engine": ("flink", "spark streaming", "kafka streams", "risingwave", "storm"),
    "deploy_mode": ("单机", "集群", "分布式", "standalone", "distributed", "cluster", "serverless"),
    "io_mode": ("同步", "异步", "synchronous", "asynchronous"),
}

# Canonical numeric/parameter slots with bilingual keywords
CANONICAL_PARAM_PATTERNS: Dict[str, re.Pattern[str]] = {
    "timeout": re.compile(
        r"(?:读取超时|连接超时|请求超时|租约超时|超时时间|超时阈值|超时|timeout|read_timeout|rpc_timeout|connect_timeout|lease_timeout|ttl|过期时间)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(ms|毫秒|s|sec|seconds?|秒|min|分钟|m|h|小时|天|d)(?![a-zA-Z])",
        re.IGNORECASE,
    ),
    "qps_limit": re.compile(
        r"(?:qps|rps|tps|限流|速率上限|并发上限|吞吐上限|rate_limit|max_qps|max_rps|令牌桶)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(k|万|qps|rps|tps|req/s|次/秒)?",
        re.IGNORECASE,
    ),
    "connections": re.compile(
        r"(?:连接池|最大连接数|连接上限|max_connections|pool_size|conn_pool)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(个|条|k)?",
        re.IGNORECASE,
    ),
    "batch_size": re.compile(
        r"(?:batch_size|批大小|批量大小|批次大小|batch)"
        r"[^。！？.!?\n;；]{0,14}?"
        r"([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
    "latency_sla": re.compile(
        r"(?:p99|p95|p50|延迟上限|延迟阈值|响应延迟|sla|latency|rt)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(ms|毫秒|s|秒|us|微秒|min|分钟)",
        re.IGNORECASE,
    ),
    "memory_limit": re.compile(
        r"(?:显存|内存|vram|memory|heap|缓存容量|cache_size|max_mem)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(kb|mb|gb|tb|gib|mib)",
        re.IGNORECASE,
    ),
    "replicas_shards": re.compile(
        r"(?:副本数|副本|分片数|分片|分区数|replicas?|shards?|partitions?|workers?)"
        r"[^。！？.!?\n;；]{0,14}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(个|份|节点)?",
        re.IGNORECASE,
    ),
    "interval": re.compile(
        r"(?:心跳间隔|心跳|刷盘间隔|同步周期|检查间隔|轮询间隔|checkpoint|heartbeat|interval)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(ms|毫秒|s|秒|min|分钟|h|小时)",
        re.IGNORECASE,
    ),
    "ratio_threshold": re.compile(
        r"(?:错误率|告警阈值|丢包率|命中率|采样率|压缩比|比例|threshold|ratio|error_rate|sample_rate)"
        r"[^。！？.!?\n;；]{0,16}?"
        r"([0-9]+(?:\.[0-9]+)?)\s*(%|％)?",
        re.IGNORECASE,
    ),
    "port": re.compile(
        r"(?:监听端口|服务端口|端口号|端口|port)"
        r"[^。！？.!?\n;；]{0,10}?"
        r"([0-9]{2,5})\b",
        re.IGNORECASE,
    ),
    "chunk_or_topk": re.compile(
        r"(?:top_k|topk|chunk_size|overlap|ef_search|ef_construction|m_param|维度|embedding_dim)"
        r"[^。！？.!?\n;；]{0,12}?"
        r"([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
}

# Generic numeric & categorical key-value extractors (handles Markdown-stripped CN+EN config keys!)
GENERIC_KV_RE = re.compile(
    r"\b([a-z][a-z0-9_]{2,32})\s*"
    r"(?:=|:|：|(?:统一|已|现已|调整|收紧|放宽|变更|更改|修改|升级|下调|上调|切换|设|改|固定|配置|限定|收敛|扩容|缩容){1,4}(?:至|为|成|到)?)\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*(ms|毫秒|s|sec|seconds?|秒|min|分钟|h|小时|天|d|kb|mb|gb|tb|gib|mib|%|％|qps|rps|tps|k|万|个|条|次)?(?![a-zA-Z])",
    re.IGNORECASE,
)

GENERIC_CAT_KV_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*"
    r"(?:=|:|：|(?:统一|已|现已|调整|收紧|放宽|变更|更改|修改|升级|切换|设|改|固定|配置){1,4}(?:至|为|成|到)?)\s*"
    r"([a-z][a-z0-9_\-\.]{1,24})\b",
    re.IGNORECASE,
)

# Mutually exclusive sibling service / environment scopes (guards against near-twin false positives)
SCOPE_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("订单", "支付", "风控", "物流", "库存", "商品", "账户", "结算", "通知", "搜索", "推荐"),
    ("order", "payment", "risk", "logistics", "inventory", "billing", "notification", "search", "recommendation"),
    ("staging", "canary", "dev", "测试环境", "预发", "灰度"),
    ("prod", "production", "生产环境", "线上"),
)

STOPWORDS: Set[str] = {
    "的", "了", "在", "是", "和", "与", "为", "至", "于", "将", "对", "中", "上", "下", "及",
    "采用", "使用", "配置", "设置", "支持", "进行", "通过", "可以", "系统", "服务", "模块", "笔记", "记录",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "into", "over", "use", "using",
}


def _parse_iso_date(d_str: str) -> date:
    try:
        return datetime.strptime(d_str[:10], "%Y-%m-%d").date()
    except Exception:
        return date(2026, 1, 1)


def _normalize_numeric_value(val: float, unit: str, slot: str) -> Tuple[float, str]:
    """Normalizes numeric quantities into a canonical base unit so 30s == 30000ms."""
    u = (unit or "").strip().lower()
    if slot in ("timeout", "latency_sla", "interval") or u in ("ms", "毫秒", "s", "sec", "second", "seconds", "秒", "min", "分钟", "h", "小时", "us", "微秒", "天", "d"):
        if u in ("us", "微秒"):
            return val / 1000.0, "ms"
        if u in ("ms", "毫秒"):
            return val, "ms"
        if u in ("s", "sec", "second", "seconds", "秒"):
            return val * 1000.0, "ms"
        if u in ("min", "分钟", "m"):
            return val * 60000.0, "ms"
        if u in ("h", "小时"):
            return val * 3600000.0, "ms"
        if u in ("天", "d"):
            return val * 86400000.0, "ms"
    if slot == "memory_limit" or u in ("kb", "mb", "gb", "tb", "mib", "gib"):
        if u == "kb":
            return val / 1024.0, "mb"
        if u in ("mb", "mib"):
            return val, "mb"
        if u in ("gb", "gib"):
            return val * 1024.0, "mb"
        if u == "tb":
            return val * 1024.0 * 1024.0, "mb"
    if u in ("k",):
        return val * 1000.0, "count"
    if u == "万":
        return val * 10000.0, "count"
    return val, u or "raw"


def _strip_dates_and_prefix(text: str) -> str:
    cleaned = HEADER_BRACKET_PREFIX_RE.sub("", text.strip())
    # Strip Markdown inline code / emphasis markers so `key` = **value** parses cleanly
    cleaned = cleaned.replace("`", "").replace("**", "").replace("__", "")
    cleaned = DATE_STAMP_RE.sub(" ", cleaned)
    return cleaned


def _extract_tokens(text: str) -> Set[str]:
    low = _strip_dates_and_prefix(text).lower()
    en = {t for t in re.findall(r"[a-z][a-z0-9_\-\.]{1,}", low) if t not in STOPWORDS}
    zh = {t.strip() for t in jieba.lcut_for_search(low) if len(t.strip()) >= 2 and t.strip() not in STOPWORDS}
    return en | zh


def _extract_tech_slots(text: str) -> Dict[str, Set[str]]:
    low = text.lower()
    found: Dict[str, Set[str]] = {}
    for slot, entities in TECH_SLOTS.items():
        hits: Set[str] = set()
        for ent in entities:
            if re.match(r"^[a-z0-9]", ent):
                # Word-boundary aware match for ASCII tech identifiers
                if re.search(rf"(?<![a-z0-9]){re.escape(ent)}(?![a-z0-9])", low):
                    hits.add(ent)
            else:
                if ent in low:
                    hits.add(ent)
        if hits:
            found[slot] = hits
    return found


def _extract_param_claims(text: str) -> Dict[str, List[Tuple[float, str, str]]]:
    """
    Returns {canonical_key: [(normalized_value, canonical_unit, raw_display_str), ...]}.
    """
    cleaned = _strip_dates_and_prefix(text)
    claims: Dict[str, List[Tuple[float, str, str]]] = {}

    for slot, pat in CANONICAL_PARAM_PATTERNS.items():
        for m in pat.finditer(cleaned):
            num_str = m.group(1)
            unit_str = (m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else "") or ""
            try:
                val = float(num_str)
            except ValueError:
                continue
            norm_val, norm_unit = _normalize_numeric_value(val, unit_str, slot)
            disp = f"{num_str}{unit_str}"
            claims.setdefault(slot, []).append((norm_val, norm_unit, disp))

    for m in GENERIC_KV_RE.finditer(cleaned):
        k = m.group(1).lower()
        if k in (
            "http", "https", "date", "year", "version", "chunk", "doc", "parent", "v1", "v2", "v3",
            "timeout", "read_timeout", "rpc_timeout", "connect_timeout", "lease_timeout", "ttl",
            "qps", "rps", "tps", "rate_limit", "max_qps", "max_rps", "max_connections", "pool_size",
            "batch_size", "latency", "p99", "p95", "p50", "vram", "memory", "heap", "cache_size",
            "replicas", "shards", "partitions", "heartbeat", "interval", "threshold", "ratio", "port",
            "top_k", "topk", "chunk_size", "overlap", "embedding_dim",
        ):
            continue
        num_str = m.group(2)
        unit_str = m.group(3) or ""
        try:
            val = float(num_str)
        except ValueError:
            continue
        norm_val, norm_unit = _normalize_numeric_value(val, unit_str, k)
        claims.setdefault(f"kv:{k}", []).append((norm_val, norm_unit, f"{num_str}{unit_str}"))

    return claims


def _extract_cat_kv_claims(text: str) -> Dict[str, Set[str]]:
    """Extracts categorical snake_case key-value assignments (e.g. pool_mode=session vs transaction)."""
    cleaned = _strip_dates_and_prefix(text)
    cat_claims: Dict[str, Set[str]] = {}
    for m in GENERIC_CAT_KV_RE.finditer(cleaned):
        k = m.group(1).lower()
        v = m.group(2).lower()
        if v in ("the", "and", "for", "with", "from", "into", "that", "this", "mode", "config"):
            continue
        cat_claims.setdefault(k, set()).add(v)
    return cat_claims


def _has_disjoint_subject_scope(old_title: str, new_title: str, new_text: str) -> bool:
    """
    Detects whether two notes belong to disjoint sibling services or environments
    (e.g. '订单网关限流' vs '支付网关限流', or staging vs prod) so lexical distractors
    are not falsely flagged as temporal conflicts.
    """
    t_old = old_title.lower()
    t_new = new_title.lower()
    # Service-level disjointness (first two groups)
    for group in SCOPE_GROUPS[:2]:
        old_s = {tok for tok in group if tok in t_old}
        new_s = {tok for tok in group if tok in t_new}
        if old_s and new_s and old_s.isdisjoint(new_s):
            # Unless the newer note explicitly mentions replacing/migrating from the older scope
            if not any(o in new_text.lower() for o in old_s):
                return True
    # Staging vs Prod disjointness
    stg_tokens = SCOPE_GROUPS[2]
    prod_tokens = SCOPE_GROUPS[3]
    old_is_stg = any(t in t_old for t in stg_tokens)
    old_is_prod = any(t in t_old for t in prod_tokens)
    new_is_stg = any(t in t_new for t in stg_tokens)
    new_is_prod = any(t in t_new for t in prod_tokens)
    if (old_is_stg and not old_is_prod and new_is_prod and not new_is_stg) or (
        old_is_prod and not old_is_stg and new_is_stg and not new_is_prod
    ):
        return True
    return False


class ImplicitConflictDetector:
    """
    Zero-Metadata Implicit Cross-Period Conflict Detector for ChronoDebias.

    CRITICAL GUARANTEE:
      Never reads `topic_key`, `version_status`, or `superseded_by` metadata!
      Operates strictly on document text, timestamps (`created_at`), and optional chunk embeddings.

    Pipeline:
      - Step A (Candidate Pair Discovery): finds cross-date document pairs with
        `day_gap >= min_day_gap` (default 14 days) AND
        (`cos(e_old, e_new) >= sim_threshold` (default 0.62) OR high entity/parameter key overlap).
      - Step B (Contradiction Probability Scoring): computes P_contra(c_old, c_new) in [0, 1] via
        pluggable backend:
          (i)   `heuristic`: deterministic CN+EN Structured Claim/Parameter Divergence +
                             Technology-Slot Substitution + Lexical Polarity/Negation NLI scorer
          (ii)  `transformers_nli`: optional neural NLI cross-encoder (if `transformers` installed)
          (iii) `llm`: optional LLM NLI verifier
      - Emits `ConflictAlert(conflict_type="implicit", contradiction_prob=P_contra, conflicting_claims=...)`
        whenever `P_contra >= theta_c` (default 0.55).
    """

    def __init__(
        self,
        min_day_gap: int = 14,
        sim_threshold: float = 0.62,
        theta_c: float = 0.55,
        backend: Literal["heuristic", "transformers_nli", "llm"] = "heuristic",
        nli_model_name: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        llm_client: Optional[Any] = None,
    ) -> None:
        self.min_day_gap = int(min_day_gap)
        self.sim_threshold = float(sim_threshold)
        self.theta_c = float(theta_c)
        self.backend = backend
        self.nli_model_name = nli_model_name
        self.llm_client = llm_client
        self._nli_pipeline = None
        self._nli_init_failed = False

    def _get_nli_pipeline(self):
        if self._nli_pipeline is not None or self._nli_init_failed:
            return self._nli_pipeline
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found]

            self._nli_pipeline = hf_pipeline("text-classification", model=self.nli_model_name)
        except Exception:
            self._nli_init_failed = True
            self._nli_pipeline = None
        return self._nli_pipeline

    @staticmethod
    def _cand_text(c: RetrievalCandidate) -> str:
        body = c.parent_content if c.parent_content else c.child_content
        return f"{c.doc_title}\n{c.header_path}\n{body}".strip()

    @staticmethod
    def _clean_excerpt(text: str, limit: int = 150) -> str:
        one_line = re.sub(r"\s+", " ", text).strip()
        return one_line[:limit] + ("..." if len(one_line) > limit else "")

    def _candidate_pair_affinity(
        self,
        c_old: RetrievalCandidate,
        c_new: RetrievalCandidate,
        vec_sim: Optional[float],
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Step A: Zero-metadata candidate pair discovery.
        Checks semantic cosine similarity OR entity/parameter key overlap (without touching topic_key/status).
        """
        old_text = self._cand_text(c_old)
        new_text = self._cand_text(c_new)

        old_toks = _extract_tokens(old_text)
        new_toks = _extract_tokens(new_text)
        shared_toks = old_toks & new_toks
        tok_jaccard = len(shared_toks) / max(1, len(old_toks | new_toks))
        tok_overlap_min = len(shared_toks) / max(1, min(len(old_toks), len(new_toks)))

        old_title_toks = _extract_tokens(c_old.doc_title)
        new_title_toks = _extract_tokens(c_new.doc_title)
        title_shared = old_title_toks & new_title_toks
        title_overlap = len(title_shared) / max(1, min(len(old_title_toks), len(new_title_toks))) if (old_title_toks and new_title_toks) else 0.0

        old_params = _extract_param_claims(old_text)
        new_params = _extract_param_claims(new_text)
        shared_param_keys = set(old_params.keys()) & set(new_params.keys())

        old_cat_kv = _extract_cat_kv_claims(old_text)
        new_cat_kv = _extract_cat_kv_claims(new_text)
        shared_cat_keys = set(old_cat_kv.keys()) & set(new_cat_kv.keys())

        old_slots = _extract_tech_slots(old_text)
        new_slots = _extract_tech_slots(new_text)
        shared_tech_slots = set(old_slots.keys()) & set(new_slots.keys())

        # Check if newer text directly references an entity from older text (e.g. "废弃 Chroma ... 迁移 Qdrant")
        old_entities = {e for ents in old_slots.values() for e in ents}
        new_entities = {e for ents in new_slots.values() for e in ents}
        shared_entities = old_entities & new_entities

        effective_sim = float(vec_sim) if vec_sim is not None else round(0.55 * tok_overlap_min + 0.45 * tok_jaccard, 4)

        passes_vec = vec_sim is not None and vec_sim >= self.sim_threshold
        passes_structural = (
            ((bool(shared_param_keys) or bool(shared_cat_keys)) and (len(shared_toks) >= 2 or bool(shared_tech_slots) or title_overlap >= 0.25))
            or (bool(shared_tech_slots) and (len(shared_toks) >= 2 or bool(shared_entities) or title_overlap >= 0.25))
            or (len(shared_toks) >= 3 and tok_overlap_min >= 0.25)
            or (title_overlap >= 0.35 and len(shared_toks) >= 2)
        )

        meta = {
            "old_text": old_text,
            "new_text": new_text,
            "shared_toks": shared_toks,
            "tok_jaccard": tok_jaccard,
            "tok_overlap_min": tok_overlap_min,
            "title_shared": title_shared,
            "title_overlap": title_overlap,
            "old_params": old_params,
            "new_params": new_params,
            "shared_param_keys": shared_param_keys,
            "old_cat_kv": old_cat_kv,
            "new_cat_kv": new_cat_kv,
            "shared_cat_keys": shared_cat_keys,
            "old_slots": old_slots,
            "new_slots": new_slots,
            "shared_tech_slots": shared_tech_slots,
            "shared_entities": shared_entities,
            "effective_sim": effective_sim,
        }
        return (passes_vec or passes_structural), effective_sim, meta

    def _score_heuristic(
        self,
        c_old: RetrievalCandidate,
        c_new: RetrievalCandidate,
        meta: Dict[str, Any],
    ) -> Tuple[float, str, str]:
        """
        Step B(i): Deterministic CN+EN Structured Claim/Parameter Divergence +
        Technology-Slot Substitution + Lexical Polarity/Negation NLI Scorer.
        Returns (P_contra, conflicting_claims_summary, inferred_cluster_label).
        """
        old_text = meta["old_text"]
        new_text = meta["new_text"]
        old_low = old_text.lower()
        new_low = new_text.lower()

        claim_diffs: List[str] = []
        inferred_keys: List[str] = []

        # Signal 1: Numeric / Parameter Divergence on shared canonical keys
        param_divergences = 0
        for key in sorted(meta["shared_param_keys"]):
            old_vals = meta["old_params"][key]
            new_vals = meta["new_params"][key]
            # Check if every value in old is matched in new (if so, no conflict on this key)
            best_diff = None
            has_exact_match = False
            for ov, ou, odisp in old_vals:
                for nv, nu, ndisp in new_vals:
                    if ou == nu:
                        rel_diff = abs(nv - ov) / max(abs(ov), abs(nv), 1e-6)
                        if rel_diff < 0.08:
                            has_exact_match = True
                        elif rel_diff >= 0.12:
                            best_diff = (odisp, ndisp, rel_diff)
            if best_diff is not None and not has_exact_match:
                param_divergences += 1
                clean_k = key.replace("kv:", "")
                claim_diffs.append(f"{clean_k}: {best_diff[0]} -> {best_diff[1]}")
                inferred_keys.append(clean_k)

        # Categorical snake_case parameter divergence (e.g. pool_mode: session -> transaction)
        for cat_k in sorted(meta.get("shared_cat_keys", set())):
            ov_set = meta["old_cat_kv"][cat_k]
            nv_set = meta["new_cat_kv"][cat_k]
            if ov_set != nv_set and (nv_set - ov_set):
                param_divergences += 1
                old_disp = "/".join(sorted(ov_set - nv_set or ov_set))
                new_disp = "/".join(sorted(nv_set - ov_set))
                claim_diffs.append(f"{cat_k}: {old_disp} -> {new_disp}")
                inferred_keys.append(cat_k)

        param_score = 0.0
        if param_divergences == 1:
            param_score = 0.44
        elif param_divergences >= 2:
            param_score = 0.58

        # Signal 2: Technology / Architecture Entity Substitution in the same slot
        slot_substitutions = 0
        explicit_old_entity_rejected = False
        for slot in sorted(meta["shared_tech_slots"]):
            o_ents = meta["old_slots"][slot]
            n_ents = meta["new_slots"][slot]
            # Ignore generic single-word overlap if identical set
            if o_ents == n_ents:
                continue
            added_in_new = n_ents - o_ents
            dropped_from_old = o_ents - n_ents
            if added_in_new:
                # Case 2a: clean substitution (old has A, new adopts B without keeping A, OR new mentions replacing A with B)
                if dropped_from_old:
                    slot_substitutions += 1
                    claim_diffs.append(
                        f"{slot}: {'/'.join(sorted(dropped_from_old))} -> {'/'.join(sorted(added_in_new))}"
                    )
                    inferred_keys.append(slot)
                else:
                    # Case 2b: new mentions BOTH old entity A and new entity B (e.g., "废弃 Chroma，迁移切换至 Qdrant")
                    # Verify an evolution/rejection cue appears in new_text
                    if any(cue in new_low for cue in EVOLUTION_CUES_CN) or any(cue in new_low for cue in EVOLUTION_CUES_EN):
                        slot_substitutions += 1
                        explicit_old_entity_rejected = True
                        claim_diffs.append(
                            f"{slot}: {'/'.join(sorted(o_ents))} -> {'/'.join(sorted(added_in_new))}"
                        )
                        inferred_keys.append(slot)

        entity_score = 0.0
        if slot_substitutions == 1:
            entity_score = 0.42
        elif slot_substitutions >= 2:
            entity_score = 0.56

        # Signal 3: Lexical Polarity Flip & Evolution/Supersession Verbs
        matched_evo_cn = [kw for kw in EVOLUTION_CUES_CN if kw in new_low]
        matched_evo_en = [kw for kw in EVOLUTION_CUES_EN if kw in new_low]
        matched_evo = matched_evo_cn + matched_evo_en

        old_pos = bool(POLARITY_POS_RE.search(old_text))
        old_neg = bool(POLARITY_NEG_RE.search(old_text))
        new_pos = bool(POLARITY_POS_RE.search(new_text))
        new_neg = bool(POLARITY_NEG_RE.search(new_text))
        polarity_flip = (old_pos and not old_neg and new_neg and not new_pos) or (
            old_neg and not old_pos and new_pos and not new_neg
        )
        if polarity_flip:
            claim_diffs.append("polarity: enabled/active <-> disabled/off")

        polarity_score = 0.0
        if polarity_flip:
            polarity_score += 0.42
        if matched_evo:
            # Stronger boost if newer note explicitly mentions an entity from the older note alongside evolution cues
            if explicit_old_entity_rejected or (meta["shared_entities"] and any(e in new_low for e in meta["shared_entities"])):
                polarity_score += 0.28
            else:
                polarity_score += 0.20

        # Guard: if NO concrete divergence, substitution, polarity flip, or explicit rejection of old entity exists,
        # keep P_contra strictly low so compatible notes on the same topic never trigger false conflicts!
        has_concrete_conflict = (
            param_divergences > 0
            or slot_substitutions > 0
            or polarity_flip
            or (bool(matched_evo) and bool(meta["shared_entities"]) and meta["title_overlap"] >= 0.3)
        )
        if not has_concrete_conflict:
            return 0.12, "", ""

        # Signal 4: Topic affinity calibration bonus (ensures high similarity pairs with concrete diffs pass cleanly)
        sim = float(meta["effective_sim"])
        affinity_bonus = 0.0
        if sim >= 0.62 or meta["tok_overlap_min"] >= 0.35 or meta["title_overlap"] >= 0.35:
            affinity_bonus = 0.16
        elif sim >= 0.35 or len(meta["shared_toks"]) >= 3:
            affinity_bonus = 0.10
        elif len(meta["shared_toks"]) >= 1:
            affinity_bonus = 0.05

        # Guard against near-twin disjoint services / environments (e.g. "订单网关" vs "支付网关", staging vs prod)
        scope_penalty = 0.0
        if _has_disjoint_subject_scope(c_old.doc_title, c_new.doc_title, new_text):
            scope_penalty = 0.42

        raw_prob = param_score + entity_score + polarity_score + affinity_bonus - scope_penalty
        p_contra = round(min(0.99, max(0.0, raw_prob)), 4)

        dedup_diffs = list(dict.fromkeys(claim_diffs))
        summary = "; ".join(dedup_diffs[:4]) if dedup_diffs else (
            f"evolution_cues: {'/'.join(matched_evo[:3])}" if matched_evo else ""
        )
        inferred_label = inferred_keys[0] if inferred_keys else (
            sorted(meta["title_shared"])[0] if meta["title_shared"] else "implicit_pair"
        )
        return p_contra, summary, inferred_label

    def _score_transformers_nli(
        self,
        c_old: RetrievalCandidate,
        c_new: RetrievalCandidate,
    ) -> Optional[float]:
        pipe = self._get_nli_pipeline()
        if pipe is None:
            return None
        try:
            premise = (c_old.parent_content or c_old.child_content)[:512]
            hypothesis = (c_new.parent_content or c_new.child_content)[:512]
            out = pipe({"text": premise, "text_pair": hypothesis}, top_k=None)
            for item in out:
                if "contra" in str(item.get("label", "")).lower():
                    return round(float(item["score"]), 4)
        except Exception:
            return None
        return None

    def _score_llm_nli(
        self,
        c_old: RetrievalCandidate,
        c_new: RetrievalCandidate,
    ) -> Optional[Tuple[float, str]]:
        if self.llm_client is None:
            return None
        sys_p = (
            "You are a temporal contradiction detector. Given an OLDER technical note and a NEWER technical note, "
            "determine whether the NEWER note contradicts, supersedes, or changes concrete configs/parameters/architecture "
            "stated in the OLDER note. Output ONLY valid JSON: "
            '{"contradiction_prob": 0.0_to_1.0, "conflicting_claims": "concise diff string"}.'
        )
        usr_p = (
            f"[OLDER ({c_old.created_at}) {c_old.doc_title}]\n{(c_old.parent_content or c_old.child_content)[:500]}\n\n"
            f"[NEWER ({c_new.created_at}) {c_new.doc_title}]\n{(c_new.parent_content or c_new.child_content)[:500]}"
        )
        try:
            raw = self.llm_client.chat(sys_p, usr_p, max_tokens=100, temperature=0.0)
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            prob = min(1.0, max(0.0, float(parsed.get("contradiction_prob", 0.0))))
            claims = str(parsed.get("conflicting_claims", "")).strip()[:180]
            return round(prob, 4), claims
        except Exception:
            return None

    def score_pair(
        self,
        c_old: RetrievalCandidate,
        c_new: RetrievalCandidate,
        vec_sim: Optional[float] = None,
    ) -> Tuple[float, str, str, float]:
        """
        Scores contradiction probability P_contra(c_old, c_new) in [0, 1].
        Returns (p_contra, conflicting_claims, inferred_label, effective_sim).
        """
        _, effective_sim, meta = self._candidate_pair_affinity(c_old, c_new, vec_sim)
        h_prob, h_claims, h_label = self._score_heuristic(c_old, c_new, meta)

        if self.backend == "transformers_nli":
            nli_prob = self._score_transformers_nli(c_old, c_new)
            if nli_prob is not None:
                blended = round(0.6 * nli_prob + 0.4 * h_prob, 4)
                return blended, h_claims, h_label, effective_sim
        elif self.backend == "llm":
            llm_res = self._score_llm_nli(c_old, c_new)
            if llm_res is not None:
                l_prob, l_claims = llm_res
                return l_prob, (l_claims or h_claims), h_label, effective_sim

        return h_prob, h_claims, h_label, effective_sim

    def detect(
        self,
        candidates: List[RetrievalCandidate],
        chunk_vectors: Optional[Dict[str, List[float]]] = None,
        anchor_chunk_ids: Optional[Set[str]] = None,
    ) -> List[ConflictAlert]:
        """
        Discovers and scores implicit cross-period conflicts across retrieved candidates
        using ZERO `topic_key` and ZERO `version_status` metadata.
        """
        if len(candidates) < 2:
            return []

        # Deduplicate by doc_id keeping the highest-ranked chunk per document (preferring anchors)
        doc_best: Dict[str, RetrievalCandidate] = {}
        for c in candidates:
            if c.doc_id not in doc_best:
                doc_best[c.doc_id] = c
            elif anchor_chunk_ids and c.chunk_id in anchor_chunk_ids and doc_best[c.doc_id].chunk_id not in anchor_chunk_ids:
                doc_best[c.doc_id] = c

        unique_docs = list(doc_best.values())
        if len(unique_docs) < 2:
            return []

        alerts: List[ConflictAlert] = []
        vecs = chunk_vectors or {}
        max_ce = max((float(c.rerank_raw_score) for c in unique_docs), default=0.0)
        rel_floor = max(0.15, 0.30 * max_ce) if max_ce > 0.0 else 0.0

        for i in range(len(unique_docs)):
            for j in range(i + 1, len(unique_docs)):
                ca = unique_docs[i]
                cb = unique_docs[j]

                if anchor_chunk_ids is not None:
                    if ca.chunk_id not in anchor_chunk_ids and cb.chunk_id not in anchor_chunk_ids:
                        continue

                # Ignore pairs where BOTH chunks are irrelevant low-confidence tail noise for the current query
                if rel_floor > 0.0 and max(float(ca.rerank_raw_score), float(cb.rerank_raw_score)) < rel_floor:
                    continue

                da = _parse_iso_date(ca.created_at)
                db = _parse_iso_date(cb.created_at)
                if da <= db:
                    c_old, c_new = ca, cb
                    day_gap = (db - da).days
                else:
                    c_old, c_new = cb, ca
                    day_gap = (da - db).days

                if day_gap < self.min_day_gap:
                    continue

                vec_sim: Optional[float] = None
                if c_old.chunk_id in vecs and c_new.chunk_id in vecs:
                    vec_sim = round(cosine_similarity(vecs[c_old.chunk_id], vecs[c_new.chunk_id]), 4)

                is_pair, effective_sim, meta = self._candidate_pair_affinity(c_old, c_new, vec_sim)
                if not is_pair:
                    continue

                if self.backend == "heuristic":
                    p_contra, claims, inferred_label = self._score_heuristic(c_old, c_new, meta)
                else:
                    p_contra, claims, inferred_label, effective_sim = self.score_pair(c_old, c_new, vec_sim)

                if p_contra < self.theta_c:
                    continue

                reason_parts = [
                    f"零元数据隐式冲突检测(P_contra={p_contra:.2f} >= {self.theta_c:.2f})",
                    f"跨期 {day_gap} 天",
                ]
                if claims:
                    reason_parts.append(f"差异声明: {claims}")

                alerts.append(
                    ConflictAlert(
                        topic_key=f"implicit:{inferred_label}" if inferred_label else "implicit:conflict",
                        older_doc_title=c_old.doc_title,
                        older_date=c_old.created_at,
                        older_chunk_id=c_old.chunk_id,
                        older_excerpt=self._clean_excerpt(c_old.parent_content or c_old.child_content),
                        newer_doc_title=c_new.doc_title,
                        newer_date=c_new.created_at,
                        newer_chunk_id=c_new.chunk_id,
                        newer_excerpt=self._clean_excerpt(c_new.parent_content or c_new.child_content),
                        conflict_reason="；".join(reason_parts),
                        conflict_type="implicit",
                        contradiction_prob=p_contra,
                        conflicting_claims=claims,
                        semantic_similarity=round(effective_sim, 4),
                        day_gap=day_gap,
                    )
                )

        alerts.sort(key=lambda a: (a.contradiction_prob, a.day_gap), reverse=True)
        return alerts
