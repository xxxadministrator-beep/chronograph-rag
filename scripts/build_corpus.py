from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _find_cjk_font_path(mono: bool = False) -> str | None:
    linux_cjk = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    linux_mono = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ] + linux_cjk
    win_cjk = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    win_mono = ["C:/Windows/Fonts/consola.ttf"] + win_cjk
    candidates = (win_mono + linux_mono) if mono else (win_cjk + linux_cjk)
    for fp in candidates:
        if Path(fp).exists():
            return fp
    return None


# Configure Chinese font for matplotlib on both Windows & Linux (Google Colab Ubuntu)
_cjk_path = _find_cjk_font_path(mono=False)
if _cjk_path:
    try:
        fm.fontManager.addfont(_cjk_path)
        _prop = fm.FontProperties(fname=_cjk_path)
        plt.rcParams["font.sans-serif"] = [_prop.get_name(), "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]
    except Exception:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False


def get_pil_font(size: int = 18, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = _find_cjk_font_path(mono=mono)
    if fp:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def generate_images(assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tiny decorative icon (64x64) -> tests `filtered_small`
    icon = Image.new("RGB", (64, 64), (59, 130, 246))
    d = ImageDraw.Draw(icon)
    d.ellipse([12, 12, 52, 52], fill=(255, 255, 255))
    icon.save(assets_dir / "badge_icon_64.png")

    # 2. Extreme aspect ratio divider banner (960x36, ratio 26.6 > 7.5) -> tests `filtered_aspect`
    banner = Image.new("RGB", (960, 36), (99, 102, 241))
    bd = ImageDraw.Draw(banner)
    for x in range(0, 960, 40):
        bd.rectangle([x, 0, x + 20, 36], fill=(129, 140, 248))
    banner.save(assets_dir / "section_divider_banner.png")

    # 3. Dark Terminal Screenshot 1: Raft Lease Error Log -> tests `ocr_text` route
    # (Contains unique facts ONLY in image pixels: ERR_RAFT_LEASE_4091, clock_drift=487ms, --raft-election-tick=25)
    term1 = Image.new("RGB", (980, 420), (18, 22, 31))
    td1 = ImageDraw.Draw(term1)
    font_m = get_pil_font(20, mono=True)
    font_zh = get_pil_font(20, mono=False)
    lines1 = [
        "[2026-03-14 02:19:44.812] [FATAL] [raft_node.cpp:318] Leader lease expired!",
        "ErrorCode: ERR_RAFT_LEASE_4091 | NodeID: meta-shard-07",
        "Detected NTP clock_drift = 487ms (threshold = 150ms)",
        "Action: StepDown triggered to prevent split-brain stale read.",
        "---------------- 线上紧急修复指令 ----------------",
        "1. 执行 chronyc makestep 强制对齐宿主机时钟源",
        "2. 调整启动参数 --raft-election-tick=25 与 --heartbeat-ms=120",
        "3. 验证指标 raft_lease_valid_ratio 恢复至 99.99%",
    ]
    y = 28
    for ln in lines1:
        f_use = font_zh if any("\u4e00" <= ch <= "\u9fff" for ch in ln) else font_m
        color = (248, 113, 113) if "FATAL" in ln or "ErrorCode" in ln else (167, 243, 208)
        td1.text((32, y), ln, fill=color, font=f_use)
        y += 46
    term1.save(assets_dir / "err_raft_lease_terminal.png")

    # 4. Dark Terminal Screenshot 2: CUDA / ONNX OOM & BF16 Config -> tests `ocr_text` route
    # (Unique facts ONLY in image: ERR_ORT_ARENA_7720, arena_extend_strategy=kSameAsRequested, mem_limit=6144MB)
    term2 = Image.new("RGB", (980, 400), (20, 24, 28))
    td2 = ImageDraw.Draw(term2)
    lines2 = [
        "[ORT-Runtime] Exception code: ERR_ORT_ARENA_7720 (BFCArena OOM)",
        "Peak allocated buffer: 7980 MB > container limit",
        "Fix Config in inference_server.yaml:",
        "  arena_extend_strategy: kSameAsRequested",
        "  gpu_mem_limit_mb: 6144",
        "  enable_gelu_approximation: true",
        "Result: Peak memory dropped from 7980 MB to 4320 MB (-45.8%)",
    ]
    y = 32
    for ln in lines2:
        f_use = font_zh if any("\u4e00" <= ch <= "\u9fff" for ch in ln) else font_m
        color = (251, 191, 36) if "ERR_ORT" in ln else (226, 232, 240)
        td2.text((32, y), ln, fill=color, font=f_use)
        y += 48
    term2.save(assets_dir / "ort_arena_oom_screenshot.png")

    # 5. Dark Terminal Screenshot 3: PostgreSQL WAL Bloat Config -> tests `ocr_text` route
    term3 = Image.new("RGB", (980, 380), (16, 24, 39))
    td3 = ImageDraw.Draw(term3)
    lines3 = [
        "ALERT: pg_wal disk usage 94.2% on db-primary-03 (Code: PG_SLOT_LAG_5503)",
        "Orphan replication slot: debezium_cdc_v1_stale (retained 184 GB WAL)",
        "Emergency SQL & postgresql.conf hardening:",
        "  SELECT pg_drop_replication_slot('debezium_cdc_v1_stale');",
        "  max_slot_wal_keep_size = 4096MB",
        "  wal_compression = zstd",
    ]
    y = 34
    for ln in lines3:
        td3.text((32, y), ln, fill=(147, 197, 253), font=font_m)
        y += 52
    term3.save(assets_dir / "pg_wal_slot_alert.png")

    # 6. Colorful Bar Chart 1: Multimodal Parsing Strategy Latency & Recall -> tests `vlm_chart` route
    fig, ax1 = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    methods = ["全量VLM直出", "纯OCR文本", "分级路由(OCR+VLM)"]
    latencies = [18.6, 1.4, 3.8]
    recalls = [89.2, 64.5, 88.7]
    x_pos = [0, 1, 2]
    bars = ax1.bar([x - 0.18 for x in x_pos], latencies, width=0.34, color=["#ef4444", "#94a3b8", "#10b981"], label="单篇解析耗时(秒)")
    ax1.set_ylabel("单篇平均解析耗时 (秒)", fontsize=12)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(methods, fontsize=12)
    ax1.set_ylim(0, 23)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height()}s", ha="center", fontsize=11, fontweight="bold")

    ax2 = ax1.twinx()
    bars2 = ax2.bar([x + 0.18 for x in x_pos], recalls, width=0.34, color=["#3b82f6", "#f59e0b", "#6366f1"], label="图表问答召回率(%)")
    ax2.set_ylabel("图表问答 Hit@5 (%)", fontsize=12)
    ax2.set_ylim(0, 108)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height()}%", ha="center", fontsize=11, fontweight="bold")

    plt.title("多模态文档解析方案对比：分级路由耗时 3.8s 且召回率达 88.7%", fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(assets_dir / "vlm_routing_benchmark_chart.png")
    plt.close(fig)

    # 7. Colorful Bar Chart 2: Gateway P99 Latency & Peak QPS (Linked by Multi-Hop Note!) -> tests `vlm_chart` route
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=130)
    stages = ["固定窗口v1\n(12000 QPS)", "滑动日志v1.5\n(26000 QPS)", "自适应BBR令牌桶v2\n(48500 QPS)"]
    p99_ms = [142.5, 68.0, 19.4]
    colors = ["#f97316", "#38bdf8", "#22c55e"]
    bars = ax.bar(stages, p99_ms, width=0.45, color=colors)
    ax.set_ylabel("网关转发 P99 延迟 (ms)", fontsize=12)
    ax.set_ylim(0, 170)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3.5, f"P99={b.get_height()}ms", ha="center", fontsize=12, fontweight="bold")
    plt.title("2026Q1核心网关压测：自适应BBR令牌桶峰值 48500 QPS 下 P99 降至 19.4ms", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "gateway_q1_p99_chart.png")
    plt.close(fig)

    # 8. Colorful Architecture Flowchart Diagram: ChronoGraph Async Write-Behind Pipeline -> tests `vlm_chart`
    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=130)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    nodes = [
        (0.4, 2.0, 1.9, 1.2, "#3b82f6", "客户端网关\nEnvoy TLS1.3"),
        (2.9, 2.0, 2.0, 1.2, "#8b5cf6", "Kafka 缓冲队列\nTopic: order-events\n(16 Partitions)"),
        (5.5, 2.0, 2.0, 1.2, "#10b981", "Flink 聚合算子\n窗口=500ms\nWatermark=2s"),
        (8.0, 2.0, 1.7, 1.2, "#f59e0b", "ClickHouse 集群\nReplacingMergeTree"),
    ]
    for x, y_box, w, h, col, label in nodes:
        rect = patches.FancyBboxPatch((x, y_box), w, h, boxstyle="round,pad=0.12", facecolor=col, edgecolor="#1e293b", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y_box + h / 2, label, color="white", ha="center", va="center", fontsize=10.5, fontweight="bold")

    arrows = [(2.35, 2.6, 2.85, 2.6), (4.95, 2.6, 5.45, 2.6), (7.55, 2.6, 7.95, 2.6)]
    for x0, y0, x1, y1 in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=2.5, color="#334155"))

    ax.text(5.0, 4.2, "实时订单风控流式数仓架构图（端到端对账延迟 SLA <= 1.8秒）", ha="center", fontsize=13.5, fontweight="bold", color="#0f172a")
    ax.text(5.0, 0.8, "死信容灾旁路：Flink 解析异常自动路由至 DLQ-Redis-Stream（保留 72 小时）", ha="center", fontsize=11, color="#dc2626", fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "realtime_risk_arch_diagram.png")
    plt.close(fig)

    # 9. Colorful Chart 4: Storage Engine NVMe Random Read IOPS Chart (embedded into PDF!)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=130)
    engines = ["RocksDB-v8\n(BlockCache 4GB)", "Pebble-Go\n(Bloom 10bit)", "LeanStore-NVMe\n(io_uring QD=64)"]
    iops = [185, 210, 462]
    bars = ax.bar(engines, iops, width=0.44, color=["#64748b", "#0ea5e9", "#ec4899"])
    ax.set_ylabel("4KB 随机读吞吐 (K IOPS)", fontsize=12)
    ax.set_ylim(0, 540)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{b.get_height()}K IOPS", ha="center", fontsize=11.5, fontweight="bold")
    plt.title("NVMe SSD 存储引擎压测：LeanStore 在 io_uring QD=64 下达 462K IOPS", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "nvme_storage_iops_chart.png")
    plt.close(fig)


def generate_markdown_notes(corpus_dir: Path) -> None:
    notes_dir = corpus_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)

    notes: List[Tuple[str, str]] = [
        # --- TEMPORAL EVOLUTION PAIR 1: vector_db_engine (2025-02 deprecated vs 2026-03 active) ---
        (
            "向量数据库初版选型记录-2025.md",
            """---
title: 向量数据库初版选型记录-2025
date: "2025-02-12"
topic: vector_db_engine
status: deprecated
superseded_by: 向量检索引擎迁移Qdrant复盘-2026
tags: [RAG, 向量数据库, Chroma]
---
# 向量数据库初版选型记录

## 初期技术方案
2025年2月立项初期，个人知识库选型采用 **Chroma 单机版（SQLite + DuckDB 后端）** 作为唯一向量存储，客户端检索连接超时参数 `vector_query_timeout` 设定为 **30s**，未启用稀疏向量索引，BM25 仅在每次进程启动时全量加载到 Python 内存字典中运行。

## 局限性备忘
当时语料规模不足 5000 块，尚未暴露大规模更新问题。后续压测与迁移过程详见 [[向量检索引擎迁移Qdrant复盘-2026]]。
""",
        ),
        (
            "向量检索引擎迁移Qdrant复盘-2026.md",
            """---
title: 向量检索引擎迁移Qdrant复盘-2026
date: "2026-03-18"
topic: vector_db_engine
status: active
tags: [RAG, Qdrant, 混合检索, 架构演进]
---
# 向量检索引擎迁移Qdrant复盘-2026

![图标](../assets/badge_icon_64.png)

## 废弃旧方案原因与新架构决策
早期笔记 [[向量数据库初版选型记录-2025]] 中的 Chroma 单机方案在 Chunk 规模突破 20 万后出现严重内存抖动且不支持持久化删除热同步，现已**正式废弃**！

2026年3月起生产与本地知识库全面**迁移切换至 Qdrant 本地持久化引擎**，核心现行参数如下：
1. 稠密向量采用 `BGE-M3`（1024 维 Cosine 距离），HNSW 索引构图参数固定为 `ef_construct=192`、`m=24`。
2. 检索客户端连接与查询超时 `vector_query_timeout` 从旧版 30s **收紧至 4.5s**。
3. 配合持久化分段中文分词倒排文件实现秒级增量删除同步，关联缓存淘汰机制参见 [[分层缓存反向索引失效设计-2026]]。
""",
        ),

        # --- TEMPORAL EVOLUTION PAIR 2: gateway_rate_limit (2025-03 deprecated vs 2026-02 active) + MULTI-HOP to Benchmark ---
        (
            "网关限流初版方案-固定窗口.md",
            """---
title: 网关限流初版方案-固定窗口
date: "2025-03-08"
topic: gateway_rate_limit
status: deprecated
superseded_by: 网关限流v2-自适应令牌桶演进
tags: [微服务, 网关, 限流]
---
# 网关限流初版方案-固定窗口

## 2025旧版设计
2025年3月网关采用 **Redis Lua 集中式固定窗口计数器** 限流，全局静态限流阈值写死为 **12000 QPS**，每次请求增加一次跨机房 Redis RTT（约 1.9ms），在整秒边界曾出现双倍突发流量击穿下游订单库的问题。
""",
        ),
        (
            "网关限流v2-自适应令牌桶演进.md",
            """---
title: 网关限流v2-自适应令牌桶演进
date: "2026-02-22"
topic: gateway_rate_limit
status: active
tags: [微服务, 网关, BBR限流, 架构演进]
---
# 网关限流v2-自适应令牌桶演进

![分割条](../assets/section_divider_banner.png)

## 新版架构重构
已彻底**废弃**早期 [[网关限流初版方案-固定窗口]] 中的 Redis 集中式固定窗口方案，于 2026年2月**升级改为“本地滑动窗口预扣 + BBR 自适应令牌桶”双层架构**：
- 节点本地每次向控制面批量申请 `batch_tokens = 500` 个配额，消除 99% 跨网络 Redis 调用；
- 触发自适应过载保护的 CPU 水位阈值设定为 `cpu_load_threshold = 0.82`，触发熔断冷却窗口为 `cooldown_window = 15s`。
- 本次升级后的线上真实峰值吞吐量、错误率及延迟图表完整记录在 [[2026Q1核心网关压测复盘]] 中。
""",
        ),
        (
            "2026Q1核心网关压测复盘.md",
            """---
title: 2026Q1核心网关压测复盘
date: "2026-03-05"
topic: gateway_benchmark_q1
status: active
tags: [压测, P99延迟, 多模态图表]
---
# 2026Q1核心网关压测复盘

## 全链路压测核心结论
针对 [[网关限流v2-自适应令牌桶演进]] 上线后的集群（8 节点 16C32G），我们使用 wrk2 进行了持续 4 小时的混合流量压测：
- 集群稳定承载峰值吞吐量达到 **48500 QPS**，全链路请求异常错误率仅为 **0.012%**（零雪崩击穿）。
- 各代际方案的 P99 转发延迟对比详见下方实测柱状图：

![2026Q1网关压测P99对比图](../assets/gateway_q1_p99_chart.png)
""",
        ),

        # --- TEMPORAL EVOLUTION PAIR 3: llm_kv_cache_quant (2025-04 deprecated vs 2026-04 active) ---
        (
            "大模型推理解码配置-2025春.md",
            """---
title: 大模型推理解码配置-2025春
date: "2025-04-10"
topic: llm_kv_cache_quant
status: deprecated
superseded_by: 推理引擎KV-Cache量化升级记录-2026
tags: [LLM推理, vLLM, KVCache]
---
# 大模型推理解码配置-2025春

## 2025早期部署参数
当时线上推理服务使用 **FP16 全精度存储 KV Cache**，单张 24GB 显卡在 8K 上下文下最大并发序列数 `max_num_seqs` 上限仅为 **16 路**，显存水位常年卡在 96%，频繁触发 Preemption 重计算。
""",
        ),
        (
            "推理引擎KV-Cache量化升级记录-2026.md",
            """---
title: 推理引擎KV-Cache量化升级记录-2026
date: "2026-04-06"
topic: llm_kv_cache_quant
status: active
tags: [LLM推理, FP8量化, PrefixCaching]
---
# 推理引擎KV-Cache量化升级记录-2026

## 2026最新现行生产参数
已**淘汰替换** [[大模型推理解码配置-2025春]] 的 FP16 KV Cache 配置。2026年4月升级至 vLLM v0.9 引擎后：
1. 全面启用 **FP8 E4M3 动态缩放 KV Cache 量化**（配置项 `--kv-cache-dtype fp8_e4m3`）并默认开启 **APC（Automatic Prefix Caching）**；
2. 相同 24GB 显存与 8K 上下文下，单卡最大并发序列数 `max_num_seqs` 从 16 路**大幅提升至 52 路**，PPL 困惑度损失小于 `0.03`。
3. 端侧 CPU/ONNX 推理遇到 BFCArena 显存碎片问题时的排障方案请联动查阅 [[ONNXRuntime内存池排障笔记]]。
""",
        ),

        # --- TEMPORAL EVOLUTION PAIR 4: cache_invalidation_strategy (2025-01 deprecated vs 2026-03 active) ---
        (
            "RAG问答缓存初版TTL方案-2025.md",
            """---
title: RAG问答缓存初版TTL方案-2025
date: "2025-01-20"
topic: cache_invalidation_strategy
status: deprecated
superseded_by: 分层缓存反向索引失效设计-2026
tags: [缓存, Redis, RAG]
---
# RAG问答缓存初版TTL方案-2025

## 被动过期设计
初版系统仅使用单层 Redis 字符串缓存问答结果，完全依赖固定 **TTL = 1800s（30分钟）** 被动过期，没有任何文档关联映射。当用户修改本地 Markdown 笔记后，半小时内重复提问仍会返回旧笔记里的错误过期答案（脏读率达 34%）。
""",
        ),
        (
            "分层缓存反向索引失效设计-2026.md",
            """---
title: 分层缓存反向索引失效设计-2026
date: "2026-03-22"
topic: cache_invalidation_strategy
status: active
tags: [缓存一致性, 反向索引, RAG工程]
---
# 分层缓存反向索引失效设计-2026

## 反向索引主动级联淘汰机制
为彻底根治 [[RAG问答缓存初版TTL方案-2025]] 遗留的 30 分钟脏读缺陷，现已**重构升级**为双层缓存 + 反向索引主动失效架构：
- **L1 精确缓存**（归一化 Query SHA-256，命中耗时 `<0.2ms`）+ **L2 语义向量缓存**（Cosine 相似度阈值严格设为 `0.965`），兜底 TTL 设为 **3600s**。
- **核心一致性保证**：每次写入缓存时同步维护 `Doc_ID -> Set[Cache_Key]` 反向映射集合；一旦 [[双层Hash块级增量同步机制]] 检测到某篇文档发生修改或删除，立即按 `Doc_ID` 级联精准清除所有关联缓存 Key，实现 **0 脏读**。
""",
        ),

        # --- TEMPORAL EVOLUTION PAIR 5: chunking_strategy (2025-05 deprecated vs 2026-03 active) ---
        (
            "文本固定窗口切分实验记录-2025.md",
            """---
title: 文本固定窗口切分实验记录-2025
date: "2025-05-03"
topic: chunking_strategy
status: deprecated
superseded_by: 父子块与标题树切分优化-2026
tags: [RAG, Chunking]
---
# 文本固定窗口切分实验记录-2025

## 早期硬切分方案
2025年5月采用 `RecursiveCharacterTextSplitter` 固定 `chunk_size = 500`、`chunk_overlap = 50` 进行平铺切分，不区分 Markdown 标题层级，导致跨段代码块和表格表头频繁被拦腰截断，多跳问答上下文完整度仅 58%。
""",
        ),
        (
            "父子块与标题树切分优化-2026.md",
            """---
title: 父子块与标题树切分优化-2026
date: "2026-03-12"
topic: chunking_strategy
status: active
tags: [RAG, ParentChild, Markdown解析]
---
# 父子块与标题树切分优化-2026

## 现行结构化父子块方案
已**弃用** [[文本固定窗口切分实验记录-2025]] 的 500 字符平铺硬切分方案，**升级改为“Markdown 标题层级树 + 父子块（Parent-Child Chunking）”**：
- **子块（Child Chunk）**：最大长度 `280 字符`（重叠 `45 字符`），头部强制拼接 `[文档名 > H1 > H2 | 日期]` 面包屑路径用于向量化检索，最大化局部语义聚焦度；
- **父块（Parent Chunk）**：最大长度 `900 字符`，保留完整小节与整张 Markdown 表格；子块命中后按 `parent_id` 去重并向上还原父块喂给 Reranker 与 LLM。
- 针对内嵌图片的分流策略详见 [[多模态图片分级路由策略]]。
""",
        ),

        # --- TEMPORAL EVOLUTION PAIR 6: rpc_serialization (2025-02 deprecated vs 2026-01 active) ---
        (
            "微服务内部通信协议v1-JSON.md",
            """---
title: 微服务内部通信协议v1-JSON
date: "2025-02-18"
topic: rpc_serialization
status: deprecated
superseded_by: 微服务通信迁移gRPC-Protobuf复盘
tags: [RPC, 微服务, 序列化]
---
# 微服务内部通信协议v1-JSON

## 初期 HTTP/1.1 + JSON 方案
2025年初内部检索服务与编排网关之间采用 **HTTP/1.1 短连接 + 标准库 JSON** 传输 1024 维浮点向量数组，单次请求报文体积高达 28KB，平均序列化与反序列化 CPU 耗时为 **4.8ms**。
""",
        ),
        (
            "微服务通信迁移gRPC-Protobuf复盘.md",
            """---
title: 微服务通信迁移gRPC-Protobuf复盘
date: "2026-01-25"
topic: rpc_serialization
status: active
tags: [gRPC, Protobuf, 性能优化]
---
# 微服务通信迁移gRPC-Protobuf复盘

## 2026现行 gRPC 二进制协议
已**全面替换废弃** [[微服务内部通信协议v1-JSON]] 的 HTTP/1.1 JSON 传输方案，于 2026年1月**切换至 gRPC（HTTP/2 多路复用）+ Protobuf v3 `packed float` 编码**：
- 1024 维向量单包体积从 28KB 压缩至 **4.1KB**；
- 序列化与反序列化平均耗时从 4.8ms **下降至 0.42ms**（提速 11.4 倍），KeepAlive 探测间隔配置为 `grpc_keepalive_time_ms = 20000`。
""",
        ),

        # --- MULTIMODAL & MULTI-HOP NOTES ---
        (
            "多模态图片分级路由策略.md",
            """---
title: 多模态图片分级路由策略
date: "2026-03-20"
topic: multimodal_routing
status: active
tags: [多模态, OCR, VLM, 成本优化]
---
# 多模态图片分级路由策略

## 三级分流漏斗设计
为了避免将笔记中所有图片无脑送入大模型导致索引极慢，我们设计了三级分流漏斗：
1. **尺寸与宽高比过滤**：分辨率宽或高 `< 120px` 的装饰图标，或宽高比 `> 7.5:1` 的分割横幅直接丢弃（0 Token 开销）；
2. **高密度文本/终端截图走本地 RapidOCR**：深色终端日志或高密度纯文字截图（识别字符数 `>= 75` 且彩色像素比 `< 0.08`）直接提取空间排序文本；
3. **架构流程图与数据柱状图走 VLM 语义合成**：提取节点拓扑流向与坐标轴数值摘要，并绑定原图 URL。

三种方案在单篇解析耗时与图表问答 Hit@5 上的实测对比详见下图：

![多模态分级路由性能对比图](../assets/vlm_routing_benchmark_chart.png)
""",
        ),
        (
            "双层Hash块级增量同步机制.md",
            """---
title: 双层Hash块级增量同步机制
date: "2026-03-25"
topic: incremental_hash_sync
status: active
tags: [增量索引, SHA256, SQLite]
---
# 双层Hash块级增量同步机制

## 为什么单层文档 Hash 不够用
如果只计算文件级 MD5/SHA-256，当一篇包含 15 张架构图的万字长文仅修改了一个标点符号时，整篇文档的所有段落和图片都会重新触发 Embedding 和 VLM 推理。

## 文件级 + 块级双层差集同步算法
我们在 SQLite 中同时维护 `documents.file_hash`（Level-1）与 `children.chunk_hash`（Level-2）：
1. 扫描目录时若 `file_hash` 未变，耗时 `< 0.5ms` 直接跳过；
2. 若 `file_hash` 变化，重新解析切块并计算新旧 `chunk_hash` 集合差集：
   - `old_hashes - new_hashes`：定点调用 Qdrant `delete` 删除废弃块；
   - `new_hashes & old_hashes`：**100% 原地复用已有向量**，跳过模型推理；
   - `new_hashes - old_hashes`：仅对新增或修改的差异块调用 `BGE-M3` 编码 `upsert`，并联动 [[分层缓存反向索引失效设计-2026]] 清理旧缓存。
""",
        ),
        (
            "Raft元数据集群脑裂排障实录.md",
            """---
title: Raft元数据集群脑裂排障实录
date: "2026-03-15"
topic: raft_troubleshooting
status: active
tags: [分布式一致性, Raft, 线上故障, OCR截图]
---
# Raft元数据集群脑裂排障实录

## 故障背景
2026年3月14日凌晨，分布式配置中心元数据分片发生主节点自动退位告警，伴随上游写入短暂抖动。该集群底层状态机快照存储在 [[NVMe存储引擎选型笔记]] 所描述的高性能存储节点上。

## 终端致命日志与修复参数截图
现场截取的核心报错码、时钟漂移数值以及最终生效的三个修复步骤完整记录在下方值班终端截图中：

![Raft租约过期终端排障截图](../assets/err_raft_lease_terminal.png)
""",
        ),
        (
            "ONNXRuntime内存池排障笔记.md",
            """---
title: ONNXRuntime内存池排障笔记
date: "2026-04-08"
topic: ort_oom_debug
status: active
tags: [ONNXRuntime, 内存优化, 推理排障]
---
# ONNXRuntime内存池排障笔记

## 背景说明
在配合 [[推理引擎KV-Cache量化升级记录-2026]] 部署交叉编码重排器与视觉编码器容器时，遇到了默认幂次扩增内存池（BFCArena）引发的容器 OOM 被杀问题。具体异常代码、YAML 修复配置项与优化后内存峰值见下方终端实录截图：

![ONNXRuntime内存溢出修复截图](../assets/ort_arena_oom_screenshot.png)
""",
        ),
        (
            "PostgreSQL复制槽WAL暴涨事故处理.md",
            """---
title: PostgreSQL复制槽WAL暴涨事故处理
date: "2026-02-28"
topic: pg_wal_incident
status: active
tags: [PostgreSQL, 数据库运维, CDC]
---
# PostgreSQL复制槽WAL暴涨事故处理

## 故障经过与联动影响
下游实时数仓（架构详见 [[实时订单风控流式数仓设计]]）在升级 CDC 消费组时遗留了一个僵尸逻辑复制槽，导致主库磁盘告警。当时的具体告警码、残留复制槽名称及 `postgresql.conf` 加固参数全部保存在下方运维终端截图中：

![PG复制槽磁盘告警处理截图](../assets/pg_wal_slot_alert.png)
""",
        ),
        (
            "实时订单风控流式数仓设计.md",
            """---
title: 实时订单风控流式数仓设计
date: "2026-03-02"
topic: realtime_risk_warehouse
status: active
tags: [Kafka, Flink, ClickHouse, 架构图]
---
# 实时订单风控流式数仓设计

## 业务背景与上游数据源
订单主库通过 CDC 将变更事件推送至流式管线（上游主库复制槽运维规范必须遵守 [[PostgreSQL复制槽WAL暴涨事故处理]] 中的保留上限配置）。

## 全链路拓扑与容灾SLA架构图
网关接入、消息队列分区数、流计算窗口/Watermark 参数、OLAP 表引擎选型以及死信队列保留时长完整定义在下方系统架构图中：

![实时风控流式数仓架构图](../assets/realtime_risk_arch_diagram.png)
""",
        ),
        (
            "NVMe存储引擎选型笔记.md",
            """---
title: NVMe存储引擎选型笔记
date: "2026-03-10"
topic: nvme_storage_note
status: active
tags: [存储引擎, io_uring, RocksDB]
---
# NVMe存储引擎选型笔记

## 核心结论摘要
为支撑 [[Raft元数据集群脑裂排障实录]] 提及的高频元数据状态机快照与向量 Payload 随机点查，我们对比了 RocksDB-v8、Pebble-Go 与基于 `io_uring` 异步轮询的 LeanStore-NVMe。
- 生产环境最终绑定内核参数 `nvme_poll_queues = 8`，单盘写放大系数控制在 `WAF = 1.38`。
- 详细的双栏测试环境规格与跨页延迟分位表格已归档至独立 PDF 报告《分布式存储引擎选型与跨页压测表》。
""",
        ),
        (
            "CRAG低置信度自纠错状态机设计.md",
            """---
title: CRAG低置信度自纠错状态机设计
date: "2026-04-02"
topic: crag_state_machine
status: active
tags: [CRAG, Rerank, 防幻觉]
---
# CRAG低置信度自纠错状态机设计

## 三区间置信度门控规则
基于 `BAAI/bge-reranker-base` 交叉编码器经 Sigmoid 校准后的 Top-1 置信度分数 `S_conf`，在线检索链路划分为三个确定性状态区间：
1. **高置信直通区间（`S_conf >= 0.36`）**：直接进入父块拼装、时序冲突检测与答案生成；
2. **低置信二次检索区间（`0.18 <= S_conf < 0.36`）**：触发一次 Query 同义词/技术实体扩写改写，并将 Dense 与 BM25 召回窗口临时扩大至 **2 倍（Top-24）** 进行二次重排（最多重试 **1 次**，严禁无限循环）；
3. **无答案拒答保护区间（二次重排后仍 `S_conf < 0.18`）**：直接短路大模型自由生成，返回知识库未收录提示，从根源阻断知识库外问题胡编乱造。
""",
        ),
        (
            "双链图谱1-Hop扩散召回算法.md",
            """---
title: 双链图谱1-Hop扩散召回算法
date: "2026-03-28"
topic: wikilink_graph_algo
status: active
tags: [双链笔记, 图谱检索, RRF融合]
---
# 双链图谱1-Hop扩散召回算法

## 轻量化图扩散设计（零 Neo4j 依赖）
个人笔记中存在大量 `[[双链引用]]`，跨文档多跳问题往往只在第一跳笔记中命中查询词，而真正的指标或根因保存在被引用（或反向引用）的邻居笔记里。

我们的三路混合召回权重与衰减公式如下：
- 取首轮稠密检索与 BM25 的前 `graph_seed_top_n = 4` 篇种子文档，在 SQLite `graph_edges` 表中同时执行**正向出边（权重 1.0）**、**反向入边 Backlink（权重 0.92）**与**同主题簇 `topic_key`（权重 0.95）**的一跳扩散，按种子排名施加 `1 / (1 + 0.22 * rank)` 衰减，最多引入 `6` 篇高价值邻居文档；
- 三路结果采用加权 **RRF（倒数秩融合，平滑常数 `k = 60`）** 合并，三路权重固定为 `w_dense = 1.0`、`w_bm25 = 0.85`、`w_graph = 0.75`。
""",
        ),
        (
            "分布式锁Redlock弃用与etcd租约实践.md",
            """---
title: 分布式锁Redlock弃用与etcd租约实践
date: "2026-02-14"
topic: distributed_lock_practice
status: active
tags: [分布式锁, etcd, FencingToken]
---
# 分布式锁Redlock弃用与etcd租约实践

## 强一致互斥锁规范
针对定时全量索引重建与跨进程 Compaction 互斥场景，我们明确禁止使用无 Fencing Token 的 Redis Redlock，统一采用 **etcd v3 Lease 租约 + Revision 单调递增栅栏令牌（Fencing Token）**：
- 锁租约时长设为 `lease_ttl = 15s`，客户端后台续约心跳间隔为 `keepalive_interval = 5s`；
- 每次写共享存储前必须校验 `request_revision >= storage_min_revision`，即使进程发生长达 20 秒的 GC STW 暂停也能 100% 拦截过期主节点的滞后脏写。
""",
        ),
        (
            "FastAPI异步并发与SSE流式背压调优.md",
            """---
title: FastAPI异步并发与SSE流式背压调优
date: "2026-04-12"
topic: fastapi_tuning
status: active
tags: [FastAPI, Python异步, 并发调优]
---
# FastAPI异步并发与SSE流式背压调优

## 阻塞调用隔离规范
在 FastAPI 异步事件循环（uvloop）中直接运行 CPU 密集型的 ONNX 重排或同步 SQLite I/O 会导致 EventLoop 卡顿。线上网关采取以下三项加固参数：
1. 使用专用有界线程池 `anyio.to_thread.run_sync` 隔离 ONNX 推理，线程池上限绑定为 `max_inference_workers = 6`；
2. HTTPX 连接池参数统一设为 `max_connections = 100`、`max_keepalive_connections = 32`；
3. SSE 流式推送队列背压上限设为 `sse_queue_maxsize = 64`，客户端断连超过 `3.0s` 自动触发协程取消回收推理槽位。
""",
        ),
    ]

    for fname, content in notes:
        (notes_dir / fname).write_text(content.strip() + "\n", encoding="utf-8")


def _get_pdf_cjk_fontfile() -> str:
    fp = _find_cjk_font_path(mono=False)
    if fp:
        return fp
    raise FileNotFoundError("No Chinese TTF/TTC font found for PDF generation (install fonts-noto-cjk or fonts-wqy-zenhei on Linux).")


def generate_complex_pdfs(corpus_dir: Path, assets_dir: Path) -> None:
    pdfs_dir = corpus_dir / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    cjk_font = _get_pdf_cjk_fontfile()

    # PDF 1: 2-Column Layout + Vector Grid Table + Embedded Chart!
    doc1 = fitz.open()
    doc1.set_metadata({
        "title": "分布式存储引擎选型与跨页压测表",
        "subject": "date=2026-03-11;topic=nvme_storage_pdf;status=active",
        "keywords": "tags=PDF双栏报告|存储压测|NVMe",
    })
    p1 = doc1.new_page(width=595, height=842)
    p1.insert_font(fontname="zh", fontfile=cjk_font)

    # Spanning Title
    p1.insert_textbox(
        fitz.Rect(40, 32, 555, 85),
        "分布式存储引擎选型与跨页压测表（2026-03-11 技术报告）\n关联笔记：[[NVMe存储引擎选型笔记]] 与 [[Raft元数据集群脑裂排障实录]]",
        fontsize=13.5,
        fontname="zh",
        color=(0.08, 0.12, 0.22),
    )

    # Left Column (x: 40..285)
    left_text = (
        "【一、测试硬件基线与双栏排版验证】\n"
        "本测试在搭载 Intel Xeon 6430 与企业级 PCIe 4.0 NVMe SSD（三星 PM9A3 3.84TB）的裸金属节点上完成。"
        "文件系统统一挂载为 XFS（挂载参数 noatime,nodiratime），关闭透明大页（THP=never），"
        "内核版本固定为 Linux 6.8.12-lts，开启 io_uring SQPOLL 内核线程轮询模式。"
    )
    p1.insert_textbox(fitz.Rect(40, 95, 285, 265), left_text, fontsize=10.2, fontname="zh")

    # Right Column (x: 310..555)
    right_text = (
        "【二、崩溃恢复与尾延迟核心发现】\n"
        "在模拟断电恢复实验中，LeanStore-NVMe 依托并行 ARIES 日志回放机制，100GB 状态机检查点的冷启动恢复时间仅需 4.2 秒，"
        "比 RocksDB-v8（恢复耗时 19.6 秒）快 4.6 倍。同时在混合读写（70%读 + 30%写）场景下，"
        "LeanStore 的 P999 尾延迟稳定在 185 微秒（us），满足金融级元数据分片严苛的 SLA 要求。"
    )
    p1.insert_textbox(fitz.Rect(310, 95, 555, 265), right_text, fontsize=10.2, fontname="zh")

    # Vector Grid Table (so PyMuPDF `page.find_tables()` detects and reconstructs Markdown table!)
    table_data = [
        ["存储引擎名称", "4KB随机读IOPS", "混合读写P999延迟", "100GB崩溃恢复耗时", "空间放大率"],
        ["RocksDB-v8", "185K IOPS", "890 us", "19.6 s", "1.42x"],
        ["Pebble-Go", "210K IOPS", "740 us", "16.1 s", "1.36x"],
        ["LeanStore-NVMe", "462K IOPS", "185 us", "4.2 s", "1.11x"],
    ]
    t_x0, t_y0 = 40, 280
    col_widths = [115, 100, 105, 110, 85]
    row_h = 28
    for r_i, row in enumerate(table_data):
        cx = t_x0
        cy = t_y0 + r_i * row_h
        for c_i, cell in enumerate(row):
            cw = col_widths[c_i]
            rect = fitz.Rect(cx, cy, cx + cw, cy + row_h)
            fill_col = (0.88, 0.92, 0.98) if r_i == 0 else (0.98, 0.99, 1.0)
            p1.draw_rect(rect, color=(0.25, 0.32, 0.45), fill=fill_col, width=0.8)
            p1.insert_textbox(
                fitz.Rect(cx + 4, cy + 5, cx + cw - 4, cy + row_h - 2),
                cell,
                fontsize=9.5,
                fontname="zh",
            )
            cx += cw

    # Embed NVMe Chart PNG inside Page 1 bottom!
    chart_path = assets_dir / "nvme_storage_iops_chart.png"
    if chart_path.exists():
        p1.insert_image(fitz.Rect(75, 420, 520, 680), filename=str(chart_path))

    doc1.save(str(pdfs_dir / "分布式存储引擎选型与跨页压测表.pdf"))
    doc1.close()

    # PDF 2: Two-Column LLM Edge Inference Benchmark Report
    doc2 = fitz.open()
    doc2.set_metadata({
        "title": "2026端侧大模型量化与NPU异构推理评测报告",
        "subject": "date=2026-04-04;topic=edge_llm_pdf;status=active",
        "keywords": "tags=PDF双栏报告|端侧推理|量化",
    })
    p2 = doc2.new_page(width=595, height=842)
    p2.insert_font(fontname="zh", fontfile=cjk_font)

    p2.insert_textbox(
        fitz.Rect(40, 32, 555, 80),
        "2026端侧大模型量化与异构推理评测报告（双栏版 PDF）",
        fontsize=14,
        fontname="zh",
    )
    p2.insert_textbox(
        fitz.Rect(40, 90, 285, 290),
        "【左栏：AWQ-INT4 与 IQ4_XS 精度对比】\n"
        "在 7B/8B 参数量级中文知识问答基准测试中，采用重要性矩阵校准的 IQ4_XS 量化方案相比传统 RTN-INT4，"
        "在代码生成与复杂表格抽取任务上的准确率从 74.2% 提升至 81.9%。首字延迟（TTFT）在启用 Vulkan 核显加速（显存配额 8.8 GiB）后，"
        "1024 Token 输入提示词的预填充（Prefill）速度达到 385 tokens/s。",
        fontsize=10.2,
        fontname="zh",
    )
    p2.insert_textbox(
        fitz.Rect(310, 90, 555, 290),
        "【右栏：投机采样（Eagle-2）解码加速比】\n"
        "引入参数量仅 0.25B 的 Eagle-2 草稿头进行动态树状投机解码后，端侧单批次（Batch=1）自回归生成速度从 18.4 tokens/s "
        "跃升至 41.7 tokens/s（无损加速比 2.27x），草稿平均接受长度（Mean Accepted Tokens）稳定在 3.42 个 Token，"
        "整机功耗控制在 28W 以内。",
        fontsize=10.2,
        fontname="zh",
    )

    table2 = [
        ["量化与加速方案", "模型体积", "1K输入Prefill速度", "Decode生成速度", "中文RAG准确率"],
        ["FP16基准", "15.2 GB", "140 tokens/s", "11.2 tokens/s", "83.1%"],
        ["RTN-INT4", "4.6 GB", "360 tokens/s", "18.4 tokens/s", "74.2%"],
        ["IQ4_XS + Eagle-2", "4.3 GB", "385 tokens/s", "41.7 tokens/s", "81.9%"],
    ]
    t_x0, t_y0 = 40, 320
    col_w2 = [125, 80, 115, 110, 85]
    for r_i, row in enumerate(table2):
        cx = t_x0
        cy = t_y0 + r_i * 28
        for c_i, cell in enumerate(row):
            cw = col_w2[c_i]
            rect = fitz.Rect(cx, cy, cx + cw, cy + 28)
            fill_col = (0.88, 0.95, 0.90) if r_i == 0 else (0.99, 1.0, 0.99)
            p2.draw_rect(rect, color=(0.2, 0.4, 0.3), fill=fill_col, width=0.8)
            p2.insert_textbox(fitz.Rect(cx + 4, cy + 5, cx + cw - 4, cy + 26), cell, fontsize=9.5, fontname="zh")
            cx += cw

    doc2.save(str(pdfs_dir / "2026端侧大模型量化与NPU异构推理评测报告.pdf"))
    doc2.close()


def generate_golden_qa_dataset(eval_dir: Path) -> List[Dict[str, Any]]:
    """
    Builds an 80-item stratified Golden Evaluation Benchmark across 5 realistic categories:
      1. `single_hop` (22 items): Exact error codes, config thresholds, architectural specs.
      2. `multi_hop` (16 items): Cross-note questions requiring 1-Hop `[[WikiLink]]` Graph Expansion (query omits target doc keywords or needs both docs!).
      3. `multimodal` (16 items): Facts living ONLY inside PNG charts/diagrams/terminal screenshots or 2-column PDF tables!
      4. `temporal_conflict` (14 items): Questions on topics that evolved between 2025 (deprecated) and 2026 (active), verifying Latest-Version Top-1 & Conflict Alert!
      5. `unanswerable` (12 items): Out-of-domain engineering questions not in the KB, testing CRAG Refusal Guard!
    """
    eval_dir.mkdir(parents=True, exist_ok=True)

    qa_items: List[Dict[str, Any]] = [
        # ==================== 1. SINGLE-HOP (22) ====================
        {"id": "SH-01", "category": "single_hop", "query": "Qdrant 中 BGE-M3 稠密向量的 HNSW 索引构图参数 ef_construct 和 m 分别设为了多少？", "expected_docs": ["向量检索引擎迁移Qdrant复盘-2026"], "expected_keywords": ["192", "24"]},
        {"id": "SH-02", "category": "single_hop", "query": "新版网关自适应过载保护的 CPU 水位阈值 cpu_load_threshold 和熔断冷却窗口是多少？", "expected_docs": ["网关限流v2-自适应令牌桶演进"], "expected_keywords": ["0.82", "15s"]},
        {"id": "SH-03", "category": "single_hop", "query": "网关本地节点每次向控制面批量申请多少个令牌配额（batch_tokens）？", "expected_docs": ["网关限流v2-自适应令牌桶演进"], "expected_keywords": ["500"]},
        {"id": "SH-04", "category": "single_hop", "query": "开启 FP8 KV Cache 量化时使用的具体启动参数名是什么，PPL 困惑度损失是多少？", "expected_docs": ["推理引擎KV-Cache量化升级记录-2026"], "expected_keywords": ["fp8_e4m3", "0.03"]},
        {"id": "SH-05", "category": "single_hop", "query": "L2 语义向量缓存判定命中的余弦相似度阈值设为了多少？", "expected_docs": ["分层缓存反向索引失效设计-2026"], "expected_keywords": ["0.965"]},
        {"id": "SH-06", "category": "single_hop", "query": "父子块切分策略中，子块最大字符数、重叠字符数以及父块最大字符数分别是多少？", "expected_docs": ["父子块与标题树切分优化-2026"], "expected_keywords": ["280", "45", "900"]},
        {"id": "SH-07", "category": "single_hop", "query": "迁移到 gRPC Protobuf packed float 编码后，1024维向量单包体积压缩到了多大？KeepAlive 间隔是多少？", "expected_docs": ["微服务通信迁移gRPC-Protobuf复盘"], "expected_keywords": ["4.1KB", "20000"]},
        {"id": "SH-08", "category": "single_hop", "query": "多模态图片三级分流漏斗过滤无效小图的最小宽高像素和最大宽高比阈值是多少？", "expected_docs": ["多模态图片分级路由策略"], "expected_keywords": ["120", "7.5"]},
        {"id": "SH-09", "category": "single_hop", "query": "双层 Hash 增量同步在 SQLite 中维护了哪两个字段来区分文件级与块级变更？", "expected_docs": ["双层Hash块级增量同步机制"], "expected_keywords": ["file_hash", "chunk_hash"]},
        {"id": "SH-10", "category": "single_hop", "query": "NVMe 存储节点生产环境绑定的内核参数 nvme_poll_queues 和写放大系数 WAF 是多少？", "expected_docs": ["NVMe存储引擎选型笔记"], "expected_keywords": ["8", "1.38"]},
        {"id": "SH-11", "category": "single_hop", "query": "CRAG 状态机触发低置信度二次检索和无答案拒答的分数阈值分别是多少？", "expected_docs": ["CRAG低置信度自纠错状态机设计"], "expected_keywords": ["0.36", "0.18"]},
        {"id": "SH-12", "category": "single_hop", "query": "触发 CRAG 二次检索时，召回窗口会扩大几倍，最多允许重试几次？", "expected_docs": ["CRAG低置信度自纠错状态机设计"], "expected_keywords": ["2", "1"]},
        {"id": "SH-13", "category": "single_hop", "query": "双链图谱一跳扩散中，正向出边、反向入边 Backlink 和同主题簇的边权重各是多少？", "expected_docs": ["双链图谱1-Hop扩散召回算法"], "expected_keywords": ["1.0", "0.92", "0.95"]},
        {"id": "SH-14", "category": "single_hop", "query": "三路混合检索进行加权 RRF 融合时，平滑常数 k 以及稠密、BM25、图谱三路的权重分别是多少？", "expected_docs": ["双链图谱1-Hop扩散召回算法"], "expected_keywords": ["60", "1.0", "0.85", "0.75"]},
        {"id": "SH-15", "category": "single_hop", "query": "定时索引重建为什么禁用 Redlock，改用 etcd 锁后的 lease_ttl 和续约心跳间隔是多少？", "expected_docs": ["分布式锁Redlock弃用与etcd租约实践"], "expected_keywords": ["Fencing", "15s", "5s"]},
        {"id": "SH-16", "category": "single_hop", "query": "etcd 分布式锁在进程发生 20 秒 GC STW 后靠校验什么条件拦截滞后脏写？", "expected_docs": ["分布式锁Redlock弃用与etcd租约实践"], "expected_keywords": ["request_revision", "storage_min_revision"]},
        {"id": "SH-17", "category": "single_hop", "query": "FastAPI 隔离 ONNX 阻塞推理使用的线程池上限 max_inference_workers 设为了多少？", "expected_docs": ["FastAPI异步并发与SSE流式背压调优"], "expected_keywords": ["6"]},
        {"id": "SH-18", "category": "single_hop", "query": "FastAPI 网关中 HTTPX 连接池的 max_connections 与 max_keepalive_connections 参数是多少？", "expected_docs": ["FastAPI异步并发与SSE流式背压调优"], "expected_keywords": ["100", "32"]},
        {"id": "SH-19", "category": "single_hop", "query": "SSE 流式推送队列的背压上限 sse_queue_maxsize 和断连回收超时时间是多少？", "expected_docs": ["FastAPI异步并发与SSE流式背压调优"], "expected_keywords": ["64", "3.0s"]},
        {"id": "SH-20", "category": "single_hop", "query": "多模态路由判定深色终端或纯文本截图走本地 OCR 的字符数阈值和彩色像素比条件是什么？", "expected_docs": ["多模态图片分级路由策略"], "expected_keywords": ["75", "0.08"]},
        {"id": "SH-21", "category": "single_hop", "query": "双链一跳扩散选取前几篇种子文档（graph_seed_top_n），最多引入几篇邻居文档？", "expected_docs": ["双链图谱1-Hop扩散召回算法"], "expected_keywords": ["4", "6"]},
        {"id": "SH-22", "category": "single_hop", "query": "目录增量扫描时如果文档的 file_hash 未发生变化，单文件跳过耗时在什么量级？", "expected_docs": ["双层Hash块级增量同步机制"], "expected_keywords": ["0.5ms"]},

        # ==================== 2. MULTI-HOP WIKILINK GRAPH (16) ====================
        # Carefully crafted so query anchors on Doc A's concept while requiring linked Doc B to complete the answer!
        {"id": "MH-01", "category": "multi_hop", "query": "网关切换为本地预扣 batch_tokens=500 的双层自适应限流架构后，在关联的集群实测中稳定峰值吞吐量和异常错误率是多少？", "expected_docs": ["网关限流v2-自适应令牌桶演进", "2026Q1核心网关压测复盘"], "expected_keywords": ["48500", "0.012%"]},
        {"id": "MH-02", "category": "multi_hop", "query": "在启用 fp8_e4m3 与 APC 将单卡并发提升到 52 路的同时，配套推理容器若遇到默认幂次内存池 OOM 该把扩展策略改成什么？", "expected_docs": ["推理引擎KV-Cache量化升级记录-2026", "ONNXRuntime内存池排障笔记"], "expected_keywords": ["kSameAsRequested", "6144"]},
        {"id": "MH-03", "category": "multi_hop", "query": "当双层 Hash 差集算法识别出修改文档并更新向量后，下游关联的缓存层是通过什么数据结构联动清理旧问答结果的？", "expected_docs": ["双层Hash块级增量同步机制", "分层缓存反向索引失效设计-2026"], "expected_keywords": ["Doc_ID", "Cache_Key"]},
        {"id": "MH-04", "category": "multi_hop", "query": "迁移到 Qdrant 并将查询超时收紧到 4.5s 的那次架构升级中，配套的缓存淘汰层设定的 L2 语义阈值和兜底 TTL 是多少？", "expected_docs": ["向量检索引擎迁移Qdrant复盘-2026", "分层缓存反向索引失效设计-2026"], "expected_keywords": ["0.965", "3600s"]},
        {"id": "MH-05", "category": "multi_hop", "query": "采用 280 字符子块与 900 字符父块的结构化切分方案里，对于文档内嵌图片的三级分流解析平均单篇耗时是多少秒？", "expected_docs": ["父子块与标题树切分优化-2026", "多模态图片分级路由策略"], "expected_keywords": ["3.8"]},
        {"id": "MH-06", "category": "multi_hop", "query": "支撑 Raft 元数据分片状态机快照的底层存储节点，绑定的 nvme_poll_queues 内核参数和写放大系数 WAF 是多少？", "expected_docs": ["Raft元数据集群脑裂排障实录", "NVMe存储引擎选型笔记"], "expected_keywords": ["8", "1.38"]},
        {"id": "MH-07", "category": "multi_hop", "query": "绑定了 nvme_poll_queues=8 且 WAF=1.38 的存储节点上，3月14日凌晨发生的元数据主节点退位故障报错码是什么？", "expected_docs": ["NVMe存储引擎选型笔记", "Raft元数据集群脑裂排障实录"], "expected_keywords": ["ERR_RAFT_LEASE_4091"]},
        {"id": "MH-08", "category": "multi_hop", "query": "通过 CDC 接入订单主库变更事件的实时风控流式数仓，其上游主库曾因为哪个僵尸复制槽残留导致磁盘告警？", "expected_docs": ["实时订单风控流式数仓设计", "PostgreSQL复制槽WAL暴涨事故处理"], "expected_keywords": ["debezium_cdc_v1_stale"]},
        {"id": "MH-09", "category": "multi_hop", "query": "曾发生 PG_SLOT_LAG_5503 复制槽磁盘告警的那套订单数据库，它推送到下游流式数仓的端到端对账延迟 SLA 和死信保留时长是多少？", "expected_docs": ["PostgreSQL复制槽WAL暴涨事故处理", "实时订单风控流式数仓设计"], "expected_keywords": ["1.8", "72"]},
        {"id": "MH-10", "category": "multi_hop", "query": "早期使用 Chroma 单机版且超时设 30s 的初版方案废弃后，新引擎的 HNSW 参数 ef_construct 和 m 改成了多少？", "expected_docs": ["向量数据库初版选型记录-2025", "向量检索引擎迁移Qdrant复盘-2026"], "expected_keywords": ["192", "24"]},
        {"id": "MH-11", "category": "multi_hop", "query": "早期 Redis Lua 固定窗口 12000 QPS 限流方案被替代后，新版双层限流在 wrk2 4小时混合流量压测下的 P99 延迟降到了多少毫秒？", "expected_docs": ["网关限流初版方案-固定窗口", "网关限流v2-自适应令牌桶演进", "2026Q1核心网关压测复盘"], "expected_keywords": ["19.4"]},
        {"id": "MH-12", "category": "multi_hop", "query": "把初版 30 分钟固定 TTL 造成 34% 脏读的缓存重构之后，上游文档变更检测靠哪两个层级的 Hash 做集合差集？", "expected_docs": ["RAG问答缓存初版TTL方案-2025", "分层缓存反向索引失效设计-2026", "双层Hash块级增量同步机制"], "expected_keywords": ["file_hash", "chunk_hash"]},
        {"id": "MH-13", "category": "multi_hop", "query": "替代了 500 字符平铺硬切分的新版父子块方案中，如何过滤掉文档里无意义的装饰小图标和分割横幅？", "expected_docs": ["文本固定窗口切分实验记录-2025", "父子块与标题树切分优化-2026", "多模态图片分级路由策略"], "expected_keywords": ["120", "7.5"]},
        {"id": "MH-14", "category": "multi_hop", "query": "在 wrk2 持续 4 小时压测测出 0.012% 错误率的那套新版网关架构，触发过载保护的 CPU 水位阈值是多少？", "expected_docs": ["2026Q1核心网关压测复盘", "网关限流v2-自适应令牌桶演进"], "expected_keywords": ["0.82"]},
        {"id": "MH-15", "category": "multi_hop", "query": "解决 ERR_ORT_ARENA_7720 内存峰值问题的配套主推理引擎，在 2026 年 4 月启用了什么 KV Cache 量化格式？", "expected_docs": ["ONNXRuntime内存池排障笔记", "推理引擎KV-Cache量化升级记录-2026"], "expected_keywords": ["fp8_e4m3"]},
        {"id": "MH-16", "category": "multi_hop", "query": "端到端对账延迟 SLA 小于等于 1.8 秒的订单风控流式数仓，其上游 PostgreSQL 主库加固后的 max_slot_wal_keep_size 设为了多少？", "expected_docs": ["实时订单风控流式数仓设计", "PostgreSQL复制槽WAL暴涨事故处理"], "expected_keywords": ["4096MB"]},

        # ==================== 3. MULTIMODAL: CHARTS, SCREENSHOTS & 2-COL PDF TABLES (16) ====================
        {"id": "MM-01", "category": "multimodal", "query": "Raft 元数据主节点租约过期终端截图中显示的报错码（ErrorCode）和 NTP 时钟漂移（clock_drift）具体是多少？", "expected_docs": ["Raft元数据集群脑裂排障实录"], "expected_keywords": ["ERR_RAFT_LEASE_4091", "487ms"]},
        {"id": "MM-02", "category": "multimodal", "query": "Raft 脑裂排障终端截图里调整后的启动参数 --raft-election-tick 和 --heartbeat-ms 分别是多少？", "expected_docs": ["Raft元数据集群脑裂排障实录"], "expected_keywords": ["25", "120"]},
        {"id": "MM-03", "category": "multimodal", "query": "ONNXRuntime BFCArena 内存溢出截图中的异常代码是什么？修复后峰值内存从 7980MB 降到了多少 MB？", "expected_docs": ["ONNXRuntime内存池排障笔记"], "expected_keywords": ["ERR_ORT_ARENA_7720", "4320"]},
        {"id": "MM-04", "category": "multimodal", "query": "ONNXRuntime 排障截图中 inference_server.yaml 配置的 arena_extend_strategy 和 gpu_mem_limit_mb 是什么？", "expected_docs": ["ONNXRuntime内存池排障笔记"], "expected_keywords": ["kSameAsRequested", "6144"]},
        {"id": "MM-05", "category": "multimodal", "query": "PostgreSQL 磁盘告警截图中告警码是什么？僵尸复制槽 debezium_cdc_v1_stale 积压了多少 GB 的 WAL？", "expected_docs": ["PostgreSQL复制槽WAL暴涨事故处理"], "expected_keywords": ["PG_SLOT_LAG_5503", "184"]},
        {"id": "MM-06", "category": "multimodal", "query": "PostgreSQL 复制槽事故截图中加固配置的 max_slot_wal_keep_size 和 wal_compression 参数值是什么？", "expected_docs": ["PostgreSQL复制槽WAL暴涨事故处理"], "expected_keywords": ["4096MB", "zstd"]},
        {"id": "MM-07", "category": "multimodal", "query": "多模态文档解析对比柱状图中，“全量VLM直出”和“分级路由(OCR+VLM)”的单篇耗时与图表问答 Hit@5 分别是多少？", "expected_docs": ["多模态图片分级路由策略"], "expected_keywords": ["18.6", "3.8", "88.7"]},
        {"id": "MM-08", "category": "multimodal", "query": "在 2026Q1 核心网关压测柱状图中，固定窗口v1、滑动日志v1.5 和自适应BBR令牌桶v2 三个阶段的 P99 延迟各是多少毫秒？", "expected_docs": ["2026Q1核心网关压测复盘"], "expected_keywords": ["142.5", "68.0", "19.4"]},
        {"id": "MM-09", "category": "multimodal", "query": "实时订单风控流式数仓架构图中，Kafka 的 Topic 名称和分区数是多少？Flink 聚合窗口与 Watermark 设为了多少？", "expected_docs": ["实时订单风控流式数仓设计"], "expected_keywords": ["order-events", "16", "500ms", "2s"]},
        {"id": "MM-10", "category": "multimodal", "query": "实时订单风控流式数仓架构图里，下游 ClickHouse 使用什么表引擎？Flink 解析异常路由到哪个死信队列并保留多久？", "expected_docs": ["实时订单风控流式数仓设计"], "expected_keywords": ["ReplacingMergeTree", "DLQ-Redis-Stream", "72"]},
        {"id": "MM-11", "category": "multimodal", "query": "根据《分布式存储引擎选型与跨页压测表》PDF 报告，LeanStore-NVMe 的 4KB 随机读 IOPS、混合读写 P999 延迟和 100GB 崩溃恢复耗时是多少？", "expected_docs": ["分布式存储引擎选型与跨页压测表"], "expected_keywords": ["462K", "185", "4.2"]},
        {"id": "MM-12", "category": "multimodal", "query": "分布式存储引擎压测 PDF 表格中，RocksDB-v8 和 Pebble-Go 的 100GB 崩溃恢复耗时与空间放大率分别是多少？", "expected_docs": ["分布式存储引擎选型与跨页压测表"], "expected_keywords": ["19.6", "1.42", "16.1", "1.36"]},
        {"id": "MM-13", "category": "multimodal", "query": "分布式存储引擎选型双栏 PDF 中测试裸金属服务器使用的 CPU 型号、NVMe SSD 型号与 Linux 内核版本是什么？", "expected_docs": ["分布式存储引擎选型与跨页压测表"], "expected_keywords": ["6430", "PM9A3", "6.8.12"]},
        {"id": "MM-14", "category": "multimodal", "query": "《2026端侧大模型量化与异构推理评测报告》PDF 中，IQ4_XS + Eagle-2 方案的模型体积、1K Prefill 速度和 Decode 生成速度各是多少？", "expected_docs": ["2026端侧大模型量化与NPU异构推理评测报告"], "expected_keywords": ["4.3", "385", "41.7"]},
        {"id": "MM-15", "category": "multimodal", "query": "端侧大模型量化评测双栏 PDF 右栏中，Eagle-2 草稿头的参数量、无损加速比和平均接受长度（Mean Accepted Tokens）是多少？", "expected_docs": ["2026端侧大模型量化与NPU异构推理评测报告"], "expected_keywords": ["0.25B", "2.27", "3.42"]},
        {"id": "MM-16", "category": "multimodal", "query": "端侧大模型评测 PDF 表格里，RTN-INT4 与 IQ4_XS+Eagle-2 的中文 RAG 准确率相差多少（各自百分比是多少）？", "expected_docs": ["2026端侧大模型量化与NPU异构推理评测报告"], "expected_keywords": ["74.2%", "81.9%"]},

        # ==================== 4. TEMPORAL VERSION CONFLICT EVOLUTION (14) ====================
        # `expected_latest_doc` MUST rank BEFORE `deprecated_doc`, AND `expect_conflict_alert=True`!
        {"id": "TC-01", "category": "temporal_conflict", "query": "目前我们的个人知识库现行使用的是哪款向量数据库引擎？查询连接超时 vector_query_timeout 配置为多少秒？", "expected_docs": ["向量检索引擎迁移Qdrant复盘-2026"], "deprecated_doc": "向量数据库初版选型记录-2025", "expected_keywords": ["Qdrant", "4.5s"], "expect_conflict": True},
        {"id": "TC-02", "category": "temporal_conflict", "query": "向量检索客户端的超时时间设置和底层引擎选型经历了怎样的调整，现在生效的是哪个？", "expected_docs": ["向量检索引擎迁移Qdrant复盘-2026"], "deprecated_doc": "向量数据库初版选型记录-2025", "expected_keywords": ["Qdrant", "4.5s", "Chroma"], "expect_conflict": True},
        {"id": "TC-03", "category": "temporal_conflict", "query": "现在线上网关现行采用的限流算法架构是什么？还是用 Redis Lua 固定窗口 12000 QPS 吗？", "expected_docs": ["网关限流v2-自适应令牌桶演进"], "deprecated_doc": "网关限流初版方案-固定窗口", "expected_keywords": ["BBR", "自适应令牌桶", "500"], "expect_conflict": True},
        {"id": "TC-04", "category": "temporal_conflict", "query": "请说明当前网关限流方案的具体机制以及它与早期方案的区别。", "expected_docs": ["网关限流v2-自适应令牌桶演进"], "deprecated_doc": "网关限流初版方案-固定窗口", "expected_keywords": ["自适应令牌桶", "固定窗口"], "expect_conflict": True},
        {"id": "TC-05", "category": "temporal_conflict", "query": "当前线上大模型推理服务的 KV Cache 存储精度配置是什么？单张 24GB 显卡在 8K 上下文下最大并发 max_num_seqs 是多少路？", "expected_docs": ["推理引擎KV-Cache量化升级记录-2026"], "deprecated_doc": "大模型推理解码配置-2025春", "expected_keywords": ["FP8", "52"], "expect_conflict": True},
        {"id": "TC-06", "category": "temporal_conflict", "query": "推理服务单卡 24GB 显存的 max_num_seqs 并发路数上限现在是多少，KV Cache 方案做过什么变更？", "expected_docs": ["推理引擎KV-Cache量化升级记录-2026"], "deprecated_doc": "大模型推理解码配置-2025春", "expected_keywords": ["52", "16", "fp8_e4m3"], "expect_conflict": True},
        {"id": "TC-07", "category": "temporal_conflict", "query": "目前 RAG 系统的问答缓存过期时间和失效策略是怎么设计的？修改笔记后还会出现脏读吗？", "expected_docs": ["分层缓存反向索引失效设计-2026"], "deprecated_doc": "RAG问答缓存初版TTL方案-2025", "expected_keywords": ["反向索引", "3600s", "0.965"], "expect_conflict": True},
        {"id": "TC-08", "category": "temporal_conflict", "query": "问答缓存层现在的 TTL 时长和缓存淘汰机制是什么？", "expected_docs": ["分层缓存反向索引失效设计-2026"], "deprecated_doc": "RAG问答缓存初版TTL方案-2025", "expected_keywords": ["3600s", "Doc_ID"], "expect_conflict": True},
        {"id": "TC-09", "category": "temporal_conflict", "query": "现在知识库离线文档切分使用的是什么切块策略和字符长度参数？", "expected_docs": ["父子块与标题树切分优化-2026"], "deprecated_doc": "文本固定窗口切分实验记录-2025", "expected_keywords": ["父子块", "280", "900"], "expect_conflict": True},
        {"id": "TC-10", "category": "temporal_conflict", "query": "Markdown 文档切块的 chunk 大小配置目前是多少，和以前固定 500 字符切分有何不同？", "expected_docs": ["父子块与标题树切分优化-2026"], "deprecated_doc": "文本固定窗口切分实验记录-2025", "expected_keywords": ["280", "900"], "expect_conflict": True},
        {"id": "TC-11", "category": "temporal_conflict", "query": "当前微服务内部传输 1024 维向量采用什么通信协议与序列化方案？单次序列化耗时是多少毫秒？", "expected_docs": ["微服务通信迁移gRPC-Protobuf复盘"], "deprecated_doc": "微服务内部通信协议v1-JSON", "expected_keywords": ["gRPC", "Protobuf", "0.42ms"], "expect_conflict": True},
        {"id": "TC-12", "category": "temporal_conflict", "query": "检索服务与编排网关之间传输向量的报文大小和序列化 CPU 耗时目前是多少？", "expected_docs": ["微服务通信迁移gRPC-Protobuf复盘"], "deprecated_doc": "微服务内部通信协议v1-JSON", "expected_keywords": ["4.1KB", "0.42ms"], "expect_conflict": True},
        {"id": "TC-13", "category": "temporal_conflict", "query": "如果我现在部署这套系统，向量数据库超时参数和内部 RPC 协议应该按哪套最新标准配？", "expected_docs": ["向量检索引擎迁移Qdrant复盘-2026", "微服务通信迁移gRPC-Protobuf复盘"], "deprecated_doc": "向量数据库初版选型记录-2025", "expected_keywords": ["4.5s", "gRPC"], "expect_conflict": True},
        {"id": "TC-14", "category": "temporal_conflict", "query": "请确认现行有效的文档切块粒度与问答缓存失效机制分别是什么？", "expected_docs": ["父子块与标题树切分优化-2026", "分层缓存反向索引失效设计-2026"], "deprecated_doc": "文本固定窗口切分实验记录-2025", "expected_keywords": ["280", "反向索引"], "expect_conflict": True},

        # ==================== 5. UNANSWERABLE OUT-OF-DOMAIN REFUSAL (12) ====================
        {"id": "UA-01", "category": "unanswerable", "query": "在 iOS SwiftUI 开发中如何使用 CoreData 配置 CloudKit 跨设备增量同步冲突策略？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-02", "category": "unanswerable", "query": "以太坊 Solidity 智能合约升级为 EIP-4844 Blob 交易后如何计算最佳 Gas 小费上限？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-03", "category": "unanswerable", "query": "Unity HDRP 渲染管线中开启屏幕空间全局光照 SSGI 时如何修复水面反射噪点？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-04", "category": "unanswerable", "query": "使用 CRISPR-Cas9 进行植物基因敲除实验时的退火引物温度应该设置为多少摄氏度？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-05", "category": "unanswerable", "query": "SAP ERP 财务模块在做月末跨币种合并报表时的汇率折算凭证科目代码是多少？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-06", "category": "unanswerable", "query": "自动驾驶激光雷达与毫米波雷达外参标定中棋盘格靶标的最小摆放距离要求是多少米？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-07", "category": "unanswerable", "query": "Flutter 在鸿蒙 HarmonyOS Next 平台上调用蓝牙低功耗 BLE 广播接口的权限声明怎么写？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-08", "category": "unanswerable", "query": "量子计算超导比特芯片在稀释制冷机 mK 温区下的退相干时间 T1 是多少微秒？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-09", "category": "unanswerable", "query": "量化私募期权做市策略中使用 Black-Scholes 模型校准隐含波动率微笑曲线的参数是什么？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-10", "category": "unanswerable", "query": "5G 核心网 UPF 用户面功能开启 DPDK 巨页内存绑定时的无线基站切换时延是多少？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-11", "category": "unanswerable", "query": "Blender Cycles 渲染器导出 USDZ 骨骼动画到 Apple Vision Pro 时的材质贴图烘焙尺寸上限是多少？", "expected_docs": [], "expect_refusal": True},
        {"id": "UA-12", "category": "unanswerable", "query": "新能源汽车动力电池 BMS 热管理系统中硅碳负极快充析锂保护的截止电压阈值是多少伏？", "expected_docs": [], "expect_refusal": True},
    ]

    out_file = eval_dir / "golden_qa.json"
    out_file.write_text(json.dumps(qa_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return qa_items


def main() -> None:
    corpus_dir = PROJECT_ROOT / "data" / "corpus"
    assets_dir = corpus_dir / "assets"
    eval_dir = PROJECT_ROOT / "data" / "eval"

    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)

    print("[1/3] Rendering real multimodal PNG charts, architecture diagrams, terminal screenshots & noise icons...")
    generate_images(assets_dir)

    print("[2/3] Writing 23 interconnected Markdown technical notes (with [[WikiLinks]] & 6 temporal evolution pairs)...")
    generate_markdown_notes(corpus_dir)

    print("[3/3] Generating 2 complex two-column + vector-table + embedded-chart PDF reports & 80-item Golden QA dataset...")
    generate_complex_pdfs(corpus_dir, assets_dir)
    qa = generate_golden_qa_dataset(eval_dir)

    print(
        f"Done! Corpus ready at {corpus_dir} "
        f"(23 Markdown notes, 2 two-column PDFs, 9 PNG assets) | Golden QA items: {len(qa)}"
    )


if __name__ == "__main__":
    main()
