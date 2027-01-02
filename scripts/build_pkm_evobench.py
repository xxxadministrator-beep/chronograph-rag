from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # type: ignore

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")


def _normalize_doc_key(name: str) -> str:
    clean = Path(name).stem.strip().lower()
    clean = re.sub(r"[\s_\-]+", "", clean)
    return clean


def _find_cjk_font_path(mono: bool = False) -> Optional[str]:
    linux_cjk = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    linux_mono = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ] + linux_cjk
    win_cjk = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    win_mono = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ] + win_cjk
    candidates = (win_mono + linux_mono) if mono else (win_cjk + linux_cjk)
    for fp in candidates:
        if Path(fp).exists():
            return fp
    return None


_CJK_FONT_PATH = _find_cjk_font_path(mono=False)
if _CJK_FONT_PATH:
    try:
        fm.fontManager.addfont(_CJK_FONT_PATH)
        _prop = fm.FontProperties(fname=_CJK_FONT_PATH)
        plt.rcParams["font.sans-serif"] = [
            _prop.get_name(), "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"
        ]
    except Exception:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False


def get_pil_font(size: int = 21, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = _find_cjk_font_path(mono=mono)
    if fp:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def assign_degree_bucket(deg: int) -> str:
    if deg > 10:
        return ">10"
    if deg >= 6:
        return "6-10"
    if deg >= 3:
        return "3-5"
    if deg >= 1:
        return "1-2"
    return "0"


# ==============================================================================
# PART 1: 24 REALISTIC MULTIMODAL PNG ASSETS (4 Noise + 8 Dark Terminals + 6 Charts + 6 Diagrams)
# ==============================================================================

def _render_dark_terminal(out_path: Path, title_bar: str, lines: List[str]) -> None:
    all_lines = [title_bar] + list(lines)
    width = 900
    height = 80 + len(all_lines) * 52
    img = Image.new("RGB", (width, height), (14, 18, 26))
    draw = ImageDraw.Draw(img)
    # Segoe UI / Tahoma at 24px on 900px canvas achieves 100% RapidOCR accuracy on underscores and O/0
    font_mono = get_pil_font(24, mono=True)
    font_cjk = get_pil_font(23, mono=False)

    y = 28
    for ln in all_lines:
        has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in ln)
        f_use = font_cjk if has_zh else font_mono
        draw.text((24, y), ln, fill=(245, 248, 255), font=f_use)
        y += 52
    img.save(out_path)


def generate_all_images(assets_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Generates 24 deterministic PNG assets:
      - 4 decorative/noise images (2 small icons <120px, 2 extreme-aspect banners >7.5:1)
      - 8 dark terminal OCR screenshots (facts live ONLY inside image pixels!)
      - 6 colorful benchmark bar charts (VLM/chart route)
      - 6 colorful architecture flow diagrams (VLM/chart route)
    Returns asset metadata manifest for audit & QA verification.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Dict[str, Any]] = {}

    # --- A. 4 Noise / Filter Assets ---
    for fname, size, rgb in [
        ("icon_badge_64.png", (64, 64), (59, 130, 246)),
        ("icon_status_80.png", (80, 80), (16, 185, 129)),
    ]:
        ic = Image.new("RGB", size, rgb)
        dr = ImageDraw.Draw(ic)
        pad = size[0] // 5
        dr.ellipse([pad, pad, size[0] - pad, size[1] - pad], fill=(255, 255, 255))
        ic.save(assets_dir / fname)
        manifest[fname] = {"expected_route": "filtered_small", "size": list(size)}

    for fname, size, c1, c2 in [
        ("divider_blue_960x32.png", (960, 32), (79, 70, 229), (129, 140, 248)),
        ("divider_slate_1000x36.png", (1000, 36), (51, 65, 85), (100, 116, 139)),
    ]:
        bn = Image.new("RGB", size, c1)
        dr = ImageDraw.Draw(bn)
        for x in range(0, size[0], 40):
            dr.rectangle([x, 0, x + 20, size[1]], fill=c2)
        bn.save(assets_dir / fname)
        manifest[fname] = {"expected_route": "filtered_aspect", "size": list(size)}

    # --- B. 8 Dark Terminal Screenshots (ocr_text route) ---
    terminals = [
        (
            "term_raft_lease_panic.png",
            "ops@meta-shard-07: /var/log/raft_node.log",
            [
                "[2026-03-14 02:19:44] [FATAL] Leader lease expired",
                "ErrorCode: ERR_RAFT_LEASE_4091 | Term: 1842",
                "Detected NTP clock_drift = 487ms (max_allowed = 150ms)",
                "Action: StepDown triggered to prevent split-brain",
                "Fix 1: chronyc makestep && systemctl restart chronyd",
                "Fix 2: --raft-election-tick=25 --heartbeat-ms=120",
                "SLA: raft_lease_valid_ratio restored to 99.99%",
            ],
        ),
        (
            "term_ort_arena_oom.png",
            "ops@rerank-gpu-04: /var/log/onnx_runtime.err",
            [
                "[ORT-Runtime] ExceptionCode: ERR_ORT_ARENA_7720",
                "Peak allocated memory: 7980 MB > cgroup limit",
                "Patch in inference_server.yaml:",
                "  arena_extend_strategy: kSameAsRequested",
                "  gpu_mem_limit_mb: 6144",
                "  intra_op_num_threads: 8",
                "Result: peak memory dropped to 4320 MB",
            ],
        ),
        (
            "term_pg_wal_bloat.png",
            "dba@db-primary-03: psql -c pg_replication_slots",
            [
                "ALERT: pg_wal disk usage 94.2% on db-primary-03",
                "AlertCode: PG_SLOT_LAG_5503",
                "Orphan slot: debezium_cdc_v1_stale (retained 184 GB WAL)",
                "SQL: SELECT pg_drop_replication_slot(debezium_cdc_v1_stale);",
                "Hardening postgresql.conf:",
                "  max_slot_wal_keep_size = 4096MB",
                "  wal_compression = zstd",
            ],
        ),
        (
            "term_vllm_nccl_hang.png",
            "mlops@llm-node-12: /var/log/vllm_worker.log",
            [
                "[vLLM-TP4] [FATAL] AllReduce collective hang detected",
                "ErrorCode: ERR_NCCL_WATCHDOG_8814",
                "Device: mlx5_0 | tensor_parallel_size = 4",
                "Applied ENV Patch in vllm-deploy.yaml:",
                "  NCCL_IB_TIMEOUT = 22",
                "  TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC = 180",
                "  NCCL_ASYNC_ERROR_HANDLING = 1",
                "Result: TP4 cluster uptime 42 days without reset",
            ],
        ),
        (
            "term_ebpf_verifier_reject.png",
            "netops@k8s-edge-09: cilium-agent bpf prog load",
            [
                "[Cilium-BPF] [ERROR] Verifier rejected cil_from_lxc",
                "ErrorCode: ERR_BPF_COMPLEXITY_3109",
                "Verifier: insns_processed = 1048576 (limit hit)",
                "Hardening sysctl and cilium-config ConfigMap:",
                "  bpf_jit_harden = 1",
                "  cilium_ct_global_tcp_max = 524288",
                "  enable_bpf_masquerade = true",
                "Result: verified at 382410 insns, load time 195ms",
            ],
        ),
        (
            "term_kafka_isr_shrink.png",
            "sre@kafka-broker-05: /var/log/kafka/server.log",
            [
                "[Kafka-Broker-05] [ALERT] Partition ISR shrink storm",
                "ErrorCode: ERR_KAFKA_ISR_6204",
                "Follower fetch delay peaked at 18400ms on flush",
                "Updated server.properties across 5 brokers:",
                "  replica.lag.time.max.ms = 15000",
                "  min.insync.replicas = 2",
                "  unclean.leader.election.enable = false",
                "Result: Zero under-replicated partitions in 72h",
            ],
        ),
        (
            "term_k8s_coredns_conntrack.png",
            "sre@k8s-worker-21: dmesg | grep nf_conntrack",
            [
                "[Kernel-Net] [ALERT] nf_conntrack table full",
                "ErrorCode: ERR_NF_CONNTRACK_5192",
                "Current table count: 131072 / 131072 (100% full)",
                "Applied node sysctl and pod dnsConfig fix:",
                "  nf_conntrack_max = 524288",
                "  dns_ndots_option = 2",
                "  resolver_flag = single-request-reopen",
                "Result: CoreDNS P99 latency dropped to 3.4ms",
            ],
        ),
        (
            "term_tikv_coprocessor_oom.png",
            "dba@tikv-store-08: /var/log/tikv.log",
            [
                "[TiKV-Copr] [FATAL] Coprocessor worker OOM killed",
                "ErrorCode: ERR_TIKV_COPR_9043",
                "Full-table scan hit 3850000 keys in one region",
                "Patched tikv.toml production profile:",
                "  region_max_keys = 1440000",
                "  block_cache_capacity = 18GB",
                "  grpc_concurrency = 12",
                "Result: Coprocessor P99 memory stabilized 14.2GB",
            ],
        ),
    ]
    for fname, tbar, lines in terminals:
        _render_dark_terminal(assets_dir / fname, tbar, lines)
        manifest[fname] = {"expected_route": "ocr_text", "lines": lines}

    # --- C. 6 Colorful Benchmark Bar Charts (vlm_chart route) ---
    # Chart 1: VLM Triage Performance
    fig, ax1 = plt.subplots(figsize=(9.8, 5.4), dpi=140)
    methods = ["全量VLM直出", "纯OCR文本", "分级路由OCR+VLM"]
    lat = [18.6, 1.4, 3.8]
    rec = [89.2, 64.5, 88.7]
    xp = [0, 1, 2]
    b1 = ax1.bar([x - 0.18 for x in xp], lat, width=0.34, color=["#ef4444", "#94a3b8", "#10b981"])
    ax1.set_ylabel("单篇平均解析耗时 (s)", fontsize=12)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(methods, fontsize=12)
    ax1.set_ylim(0, 23)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height()}s", ha="center", fontsize=11, fontweight="bold")
    ax2 = ax1.twinx()
    b2 = ax2.bar([x + 0.18 for x in xp], rec, width=0.34, color=["#3b82f6", "#f59e0b", "#6366f1"])
    ax2.set_ylabel("图表问答 Hit@5 (%)", fontsize=12)
    ax2.set_ylim(0, 108)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height()}%", ha="center", fontsize=11, fontweight="bold")
    plt.title("多模态文档解析方案对比：分级路由耗时 3.8s 且 Hit@5 达 88.7%", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_vlm_triage_perf.png")
    plt.close(fig)
    manifest["chart_vlm_triage_perf.png"] = {"expected_route": "vlm_chart"}

    # Chart 2: Gateway BBR P99
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=140)
    stages = ["固定窗口v1\n12000 QPS", "滑动日志v1.5\n26000 QPS", "自适应BBRv2\n48500 QPS"]
    p99 = [142.5, 68.0, 19.4]
    bars = ax.bar(stages, p99, width=0.45, color=["#f97316", "#38bdf8", "#22c55e"])
    ax.set_ylabel("网关转发 P99 延迟 (ms)", fontsize=12)
    ax.set_ylim(0, 172)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3.5, f"{b.get_height()}ms", ha="center", fontsize=12, fontweight="bold")
    plt.title("2026Q1核心网关压测：自适应BBRv2 在 48500 QPS 下 P99 降至 19.4ms", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_gateway_bbr_p99.png")
    plt.close(fig)
    manifest["chart_gateway_bbr_p99.png"] = {"expected_route": "vlm_chart"}

    # Chart 3: NVMe Storage Engine IOPS (also embedded in PDF 1)
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=140)
    engs = ["RocksDB-v8\nCache 4GB", "Pebble-Go\nBloom 10bit", "LeanStore-NVMe\nio_uring QD64"]
    iops = [185, 210, 462]
    bars = ax.bar(engs, iops, width=0.44, color=["#64748b", "#0ea5e9", "#ec4899"])
    ax.set_ylabel("4KB 随机读吞吐 (K IOPS)", fontsize=12)
    ax.set_ylim(0, 540)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{b.get_height()}K IOPS", ha="center", fontsize=11.5, fontweight="bold")
    plt.title("NVMe SSD 存储引擎压测：LeanStore-NVMe 达到 462K IOPS", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_nvme_iops.png")
    plt.close(fig)
    manifest["chart_nvme_iops.png"] = {"expected_route": "vlm_chart"}

    # Chart 4: LLM Quantization Decode Throughput & PPL (also embedded in PDF 2)
    fig, ax1 = plt.subplots(figsize=(9.8, 5.4), dpi=140)
    qmodes = ["FP16基准", "RTN-INT4", "AWQ-INT4", "FP8-E4M3"]
    tps = [14.2, 31.5, 34.8, 46.2]
    ppl = [5.81, 6.48, 5.94, 5.84]
    xp = [0, 1, 2, 3]
    b1 = ax1.bar([x - 0.18 for x in xp], tps, width=0.34, color=["#64748b", "#f97316", "#0ea5e9", "#10b981"])
    ax1.set_ylabel("单卡生成吞吐 (tokens/s)", fontsize=12)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(qmodes, fontsize=11.5)
    ax1.set_ylim(0, 58)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height()}", ha="center", fontsize=10.5, fontweight="bold")
    ax2 = ax1.twinx()
    b2 = ax2.bar([x + 0.18 for x in xp], ppl, width=0.34, color=["#94a3b8", "#ef4444", "#6366f1", "#8b5cf6"])
    ax2.set_ylabel("WikiText2 PPL 困惑度", fontsize=12)
    ax2.set_ylim(4.5, 7.2)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height()}", ha="center", fontsize=10.5, fontweight="bold")
    plt.title("大模型量化吞吐与精度对比：FP8-E4M3 达 46.2 tokens/s 且 PPL=5.84", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_quant_ppl_latency.png")
    plt.close(fig)
    manifest["chart_quant_ppl_latency.png"] = {"expected_route": "vlm_chart"}

    # Chart 5: Service Mesh P99 Overhead (also embedded in PDF 3)
    fig, ax = plt.subplots(figsize=(9.4, 5.0), dpi=140)
    meshes = ["Istio-Sidecar\n165MB/Pod", "Linkerd2-Rust\n48MB/Pod", "Cilium-Ambient\n24MB/Pod"]
    ov_ms = [11.8, 4.3, 1.65]
    bars = ax.bar(meshes, ov_ms, width=0.44, color=["#ef4444", "#f59e0b", "#10b981"])
    ax.set_ylabel("东西向网格转发 P99 额外开销 (ms)", fontsize=12)
    ax.set_ylim(0, 14.5)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height()}ms", ha="center", fontsize=12, fontweight="bold")
    plt.title("服务网格数据面基准：Cilium-Ambient eBPF 将 P99 开销压低至 1.65ms", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_mesh_p99.png")
    plt.close(fig)
    manifest["chart_mesh_p99.png"] = {"expected_route": "vlm_chart"}

    # Chart 6: ANN Vector Index Recall@10 vs QPS (also embedded in PDF 4)
    fig, ax1 = plt.subplots(figsize=(9.6, 5.2), dpi=140)
    idxs = ["IVF-PQ\n内存4GB", "DiskANN-SSD\n内存9GB", "HNSW-ScalarQ8\n内存28GB"]
    qps = [2450, 1680, 3920]
    rec10 = [79.4, 93.8, 96.4]
    xp = [0, 1, 2]
    b1 = ax1.bar([x - 0.18 for x in xp], qps, width=0.34, color=["#94a3b8", "#0ea5e9", "#10b981"])
    ax1.set_ylabel("10M 向量查询吞吐 (QPS)", fontsize=12)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(idxs, fontsize=11.5)
    ax1.set_ylim(0, 4700)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 90, f"{b.get_height()}", ha="center", fontsize=11, fontweight="bold")
    ax2 = ax1.twinx()
    b2 = ax2.bar([x + 0.18 for x in xp], rec10, width=0.34, color=["#f97316", "#6366f1", "#ec4899"])
    ax2.set_ylabel("Recall@10 (%)", fontsize=12)
    ax2.set_ylim(60, 106)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height()}%", ha="center", fontsize=11, fontweight="bold")
    plt.title("千万级向量索引评测：HNSW-ScalarQ8 达 3920 QPS 与 96.4% 召回率", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(assets_dir / "chart_ann_recall_qps.png")
    plt.close(fig)
    manifest["chart_ann_recall_qps.png"] = {"expected_route": "vlm_chart"}

    # --- D. 6 Colorful Architecture Flow Diagrams (vlm_chart route) ---
    def _draw_flow_diagram(
        fname: str,
        title: str,
        footer: str,
        boxes: List[Tuple[str, str]],
    ) -> None:
        fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=140)
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 5.4)
        ax.axis("off")
        n = len(boxes)
        box_w = 2.4
        gap = (11.2 - n * box_w) / max(1, n - 1)
        xs = [0.4 + i * (box_w + gap) for i in range(n)]
        for idx_b, ((col, label), x0) in enumerate(zip(boxes, xs)):
            rect = patches.FancyBboxPatch(
                (x0, 1.9), box_w, 1.55,
                boxstyle="round,pad=0.14",
                facecolor=col, edgecolor="#0f172a", linewidth=1.6,
            )
            ax.add_patch(rect)
            ax.text(
                x0 + box_w / 2, 2.68, label,
                color="white", ha="center", va="center", fontsize=10.5, fontweight="bold",
            )
            if idx_b < n - 1:
                ax.annotate(
                    "",
                    xy=(xs[idx_b + 1] - 0.16, 2.68),
                    xytext=(x0 + box_w + 0.16, 2.68),
                    arrowprops=dict(arrowstyle="->", lw=2.6, color="#334155"),
                )
        ax.text(6.0, 4.55, title, ha="center", fontsize=13.5, fontweight="bold", color="#0f172a")
        ax.text(6.0, 0.78, footer, ha="center", fontsize=11.2, fontweight="bold", color="#dc2626")
        fig.tight_layout()
        fig.savefig(assets_dir / fname)
        plt.close(fig)
        manifest[fname] = {"expected_route": "vlm_chart"}

    _draw_flow_diagram(
        "diag_risk_stream_arch.png",
        "实时订单风控流式数仓架构（端到端对账延迟 SLA <= 1.8s）",
        "异常旁路：Flink 解析失败路由至 DLQ-Redis-Stream（保留时长 72h）",
        [
            ("#2563eb", "接入网关\nEnvoy TLS1.3"),
            ("#7c3aed", "Kafka 缓冲\norder-events\n16 Partitions"),
            ("#059669", "Flink 聚合\n窗口=500ms\nWatermark=2s"),
            ("#d97706", "ClickHouse\nReplacingMergeTree"),
        ],
    )

    _draw_flow_diagram(
        "diag_zero_trust_mtls.png",
        "零信任微服务 mTLS 身份与策略校验架构（证书强制轮换 45min）",
        "密钥托管：Vault Transit AES-256-GCM | 策略拒绝日志投递审计队列 Audit-Kafka-Sec",
        [
            ("#0284c7", "SPIRE Server\nSVID 签发中心"),
            ("#4f46e5", "Workload API\nUDS 本地套接字"),
            ("#0d9488", "Envoy SDS\nX.509 TTL=1h"),
            ("#ea580c", "OPA Wasm\nRego v2 鉴权"),
        ],
    )

    _draw_flow_diagram(
        "diag_otel_observability.png",
        "统一可观测性 OTLP 采集与尾部动态采样管线（基础采样率 15%）",
        "告警联动：Alertmanager 静默窗口 300s -> PagerDuty P0 升级超时 30s",
        [
            ("#2563eb", "业务探针\nOTLP gRPC:4317"),
            ("#9333ea", "OTel Collector\n尾部采样 15%\n慢请求>800ms"),
            ("#16a34a", "VictoriaMetrics\n指标保留 90d"),
            ("#dc2626", "ClickHouse Traces\n链路保留 14d"),
        ],
    )

    _draw_flow_diagram(
        "diag_mlops_feature_store.png",
        "实时推荐特征平台双存储架构（在线查询 P99 <= 3.2ms）",
        "离线同步：Iceberg Parquet 每小时增量校验，线上线下漂移阈值 < 0.05%",
        [
            ("#0284c7", "行为事件流\nKafka user-click"),
            ("#7c3aed", "Spark Streaming\n微批窗口 60s"),
            ("#059669", "DragonflyDB\n在线特征 TTL=6h"),
            ("#d97706", "Triton Router\n并发批量=16"),
        ],
    )

    _draw_flow_diagram(
        "diag_edge_rag_cache.png",
        "边缘计算 RAG 分层缓存与反向索引失效链路（冷启动 <= 4.2ms）",
        "一致性保障：Doc_ID 变更经 EventBus 广播，全球边缘缓存失效延迟 <= 400ms",
        [
            ("#2563eb", "Cloudflare Worker\nV8 Isolate 边缘"),
            ("#7c3aed", "L1 精确缓存\nSHA256 <0.2ms"),
            ("#059669", "L2 语义缓存\nCosine >= 0.965"),
            ("#ea580c", "Origin Qdrant\nHNSW ef=192"),
        ],
    )

    _draw_flow_diagram(
        "diag_volcano_gpu_sched.png",
        "Kubernetes Volcano GPU 算力切分与拓扑感知调度管线",
        "抢占保护：低优离线任务抢占宽限期 Preempt=30s，自动触发异步 Checkpoint",
        [
            ("#1d4ed8", "作业提交队列\nVolcano Queue"),
            ("#6d28d9", "Gang 调度插件\nAll-or-Nothing"),
            ("#047857", "MPS 显存切分\n4x6GB Slice"),
            ("#b45309", "NVLink Binpack\nDevicePlugin"),
        ],
    )

    return manifest


# ==============================================================================
# PART 2: 6 COMPLEX TWO-COLUMN + VECTOR TABLE + EMBEDDED CHART PDF REPORTS
# ==============================================================================

def _draw_pdf_table(
    page: Any,
    x0: float,
    y0: float,
    col_widths: List[float],
    rows: List[List[str]],
    row_h: float = 27.0,
    header_fill: Tuple[float, float, float] = (0.88, 0.92, 0.98),
) -> float:
    for r_i, row in enumerate(rows):
        cx = x0
        cy = y0 + r_i * row_h
        for c_i, cell in enumerate(row):
            cw = col_widths[c_i]
            rect = fitz.Rect(cx, cy, cx + cw, cy + row_h)
            fill = header_fill if r_i == 0 else (0.99, 0.99, 1.0)
            page.draw_rect(rect, color=(0.25, 0.32, 0.45), fill=fill, width=0.8)
            page.insert_textbox(
                fitz.Rect(cx + 4, cy + 5, cx + cw - 4, cy + row_h - 2),
                cell,
                fontsize=9.2,
                fontname="zh",
            )
            cx += cw
    return y0 + len(rows) * row_h


def generate_all_pdfs(pdfs_dir: Path, assets_dir: Path) -> List[Dict[str, Any]]:
    """Generates 6 realistic 2-column technical PDFs with vector tables & embedded benchmark charts."""
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    if not _CJK_FONT_PATH:
        raise FileNotFoundError("No Chinese TTF/TTC font available for PDF generation.")

    pdf_specs = [
        {
            "filename": "分布式存储引擎选型与跨页压测报告.pdf",
            "title": "分布式存储引擎选型与跨页压测报告",
            "date": "2026-03-11",
            "domain": "distributed_storage",
            "tags": "PDF双栏报告|存储压测|NVMe|LeanStore",
            "header_links": "关联笔记：[[NVMe存储引擎深度调优手册]] 与 [[Raft元数据集群脑裂排障实录]] | 索引：[[云原生存储与数据库选型索引]]",
            "left_col": (
                "【一、裸金属测试硬件基线】\n"
                "本压测基于 Intel Xeon 6430 双路处理器与 PCIe 4.0 企业级 NVMe SSD（型号 PM9A3 3.84TB）构建。"
                "挂载 XFS 文件系统（参数 noatime,nodiratime），禁用透明大页 THP=never，"
                "Linux 内核固定为 6.8.12-lts，并开启 io_uring SQPOLL 内核轮询队列。"
            ),
            "right_col": (
                "【二、崩溃恢复与混合读写尾延迟】\n"
                "断电故障注入表明，LeanStore-NVMe 依托并行 ARIES 日志回放，100GB 状态机检查点冷启动恢复仅需 4.2 秒，"
                "较 RocksDB-v8 的 19.6 秒提速 4.6 倍。在 70%读+30%写 混合负载下，"
                "LeanStore 的 P999 尾延迟稳定于 185 微秒，空间放大率控制在 1.11x。"
            ),
            "table": [
                ["存储引擎名称", "4KB随机读IOPS", "混合读写P999", "100GB崩溃恢复", "空间放大率"],
                ["RocksDB-v8", "185K IOPS", "890 us", "19.6 s", "1.42x"],
                ["Pebble-Go", "210K IOPS", "740 us", "16.1 s", "1.36x"],
                ["LeanStore-NVMe", "462K IOPS", "185 us", "4.2 s", "1.11x"],
            ],
            "col_widths": [115, 100, 100, 110, 90],
            "chart": "chart_nvme_iops.png",
        },
        {
            "filename": "2026端侧大模型量化与异构推理评测白皮书.pdf",
            "title": "2026端侧大模型量化与异构推理评测白皮书",
            "date": "2026-04-04",
            "domain": "compiler_quant",
            "tags": "PDF双栏报告|端侧推理|量化|Eagle2",
            "header_links": "关联笔记：[[模型量化管线演进-AWQ与IQ4-2026]] 与 [[大模型推理与量化技术图谱MOC]]",
            "left_col": (
                "【一、重要性矩阵校准量化精度】\n"
                "在 8B 参数量级中文知识问答基准上，基于重要性矩阵校准的 IQ4_XS 量化方案相比传统 RTN-INT4，"
                "复杂表格抽取准确率由 74.2% 提升至 81.9%。在 Vulkan 核显（配额 8.8 GiB）环境下，"
                "1024 Token 提示词预填充 Prefill 吞吐达到 385 tokens/s。"
            ),
            "right_col": (
                "【二、Eagle-2 树状投机采样加速】\n"
                "挂载参数量仅 0.25B 的 Eagle-2 草稿头后，端侧 Batch=1 自回归解码速度从 18.4 tokens/s "
                "跃升至 41.7 tokens/s（无损加速比 2.27x），平均接受长度 Mean Accepted Tokens 稳定在 3.42，"
                "整机满载功耗严格控制在 28W 以内。"
            ),
            "table": [
                ["量化加速方案", "模型体积", "1K Prefill速度", "Decode速度", "中文RAG准确率"],
                ["FP16基准", "15.2 GB", "140 tok/s", "11.2 tok/s", "83.1%"],
                ["RTN-INT4", "4.6 GB", "360 tok/s", "18.4 tok/s", "74.2%"],
                ["IQ4_XS+Eagle-2", "4.3 GB", "385 tok/s", "41.7 tok/s", "81.9%"],
            ],
            "col_widths": [125, 80, 110, 110, 90],
            "chart": "chart_quant_ppl_latency.png",
        },
        {
            "filename": "云原生网关与服务网格吞吐延迟基准报告.pdf",
            "title": "云原生网关与服务网格吞吐延迟基准报告",
            "date": "2026-03-18",
            "domain": "networking_gateway",
            "tags": "PDF双栏报告|服务网格|Cilium|Envoy",
            "header_links": "关联笔记：[[服务网格数据面演进-Cilium-eBPF-2026]] 与 [[核心性能压测与调优指标汇总MOC]]",
            "left_col": (
                "【一、东西向微服务压测拓扑】\n"
                "测试在 12 节点 Kubernetes 1.31 集群展开，单节点配置 64C128G 与双口 25GbE 网卡，"
                "采用 fortio 持续发起 2000 并发 HTTP/2 长连接双向 mTLS 压测，报文负载固定为 4KB JSON，"
                "对比 Istio Sidecar、Linkerd2 与 Cilium Ambient eBPF 模式。"
            ),
            "right_col": (
                "【二、内核旁路与内存占用收益】\n"
                "Cilium Ambient 借助内核 sockmap 零拷贝重定向，彻底消除 Pod 内 iptables NAT 转发与用户态代理二次拷贝，"
                "单节点内存开销从 Istio 的 165MB/Pod 骤降至 24MB/Pod，东西向 P99 额外延迟仅 1.65ms，"
                "同时 CPU 核消耗降低 68.4%。"
            ),
            "table": [
                ["服务网格架构", "P99额外延迟", "单Pod内存开销", "单节点峰值RPS", "CPU额外占比"],
                ["Istio-Sidecar", "11.8 ms", "165 MB", "42000 RPS", "22.5%"],
                ["Linkerd2-Rust", "4.3 ms", "48 MB", "76000 RPS", "11.2%"],
                ["Cilium-Ambient", "1.65 ms", "24 MB", "118000 RPS", "7.1%"],
            ],
            "col_widths": [115, 95, 105, 110, 90],
            "chart": "chart_mesh_p99.png",
        },
        {
            "filename": "向量检索索引算法HNSW与DiskANN对比评测.pdf",
            "title": "向量检索索引算法HNSW与DiskANN对比评测",
            "date": "2026-03-22",
            "domain": "vector_search",
            "tags": "PDF双栏报告|向量索引|HNSW|DiskANN",
            "header_links": "关联笔记：[[向量检索引擎迁移Qdrant复盘-2026]] 与 [[RAG检索引擎与知识演进设计总纲]]",
            "left_col": (
                "【一、千万级 1024 维 BGE-M3 数据集】\n"
                "评测语料包含 1000 万条 1024 维 float32 文档向量（原始体积 38.1GB），"
                "在 32 并发查询线程下对比纯内存 HNSW-FP32、标量量化 HNSW-ScalarQ8、磁盘图索引 DiskANN-SSD "
                "与倒排乘积量化 IVF-PQ 的召回率与构建耗时。"
            ),
            "right_col": (
                "【二、内存压缩与查询吞吐权衡】\n"
                "HNSW-ScalarQ8 在配合 2x 重评分重排后，Recall@10 达到 96.4%，内存占用由 52GB 降至 28GB，"
                "吞吐量高达 3920 QPS。对内存极端受限场景，DiskANN-SSD 仅需 9GB 内存即可维持 93.8% Recall@10，"
                "单次查询 NVMe 平均 I/O 次数为 6.8 次。"
            ),
            "table": [
                ["向量索引方案", "内存占用", "10M构建耗时", "查询吞吐QPS", "Recall@10"],
                ["IVF-PQ (nlist=4096)", "4.2 GB", "28 min", "2450 QPS", "79.4%"],
                ["DiskANN-SSD (R=64)", "9.0 GB", "54 min", "1680 QPS", "93.8%"],
                ["HNSW-ScalarQ8", "28.0 GB", "41 min", "3920 QPS", "96.4%"],
            ],
            "col_widths": [130, 85, 100, 105, 95],
            "chart": "chart_ann_recall_qps.png",
        },
        {
            "filename": "流式数仓与湖仓一体CDC延迟对比白皮书.pdf",
            "title": "流式数仓与湖仓一体CDC延迟对比白皮书",
            "date": "2026-02-26",
            "domain": "stream_processing",
            "tags": "PDF双栏报告|CDC|Flink|Iceberg|ClickHouse",
            "header_links": "关联笔记：[[实时订单风控流式数仓设计]] 与 [[可观测性与流式数仓建设全景图]]",
            "left_col": (
                "【一、全链路变更捕获基准场景】\n"
                "为评估核心订单主库（峰值写入 45000 TPS）向实时风控看板与离线湖仓同步的端到端新鲜度，"
                "我们基于 Debezium 2.7 捕获 PostgreSQL 逻辑解码日志，分别评估写入 ClickHouse ReplacingMergeTree、"
                "Apache Paimon 主键表与 Apache Iceberg MoR 表的延迟分位。"
            ),
            "right_col": (
                "【二、小文件合并与查询可见性延迟】\n"
                "ClickHouse 借助内存 Buffer 表与异步后台合并，实现端到端可见延迟 P99 = 1.45 秒，单节点写入吞吐 320K rows/s；"
                "Apache Paimon 在开启 30 秒 Checkpoint 与 LSM Compaction 后，可见延迟 P99 = 34.2 秒；"
                "Iceberg MoR 适合分钟级分析，Compaction 触发阈值为每分区 120 个小文件。"
            ),
            "table": [
                ["湖仓目标引擎", "端到端可见P99", "单节点写入速率", "压缩后空间比", "小文件合并周期"],
                ["ClickHouse-RMT", "1.45 s", "320K rows/s", "0.35x", "异步后台持续"],
                ["Apache Paimon", "34.2 s", "185K rows/s", "0.42x", "每 5 min"],
                ["Iceberg MoR", "128.0 s", "140K rows/s", "0.39x", "每 120 文件"],
            ],
            "col_widths": [115, 95, 110, 95, 100],
            "chart": None,
        },
        {
            "filename": "Kubernetes集群GPU调度与冷启动性能报告.pdf",
            "title": "Kubernetes集群GPU调度与冷启动性能报告",
            "date": "2026-04-01",
            "domain": "k8s_scheduling",
            "tags": "PDF双栏报告|Kubernetes|GPU调度|Karpenter",
            "header_links": "关联笔记：[[GPU算力调度演进-Volcano与MPS-2026]] 与 [[Kubernetes调度与算力基础设施MOC]]",
            "left_col": (
                "【一、大模型推理镜像冷启动瓶颈】\n"
                "在线推理扩容时，传统 18.5GB Docker 镜像拉取与解压耗时高达 112 秒，成为弹性 SLA 最大瓶颈。"
                "引入基于 eStargz 懒加载的 Nydus 镜像加速与本地 NVMe 镜像预热池后，容器从 Scheduled 到 Ready "
                "的 P95 冷启动耗时缩短至 14.8 秒，模型权重通过 GPUDirect Storage 直读加载。"
            ),
            "right_col": (
                "【二、多租户显存切分与拓扑亲和性】\n"
                "采用 Volcano Gang Scheduling 与 NVIDIA MPS 4x6GB 显存隔离后，推理集群 GPU 平均算力利用率由 29% 提升至 71%。"
                "跨卡 4-GPU 推理作业开启 NVLink 拓扑 Binpack 约束后，AllReduce 集合通信耗时降低 37.5%，"
                "节点碎片率长期维持在 5.2% 以下。"
            ),
            "table": [
                ["扩容与调度模式", "Pod冷启动P95", "GPU平均利用率", "跨卡通信耗时", "集群碎片率"],
                ["默认调度+普通镜像", "112.0 s", "29.0%", "8.8 ms", "18.4%"],
                ["Karpenter+本地预热", "38.5 s", "48.5%", "7.1 ms", "11.2%"],
                ["Volcano+MPS+Nydus", "14.8 s", "71.0%", "5.5 ms", "5.2%"],
            ],
            "col_widths": [130, 95, 100, 95, 95],
            "chart": None,
        },
    ]

    for spec in pdf_specs:
        doc = fitz.open()
        doc.set_metadata({
            "title": spec["title"],
            "subject": f"date={spec['date']};topic=;status=active;domain={spec['domain']}",
            "keywords": f"tags={spec['tags']}",
        })
        p = doc.new_page(width=595, height=842)
        p.insert_font(fontname="zh", fontfile=_CJK_FONT_PATH)
        rc_title = p.insert_textbox(
            fitz.Rect(40, 22, 555, 48),
            f"{spec['title']}（{spec['date']} 技术白皮书）",
            fontsize=12.0,
            fontname="zh",
            color=(0.08, 0.12, 0.22),
        )
        rc_links = p.insert_textbox(
            fitz.Rect(40, 50, 555, 88),
            spec["header_links"],
            fontsize=8.6,
            fontname="zh",
            color=(0.18, 0.24, 0.36),
        )
        rc_left = p.insert_textbox(fitz.Rect(40, 94, 285, 272), spec["left_col"], fontsize=9.6, fontname="zh")
        rc_right = p.insert_textbox(fitz.Rect(310, 94, 555, 272), spec["right_col"], fontsize=9.6, fontname="zh")
        assert rc_title >= 0 and rc_links >= 0 and rc_left >= 0 and rc_right >= 0, (
            f"PDF textbox overflow in {spec['filename']}: "
            f"title={rc_title}, links={rc_links}, left={rc_left}, right={rc_right}"
        )
        y_after = _draw_pdf_table(p, 40, 284, spec["col_widths"], spec["table"])
        if spec["chart"]:
            cpath = assets_dir / spec["chart"]
            if cpath.exists():
                p.insert_image(fitz.Rect(65, y_after + 24, 530, min(815, y_after + 300)), filename=str(cpath))
        else:
            # Add a second structured summary box below the table for PDFs without embedded charts
            rc_sum = p.insert_textbox(
                fitz.Rect(40, y_after + 24, 555, y_after + 140),
                "【三、生产落地建议与基线验收结论】\n"
                "以上全链路基准数据均在 2026 年第一季度生产仿真环境复测验证，纳入公司核心基础设施架构选型强制评审基线。",
                fontsize=10.0,
                fontname="zh",
            )
            assert rc_sum >= 0, f"PDF summary overflow in {spec['filename']}: {rc_sum}"
        pdf_out_path = pdfs_dir / spec["filename"]
        doc.save(str(pdf_out_path))
        doc.close()

        # Verify PyMuPDF extracts every [[WikiLink]] cleanly from the saved PDF on disk
        chk_doc = fitz.open(str(pdf_out_path))
        extracted_links = set(WIKILINK_RE.findall(chk_doc[0].get_text("text")))
        expected_links = set(WIKILINK_RE.findall(spec["header_links"]))
        chk_doc.close()
        assert extracted_links == expected_links, (
            f"PDF WikiLink mismatch in {spec['filename']}: extracted={extracted_links} != expected={expected_links}"
        )

    return pdf_specs


# ==============================================================================
# PART 3: STRUCTURED DOMAIN CATALOG FOR 186 MARKDOWN NOTES
# ==============================================================================

@dataclass
class NoteRecord:
    title: str
    date: str
    domain: str
    topic: str = ""                 # Empty "" for zero-metadata implicit conflict notes!
    status: str = "active"          # "active" | "deprecated"
    superseded_by: str = ""
    tags: List[str] = field(default_factory=list)
    body: str = ""
    role: str = "core"              # hub | explicit_old | explicit_new | implicit_old | implicit_new | chain_v1..v3 | multimodal | pillar | distractor
    extra_links: List[str] = field(default_factory=list)

    def render_markdown(self) -> str:
        fm_lines = [
            "---",
            f"title: {self.title}",
            f'date: "{self.date}"',
            f"domain: {self.domain}",
        ]
        # STRICT ZERO-METADATA RULE: omit topic & superseded_by when empty!
        if self.topic:
            fm_lines.append(f"topic: {self.topic}")
        fm_lines.append(f"status: {self.status}")
        if self.superseded_by:
            fm_lines.append(f"superseded_by: {self.superseded_by}")
        tags_str = ", ".join(self.tags)
        fm_lines.append(f"tags: [{tags_str}]")
        fm_lines.append("---")

        body = self.body.strip()
        if self.extra_links:
            existing = set(WIKILINK_RE.findall(body))
            new_lks = [lk for lk in dict.fromkeys(self.extra_links) if lk != self.title and lk not in existing]
            if new_lks:
                links_md = "、".join(f"[[{lk}]]" for lk in new_lks)
                body += f"\n\n## 关联知识图谱与上下文导航\n本笔记在知识网络中直接关联以下主题文档：{links_md}。\n"
        return "\n".join(fm_lines) + "\n" + body + "\n"


# --- 3A. 12 HUB / MOC NOTES (Target in-degree: 14 to 38, Bucket ">10") ---
HUB_SPECS: List[Dict[str, Any]] = [
    {
        "title": "分布式系统架构总览MOC",
        "date": "2026-04-05",
        "domain": "distributed_storage",
        "tags": ["MOC", "分布式系统", "架构总览"],
        "broad_keywords": "Raft一致性、etcd分布式锁、NVMe存储引擎、RocksDB、LeanStore、TiKV、主从复制与分片容灾",
        "policies": [
            ("跨可用区最小副本数", "min_az_replicas = 3", "3"),
            ("季度容灾演练RTO上限", "disaster_rto_cap = 45s", "45s"),
            ("架构评审委员会编号", "ARC-2026-Q1", "ARC-2026-Q1"),
        ],
    },
    {
        "title": "生产环境故障排障手册索引",
        "date": "2026-04-08",
        "domain": "observability",
        "tags": ["MOC", "排障手册", "SRE", "事故复盘"],
        "broad_keywords": "脑裂告警、BFCArena内存溢出、WAL磁盘暴涨、NCCL超时、eBPF验证失败、ISR缩容、conntrack打满与Coprocessor OOM",
        "policies": [
            ("P0核心故障响应SLA", "p0_ack_sla = 5min", "5min"),
            ("根因复盘COE提交窗口", "coe_submit_window = 48h", "48h"),
            ("值班升级响应链条", "oncall_escalation_chain = L1-L2-L3", "L1-L2-L3"),
        ],
    },
    {
        "title": "核心性能压测与调优指标汇总MOC",
        "date": "2026-04-03",
        "domain": "networking_gateway",
        "tags": ["MOC", "性能压测", "调优基线"],
        "broad_keywords": "网关限流QPS、P99尾延迟、gRPC序列化、服务网格开销、向量检索吞吐、LLM解码速率与存储随机读IOPS",
        "policies": [
            ("全链路压测峰值流量倍数", "stress_peak_multiplier = 2.5x", "2.5x"),
            ("基准稳定性压测持续时长", "soak_test_duration = 4h", "4h"),
            ("核心在线接口P99延迟红线", "core_api_p99_redline = 35ms", "35ms"),
        ],
    },
    {
        "title": "大模型推理与量化技术图谱MOC",
        "date": "2026-04-10",
        "domain": "llm_serving",
        "tags": ["MOC", "LLM推理", "量化", "vLLM"],
        "broad_keywords": "vLLM引擎、KV Cache量化、Prefix Caching、Chunked Prefill、Eagle-2投机解码、SGLang、AWQ、FP8与ONNXRuntime",
        "policies": [
            ("推理集群显存安全水位上限", "gpu_vram_safe_cap = 85%", "85%"),
            ("量化上线PPL困惑度漂移上限", "quant_ppl_drift_max = 0.05", "0.05"),
            ("新模型线上灰度切流步长", "canary_traffic_step = 10%", "10%"),
        ],
    },
    {
        "title": "云原生存储与数据库选型索引",
        "date": "2026-03-29",
        "domain": "db_internals",
        "tags": ["MOC", "数据库", "存储引擎"],
        "broad_keywords": "PostgreSQL连接池、Autovacuum、MySQL InnoDB刷盘、TiKV分布式事务、ClickHouse合并、Ceph与NVMe本地盘",
        "policies": [
            ("核心主从复制延迟告警红线", "repl_lag_alert_ms = 500ms", "500ms"),
            ("冷数据对象归档保留周期", "cold_archive_days = 180d", "180d"),
            ("金融账务核心库RPO目标", "ledger_rpo_target = 0s", "0s"),
        ],
    },
    {
        "title": "微服务网关与零信任安全架构MOC",
        "date": "2026-04-01",
        "domain": "security_auth",
        "tags": ["MOC", "零信任", "微服务网关", "安全"],
        "broad_keywords": "Envoy熔断、BBR令牌桶限流、SPIFFE mTLS身份、OPA策略鉴权、Vault KMS加密轮换、JWT无状态认证与Cilium网络策略",
        "policies": [
            ("内部东西向TLS最低协议版本", "min_internal_tls = TLS1.3", "TLS1.3"),
            ("工作负载短期凭证轮换周期", "short_cred_rotate = 60min", "60min"),
            ("零信任鉴权审计日志留存", "zt_audit_retention = 365d", "365d"),
        ],
    },
    {
        "title": "可观测性与流式数仓建设全景图",
        "date": "2026-03-30",
        "domain": "stream_processing",
        "tags": ["MOC", "可观测性", "流式数仓", "Flink"],
        "broad_keywords": "Kafka分区、Debezium CDC、Flink状态后端与Watermark、ClickHouse实时聚合、Prometheus、VictoriaMetrics与OpenTelemetry尾部采样",
        "policies": [
            ("全局监控指标时间序列基数上限", "metrics_cardinality_cap = 500万series", "500万series"),
            ("流式对账异常告警静默期", "recon_alert_silence = 300s", "300s"),
            ("分布式链路追踪月度存储预算", "trace_storage_budget = 12TB", "12TB"),
        ],
    },
    {
        "title": "Kubernetes调度与算力基础设施MOC",
        "date": "2026-04-06",
        "domain": "k8s_scheduling",
        "tags": ["MOC", "Kubernetes", "GPU调度", "基础设施"],
        "broad_keywords": "Karpenter弹性扩容、Volcano Gang调度、MPS显存切分、CoreDNS解析优化、HPA扩缩容、Cilium CNI与镜像冷启动加速",
        "policies": [
            ("通用业务集群CPU超卖上限比例", "cpu_overcommit_ratio = 1.6x", "1.6x"),
            ("GPU节点算力碎片率治理阈值", "gpu_frag_threshold = 8%", "8%"),
            ("无状态Pod优雅终止宽限基准", "pod_grace_period = 45s", "45s"),
        ],
    },
    {
        "title": "RAG检索引擎与知识演进设计总纲",
        "date": "2026-04-11",
        "domain": "vector_search",
        "tags": ["MOC", "RAG", "双链图谱", "时序演进"],
        "broad_keywords": "Qdrant向量库、HNSW与DiskANN、BGE-M3混合检索、父子块切分、双链图谱去偏扩散、时序冲突检测、CRAG三区间拒答与双层Hash增量同步",
        "policies": [
            ("个人知识库增量同步延迟SLO", "kb_sync_slo = 10s", "10s"),
            ("低置信度幻觉防护状态机规范", "crag_policy_code = CRAG-3Zone", "CRAG-3Zone"),
            ("离线索引一致性自动巡检周期", "index_audit_cycle = 24h", "24h"),
        ],
    },
    {
        "title": "研发效能与MLOps平台架构总览",
        "date": "2026-04-02",
        "domain": "mlops_pipeline",
        "tags": ["MOC", "MLOps", "特征平台", "分布式训练"],
        "broad_keywords": "Ray分布式预处理、DeepSpeed ZeRO微调、异步Checkpoint、DragonflyDB在线特征、Triton动态批处理与增量索引流水线",
        "policies": [
            ("特征平台线上线下一致性底线", "feature_parity_floor = 99.95%", "99.95%"),
            ("大模型训练Checkpoint滚动保留份数", "ckpt_keep_copies = 5", "5"),
            ("CI核心性能压测门禁超时上限", "ci_perf_gate_timeout = 18min", "18min"),
        ],
    },
    {
        "title": "2025-2026年度技术债务与演进路线图",
        "date": "2026-04-09",
        "domain": "compiler_quant",
        "tags": ["MOC", "架构演进", "技术债务", "废弃治理"],
        "broad_keywords": "架构迁移、旧版协议淘汰、Chroma替换、固定窗口限流退役、FP16升级、HTTP/1.1下线、Redlock禁令与量化编译器演进",
        "policies": [
            ("废弃协议组件强制下线宽限期", "deprecation_grace_days = 90d", "90d"),
            ("每季度工程排期技术债偿还配额", "tech_debt_quota = 20%", "20%"),
            ("2026年度架构废弃评审编码", "DEP-2026-R4", "DEP-2026-R4"),
        ],
    },
    {
        "title": "边缘计算与前端高可用规范总索引",
        "date": "2026-04-04",
        "domain": "frontend_edge",
        "tags": ["MOC", "边缘计算", "前端高可用", "CDN"],
        "broad_keywords": "Cloudflare Workers、V8 Isolate冷启动、CDN回源缓存、SSE流式背压、FastAPI异步事件循环与边缘RAG分层缓存",
        "policies": [
            ("全球边缘POP节点冷启动红线", "edge_pop_cold_cap = 15ms", "15ms"),
            ("边缘静态资源缓存命中率底线", "edge_cache_hit_floor = 96.5%", "96.5%"),
            ("核心页面白屏监控采样比例", "blank_screen_sample = 100%", "100%"),
        ],
    },
]

DOMAIN_TO_HUB: Dict[str, str] = {h["domain"]: h["title"] for h in HUB_SPECS}


# --- 3B. 20 EXPLICIT DEPRECATED EVOLUTION PAIRS (40 Markdown Notes) ---
EXPLICIT_PAIRS: List[Dict[str, Any]] = [
    {
        "topic": "vector_db_engine", "domain": "vector_search",
        "entity": "知识库向量检索引擎",
        "old_title": "向量数据库初版选型记录-2025", "old_date": "2025-02-12",
        "old_tech": "Chroma单机版(SQLite+DuckDB)", "old_p1_name": "vector_query_timeout", "old_p1": "30s",
        "old_p2_name": "max_indexed_chunks", "old_p2": "50000", "old_issue": "块规模突破20万后出现严重内存抖动且不支持持久化删除热同步",
        "new_title": "向量检索引擎迁移Qdrant复盘-2026", "new_date": "2026-03-18",
        "new_tech": "Qdrant本地持久化HNSW引擎", "new_p1_name": "vector_query_timeout", "new_p1": "4.5s",
        "new_p2_name": "hnsw_ef_construct与m", "new_p2": "ef_construct=192, m=24", "new_k1": "Qdrant", "new_k2": "4.5s", "new_k3": "192",
        "old_k1": "Chroma", "old_k2": "30s",
        "linked_peer": "分层缓存反向索引失效设计-2026",
    },
    {
        "topic": "gateway_rate_limit", "domain": "networking_gateway",
        "entity": "核心订单API网关限流架构",
        "old_title": "网关限流初版方案-固定窗口-2025", "old_date": "2025-03-08",
        "old_tech": "Redis Lua集中式固定窗口计数器", "old_p1_name": "static_qps_cap", "old_p1": "12000 QPS",
        "old_p2_name": "redis_cross_az_rtt", "old_p2": "1.9ms", "old_issue": "整秒边界存在双倍突发流量击穿下游订单库且每次请求增加跨机房RTT",
        "new_title": "网关限流v2-自适应令牌桶演进-2026", "new_date": "2026-02-22",
        "new_tech": "本地滑动窗口预扣+BBR自适应令牌桶", "new_p1_name": "batch_tokens", "new_p1": "500",
        "new_p2_name": "cpu_load_threshold与cooldown_window", "new_p2": "0.82 / 15s", "new_k1": "BBR", "new_k2": "500", "new_k3": "0.82",
        "old_k1": "固定窗口", "old_k2": "12000",
        "linked_peer": "2026Q1核心网关压测复盘",
    },
    {
        "topic": "llm_kv_cache_quant", "domain": "llm_serving",
        "entity": "在线大模型推理服务KV-Cache配置",
        "old_title": "大模型推理解码配置-FP16旧版-2025", "old_date": "2025-04-10",
        "old_tech": "FP16全精度KV Cache", "old_p1_name": "max_num_seqs", "old_p1": "16路",
        "old_p2_name": "gpu_vram_usage", "old_p2": "96%", "old_issue": "24GB显卡在8K上下文下显存水位常年96%并频繁触发Preemption重计算",
        "new_title": "推理引擎KV-Cache量化升级记录-2026", "new_date": "2026-04-06",
        "new_tech": "FP8 E4M3动态缩放KV Cache + APC前缀缓存", "new_p1_name": "max_num_seqs", "new_p1": "52路",
        "new_p2_name": "kv_cache_dtype与ppl_loss", "new_p2": "fp8_e4m3 / 0.03", "new_k1": "fp8_e4m3", "new_k2": "52", "new_k3": "0.03",
        "old_k1": "FP16", "old_k2": "16路",
        "linked_peer": "ONNXRuntime内存池排障笔记",
    },
    {
        "topic": "cache_invalidation_strategy", "domain": "mlops_pipeline",
        "entity": "RAG问答结果缓存淘汰机制",
        "old_title": "RAG问答缓存初版TTL方案-2025", "old_date": "2025-01-20",
        "old_tech": "单层Redis固定被动TTL过期", "old_p1_name": "cache_ttl", "old_p1": "1800s",
        "old_p2_name": "dirty_read_rate", "old_p2": "34%", "old_issue": "无文档关联映射导致修改笔记后半小时内持续返回旧答案脏读率高达34%",
        "new_title": "分层缓存反向索引失效设计-2026", "new_date": "2026-03-22",
        "new_tech": "L1精确+L2语义双层缓存+Doc_ID反向索引主动失效", "new_p1_name": "cache_ttl", "new_p1": "3600s",
        "new_p2_name": "l2_cosine_threshold", "new_p2": "0.965", "new_k1": "反向索引", "new_k2": "3600s", "new_k3": "0.965",
        "old_k1": "1800s", "old_k2": "34%",
        "linked_peer": "双层Hash块级增量同步机制",
    },
    {
        "topic": "chunking_strategy", "domain": "vector_search",
        "entity": "知识库文档离线切分策略",
        "old_title": "文本固定窗口切分实验记录-2025", "old_date": "2025-05-03",
        "old_tech": "RecursiveCharacterTextSplitter固定平铺切分", "old_p1_name": "chunk_size", "old_p1": "500字符",
        "old_p2_name": "chunk_overlap", "old_p2": "50字符", "old_issue": "不区分Markdown标题层级导致表格表头与代码块拦腰截断完整度仅58%",
        "new_title": "父子块与标题树切分优化-2026", "new_date": "2026-03-12",
        "new_tech": "Markdown标题树+父子块Parent-Child切分", "new_p1_name": "child_max_chars与overlap", "new_p1": "280字符 / 45字符",
        "new_p2_name": "parent_max_chars", "new_p2": "900字符", "new_k1": "父子块", "new_k2": "280", "new_k3": "900",
        "old_k1": "500字符", "old_k2": "58%",
        "linked_peer": "多模态图片分级路由策略",
    },
    {
        "topic": "rpc_serialization", "domain": "networking_gateway",
        "entity": "检索服务内部向量传输RPC协议",
        "old_title": "微服务内部通信协议v1-JSON-2025", "old_date": "2025-02-18",
        "old_tech": "HTTP/1.1短连接+JSON文本数组", "old_p1_name": "payload_size", "old_p1": "28KB",
        "old_p2_name": "serialize_cpu_ms", "old_p2": "4.8ms", "old_issue": "1024维浮点向量JSON文本序列化CPU开销过高且网络带宽浪费7倍",
        "new_title": "微服务通信迁移gRPC-Protobuf复盘-2026", "new_date": "2026-01-25",
        "new_tech": "gRPC HTTP/2多路复用+Protobuf packed float", "new_p1_name": "payload_size", "new_p1": "4.1KB",
        "new_p2_name": "serialize_cpu_ms与keepalive", "new_p2": "0.42ms / 20000ms", "new_k1": "Protobuf", "new_k2": "4.1KB", "new_k3": "0.42ms",
        "old_k1": "28KB", "old_k2": "4.8ms",
        "linked_peer": "服务网格数据面演进-Cilium-eBPF-2026",
    },
    {
        "topic": "distributed_lock_mech", "domain": "distributed_storage",
        "entity": "定时索引重建分布式互斥锁方案",
        "old_title": "分布式锁初版Redlock实践-2024", "old_date": "2024-11-15",
        "old_tech": "Redis Redlock五节点算法", "old_p1_name": "redlock_ttl", "old_p1": "30s",
        "old_p2_name": "fencing_token_support", "old_p2": "不支持(none)", "old_issue": "缺少单调递增栅栏令牌在JVM/Python GC STW暂停超过20s后曾导致双主脏写",
        "new_title": "分布式锁弃用Redlock迁移etcd租约-2026", "new_date": "2026-02-14",
        "new_tech": "etcd v3 Lease租约+Revision栅栏令牌(Fencing Token)", "new_p1_name": "lease_ttl", "new_p1": "15s",
        "new_p2_name": "keepalive_interval与校验条件", "new_p2": "5s / request_revision", "new_k1": "etcd", "new_k2": "15s", "new_k3": "request_revision",
        "old_k1": "Redlock", "old_k2": "30s",
        "linked_peer": "Raft元数据集群脑裂排障实录",
    },
    {
        "topic": "metrics_tsdb_backend", "domain": "observability",
        "entity": "全局监控时序指标存储TSDB后端",
        "old_title": "单机Prometheus本地TSDB方案-2024", "old_date": "2024-10-12",
        "old_tech": "单机Prometheus本地WAL+Block TSDB", "old_p1_name": "retention_period", "old_p1": "15d",
        "old_p2_name": "max_ingest_rate", "old_p2": "180k samples/s", "old_issue": "高基数容器标签触发OOM且历史监控数据仅能保留15天无法做季度同比",
        "new_title": "监控指标存储迁移VictoriaMetrics集群-2026", "new_date": "2026-02-08",
        "new_tech": "VictoriaMetrics分布式Cluster(vmstorage+vminsert)", "new_p1_name": "retention_period", "new_p1": "90d",
        "new_p2_name": "max_ingest_rate与dedup", "new_p2": "1.4M samples/s / 30s", "new_k1": "VictoriaMetrics", "new_k2": "90d", "new_k3": "1.4M",
        "old_k1": "15d", "old_k2": "180k",
        "linked_peer": "统一可观测性OTLP链路管线设计",
    },
    {
        "topic": "service_mesh_dataplane", "domain": "networking_gateway",
        "entity": "生产K8s东西向服务网格数据面",
        "old_title": "服务网格初版Istio-Sidecar部署-2025", "old_date": "2025-01-18",
        "old_tech": "Istio Envoy每Pod注入Sidecar代理", "old_p1_name": "mesh_p99_overhead", "old_p1": "11.8ms",
        "old_p2_name": "sidecar_mem_per_pod", "old_p2": "165MB", "old_issue": "每个Pod额外消耗165MB内存且iptables双次内核态切换引入11.8ms尾延迟",
        "new_title": "服务网格数据面演进-Cilium-eBPF-2026", "new_date": "2026-03-16",
        "new_tech": "Cilium Ambient无Sidecar内核eBPF sockmap模式", "new_p1_name": "mesh_p99_overhead", "new_p1": "1.65ms",
        "new_p2_name": "agent_mem_per_pod", "new_p2": "24MB", "new_k1": "Cilium", "new_k2": "1.65ms", "new_k3": "24MB",
        "old_k1": "11.8ms", "old_k2": "165MB",
        "linked_peer": "Cilium-eBPF验证器复杂度排障实录",
    },
    {
        "topic": "k8s_node_autoscaler", "domain": "k8s_scheduling",
        "entity": "Kubernetes计算节点弹性扩缩容组件",
        "old_title": "K8s节点扩容初版ClusterAutoscaler-2024", "old_date": "2024-12-05",
        "old_tech": "Cluster Autoscaler绑定静态ASG节点组", "old_p1_name": "node_scale_up_p95", "old_p1": "185s",
        "old_p2_name": "avg_node_utilization", "old_p2": "55%", "old_issue": "静态节点组规格僵化导致冷启动扩容长达185秒且碎片资源无法自动合并",
        "new_title": "K8s弹性算力迁移Karpenter实践-2026", "new_date": "2026-03-04",
        "new_tech": "Karpenter直连云API动态选型+自动Consolidation", "new_p1_name": "node_scale_up_p95", "new_p1": "38s",
        "new_p2_name": "consolidation_after与spot比例", "new_p2": "30s / 65%", "new_k1": "Karpenter", "new_k2": "38s", "new_k3": "65%",
        "old_k1": "185s", "old_k2": "55%",
        "linked_peer": "GPU算力调度演进-Volcano与MPS-2026",
    },
    {
        "topic": "auth_token_scheme", "domain": "security_auth",
        "entity": "内部API网关身份鉴权令牌方案",
        "old_title": "网关鉴权初版有状态Session方案-2024", "old_date": "2024-09-20",
        "old_tech": "有状态Redis中心Session Cookie", "old_p1_name": "session_ttl", "old_p1": "7200s",
        "old_p2_name": "redis_auth_qps", "old_p2": "9000 QPS", "old_issue": "每次内部调用必须强依赖中心Redis查会话导致Redis单点故障引发全站雪崩",
        "new_title": "网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026", "new_date": "2026-02-19",
        "new_tech": "无状态Ed25519 JWT + SPIFFE mTLS双向工作负载身份", "new_p1_name": "jwt_ttl", "new_p1": "900s",
        "new_p2_name": "jwks_refresh与签名算法", "new_p2": "300s / Ed25519", "new_k1": "Ed25519", "new_k2": "900s", "new_k3": "300s",
        "old_k1": "7200s", "old_k2": "9000",
        "linked_peer": "零信任微服务mTLS与OPA策略架构",
    },
    {
        "topic": "stream_cdc_connector", "domain": "stream_processing",
        "entity": "核心订单库增量数据同步CDC管线",
        "old_title": "订单库定时轮询同步脚本方案-2024", "old_date": "2024-08-28",
        "old_tech": "Python定时update_time轮询脚本", "old_p1_name": "poll_interval", "old_p1": "60s",
        "old_p2_name": "sync_lag_p99", "old_p2": "78s", "old_issue": "无法捕获物理DELETE删除事件且高频全表范围扫描对主库造成30%额外CPU压力",
        "new_title": "订单库CDC迁移Debezium逻辑解码-2026", "new_date": "2026-01-30",
        "new_tech": "Debezium Binlog/WAL逻辑解码 + Kafka Connect", "new_p1_name": "poll_interval", "new_p1": "500ms",
        "new_p2_name": "sync_lag_p99与snapshot模式", "new_p2": "1.4s / when_needed", "new_k1": "Debezium", "new_k2": "500ms", "new_k3": "1.4s",
        "old_k1": "60s", "old_k2": "78s",
        "linked_peer": "PostgreSQL复制槽WAL暴涨事故处理",
    },
    {
        "topic": "olap_realtime_store", "domain": "stream_processing",
        "entity": "实时风控明细与多维聚合OLAP引擎",
        "old_title": "实时明细聚合初版ES7集群方案-2024", "old_date": "2024-11-04",
        "old_tech": "Elasticsearch 7.x倒排索引聚合", "old_p1_name": "write_throughput", "old_p1": "42k docs/s",
        "old_p2_name": "storage_amplification", "old_p2": "2.8x", "old_issue": "JVM堆内存频繁Full GC且倒排索引空间膨胀达2.8倍月度存储成本居高不下",
        "new_title": "实时数仓迁移ClickHouse列存复盘-2026", "new_date": "2026-02-25",
        "new_tech": "ClickHouse ReplacingMergeTree列存+ZSTD压缩", "new_p1_name": "write_throughput", "new_p1": "320k rows/s",
        "new_p2_name": "storage_ratio与zstd_level", "new_p2": "0.35x / zstd_level=3", "new_k1": "ClickHouse", "new_k2": "320k", "new_k3": "0.35x",
        "old_k1": "42k", "old_k2": "2.8x",
        "linked_peer": "实时订单风控流式数仓设计",
    },
    {
        "topic": "gpu_scheduler_policy", "domain": "k8s_scheduling",
        "entity": "生产AI推理集群GPU调度与共享策略",
        "old_title": "GPU算力初版默认调度整卡独占-2025", "old_date": "2025-02-24",
        "old_tech": "默认kube-scheduler整卡独占分配", "old_p1_name": "avg_gpu_util", "old_p1": "29%",
        "old_p2_name": "job_queue_wait", "old_p2": "14min", "old_issue": "小参数模型独占整张24GB卡导致GPU平均利用率仅29%且分布式任务易发生死锁排队",
        "new_title": "GPU算力调度演进-Volcano与MPS-2026", "new_date": "2026-03-27",
        "new_tech": "Volcano Gang调度 + NVIDIA MPS 4路显存切分", "new_p1_name": "avg_gpu_util", "new_p1": "71%",
        "new_p2_name": "mps_slices与preempt_grace", "new_p2": "4路(6GB) / 30s", "new_k1": "Volcano", "new_k2": "71%", "new_k3": "30s",
        "old_k1": "29%", "old_k2": "14min",
        "linked_peer": "Kubernetes-Volcano算力调度管线架构",
    },
    {
        "topic": "edge_compute_runtime", "domain": "frontend_edge",
        "entity": "全球静态接入与边缘函数计算运行时",
        "old_title": "边缘接入初版中心OpenResty代理-2024", "old_date": "2024-10-19",
        "old_tech": "中心机房Nginx+OpenResty Lua集群", "old_p1_name": "cold_start_ms", "old_p1": "240ms",
        "old_p2_name": "global_ttfb_p95", "old_p2": "92ms", "old_issue": "跨洲访问回源RTT高且Lua进程热重载触发240ms冷启动抖动",
        "new_title": "边缘计算迁移Cloudflare-Workers架构-2026", "new_date": "2026-03-14",
        "new_tech": "Cloudflare Workers V8 Isolate边缘运行时", "new_p1_name": "cold_start_ms", "new_p1": "4.2ms",
        "new_p2_name": "global_ttfb_p95与kv_ttl", "new_p2": "18ms / 120s", "new_k1": "Workers", "new_k2": "4.2ms", "new_k3": "18ms",
        "old_k1": "240ms", "old_k2": "92ms",
        "linked_peer": "边缘计算RAG分层缓存架构设计",
    },
    {
        "topic": "feature_online_store", "domain": "mlops_pipeline",
        "entity": "实时推荐系统在线特征存储引擎",
        "old_title": "在线特征库初版RedisCluster方案-2025", "old_date": "2025-01-29",
        "old_tech": "Redis Cluster 6.2单线程分片", "old_p1_name": "feature_read_p99", "old_p1": "14.6ms",
        "old_p2_name": "cluster_ram_gb", "old_p2": "128GB", "old_issue": "热点用户批量MGET触发单核阻塞P99飙升至14.6ms且BGSAVE Fork需预留双倍内存",
        "new_title": "在线特征库迁移DragonflyDB实践-2026", "new_date": "2026-03-19",
        "new_tech": "DragonflyDB多线程Shared-Nothing与Dash哈希表", "new_p1_name": "feature_read_p99", "new_p1": "2.1ms",
        "new_p2_name": "cluster_ram_gb与无Fork快照", "new_p2": "54GB / dash_table", "new_k1": "DragonflyDB", "new_k2": "2.1ms", "new_k3": "54GB",
        "old_k1": "14.6ms", "old_k2": "128GB",
        "linked_peer": "实时推荐特征平台双存储架构",
    },
    {
        "topic": "model_quant_pipeline", "domain": "compiler_quant",
        "entity": "端侧8B模型低比特量化校准管线",
        "old_title": "端侧模型初版RTN-INT4量化记录-2025", "old_date": "2025-03-15",
        "old_tech": "RTN-INT4无校准均匀量化", "old_p1_name": "zh_rag_acc", "old_p1": "74.2%",
        "old_p2_name": "calib_samples", "old_p2": "32条", "old_issue": "激活异常值未加权保护导致表格数字抽取幻觉激增准确率跌至74.2%",
        "new_title": "模型量化管线演进-AWQ与IQ4-2026", "new_date": "2026-04-02",
        "new_tech": "AWQ激活感知+IQ4_XS重要性矩阵量化", "new_p1_name": "zh_rag_acc", "new_p1": "81.9%",
        "new_p2_name": "calib_samples与group_size", "new_p2": "512条 / group_size=128", "new_k1": "IQ4_XS", "new_k2": "81.9%", "new_k3": "512",
        "old_k1": "RTN-INT4", "old_k2": "74.2%",
        "linked_peer": "大模型量化吞吐与PPL基准复盘",
    },
    {
        "topic": "pg_vacuum_tuning", "domain": "db_internals",
        "entity": "核心交易PostgreSQL死元组回收策略",
        "old_title": "PostgreSQL默认Autovacuum配置-2024", "old_date": "2024-12-11",
        "old_tech": "全局默认autovacuum保守阈值", "old_p1_name": "vacuum_scale_factor", "old_p1": "0.20",
        "old_p2_name": "vacuum_cost_limit", "old_p2": "200", "old_issue": "千万行高频更新订单表死元组堆积导致索引膨胀3.4倍且临近XID回卷告警",
        "new_title": "PostgreSQL表级激进Autovacuum调优-2026", "new_date": "2026-02-20",
        "new_tech": "热点表级激进autovacuum+并行freeze清理", "new_p1_name": "vacuum_scale_factor", "new_p1": "0.02",
        "new_p2_name": "vacuum_cost_limit与naptime", "new_p2": "2400 / 15s", "new_k1": "0.02", "new_k2": "2400", "new_k3": "15s",
        "old_k1": "0.20", "old_k2": "200",
        "linked_peer": "PostgreSQL复制槽WAL暴涨事故处理",
    },
    {
        "topic": "tracing_sampling_policy", "domain": "observability",
        "entity": "全链路分布式追踪Trace采样策略",
        "old_title": "链路追踪初版头部1%随机采样-2025", "old_date": "2025-01-12",
        "old_tech": "Head-Based头部固定1%随机采样", "old_p1_name": "error_trace_capture", "old_p1": "1.2%",
        "old_p2_name": "monthly_storage", "old_p2": "8.4TB", "old_issue": "偶发5xx异常与长尾慢查询98.8%被提前丢弃导致排障无链路可查",
        "new_title": "链路追踪升级OTel尾部动态采样-2026", "new_date": "2026-03-08",
        "new_tech": "OpenTelemetry Collector Tail-Sampling尾部动态采样", "new_p1_name": "error_trace_capture", "new_p1": "100%",
        "new_p2_name": "slow_threshold与base_rate", "new_p2": "800ms / 15%", "new_k1": "Tail-Sampling", "new_k2": "800ms", "new_k3": "15%",
        "old_k1": "1.2%", "old_k2": "8.4TB",
        "linked_peer": "统一可观测性OTLP链路管线设计",
    },
    {
        "topic": "training_checkpoint_io", "domain": "mlops_pipeline",
        "entity": "千亿参数训练集群Checkpoint落盘机制",
        "old_title": "分布式训练初版同步NFS落盘方案-2024", "old_date": "2024-11-22",
        "old_tech": "同步阻塞写共享NFS单流文件", "old_p1_name": "ckpt_stall_sec", "old_p1": "142s",
        "old_p2_name": "io_bandwidth", "old_p2": "0.8GB/s", "old_issue": "每小时保存检查点阻塞所有GPU计算长达142秒有效训练MFU下降11%",
        "new_title": "分布式训练异步内存分片Checkpoint-2026", "new_date": "2026-03-25",
        "new_tech": "Host Pinned-Memory异步暂存+对象存储并发分片上传", "new_p1_name": "ckpt_stall_sec", "new_p1": "3.6s",
        "new_p2_name": "io_bandwidth与part_size", "new_p2": "14.5GB/s / 64MB", "new_k1": "3.6s", "new_k2": "14.5GB/s", "new_k3": "64MB",
        "old_k1": "142s", "old_k2": "0.8GB/s",
        "linked_peer": "Ray与DeepSpeed分布式训练排障手册",
    },
]


# --- 3C. 20 ZERO-METADATA IMPLICIT CONFLICT PAIRS (40 Markdown Notes: NO topic, status=active, NO superseded_by!) ---
IMPLICIT_PAIRS: List[Dict[str, Any]] = [
    {
        "key": "order_rpc_timeout", "domain": "networking_gateway",
        "system": "核心交易链路RPC调用",
        "old_title": "交易服务RPC超时与重试基准笔记", "old_date": "2024-09-14",
        "old_proto": "HTTP/1.1 KeepAlive", "param1": "order_rpc_timeout", "old_v1": "12.0s", "new_v1": "2.8s",
        "param2": "order_max_retries", "old_v2": "5次", "new_v2": "2次",
        "param3": "cb_error_rate", "old_v3": "15%", "new_v3": "5%",
        "new_title": "交易链路连接治理与超时收敛方案", "new_date": "2026-03-19",
        "new_proto": "gRPC HTTP/2",
        "why_old": "早期弱网跨机房依赖慢SQL查询，宽容超时12.0s和5次重试以保障成功率",
    },
    {
        "key": "raft_snapshot_threshold", "domain": "distributed_storage",
        "system": "元数据分片Raft状态机快照",
        "old_title": "元数据Raft日志压缩与快照配置备忘", "old_date": "2024-10-08",
        "old_proto": "LZ4压缩快照", "param1": "raft_snapshot_count", "old_v1": "100000", "new_v1": "25000",
        "param2": "raft_compaction_batch", "old_v2": "5000", "new_v2": "1200",
        "param3": "snapshot_codec", "old_v3": "lz4", "new_v3": "zstd",
        "new_title": "高并发分片Raft快照抖动优化记录", "new_date": "2026-02-26",
        "new_proto": "ZSTD流式快照",
        "why_old": "2024年写入量偏低，为减少磁盘I/O频率每10万条日志才触发一次快照",
    },
    {
        "key": "vllm_chunked_prefill", "domain": "llm_serving",
        "system": "在线对话集群vLLM调度批处理",
        "old_title": "vLLM在线服务Prefill与Swap部署记录", "old_date": "2024-11-02",
        "old_proto": "传统非分块Prefill", "param1": "max_num_batched_tokens", "old_v1": "2048", "new_v1": "8192",
        "param2": "enable_chunked_prefill", "old_v2": "false", "new_v2": "true",
        "param3": "vllm_swap_space_gb", "old_v3": "16GB", "new_v3": "4GB",
        "new_title": "长上下文推理TTFT与ITL均衡调优实践", "new_date": "2026-04-04",
        "new_proto": "Chunked Prefill混合调度",
        "why_old": "2024年模型平均提示词不足1K，关闭chunked_prefill避免小请求切分开销",
    },
    {
        "key": "qdrant_prod_quant", "domain": "vector_search",
        "system": "主站商品向量检索Qdrant内存配置",
        "old_title": "商品检索向量库全精度索引上线笔记", "old_date": "2025-01-16",
        "old_proto": "FP32无量化全内存索引", "param1": "qdrant_quant_mode", "old_v1": "none_fp32", "new_v1": "scalar_int8",
        "param2": "hnsw_ef_search", "old_v2": "64", "new_v2": "128",
        "param3": "vector_ram_budget", "old_v3": "96GB", "new_v3": "28GB",
        "new_title": "千万级商品向量索引内存压缩与重排方案", "new_date": "2026-03-21",
        "new_proto": "Scalar-INT8标量量化+2x重评分",
        "why_old": "初期仅300万商品向量，直接采用FP32全精度避免额外校准流程",
    },
    {
        "key": "envoy_cb_limits", "domain": "networking_gateway",
        "system": "支付入口Envoy熔断器与异常驱逐",
        "old_title": "支付网关Envoy熔断保护初期参数", "old_date": "2024-08-19",
        "old_proto": "静态连接上限保护", "param1": "envoy_max_connections", "old_v1": "1024", "new_v1": "4096",
        "param2": "envoy_max_pending_requests", "old_v2": "512", "new_v2": "128",
        "param3": "outlier_consecutive_5xx", "old_v3": "10次", "new_v3": "3次",
        "new_title": "支付核心入口Envoy快速熔断治理复盘", "new_date": "2026-02-17",
        "new_proto": "低排队高并发快速熔断",
        "why_old": "2024年单节点承载流量较小，放宽pending队列至512以吸收短暂抖动",
    },
    {
        "key": "kafka_producer_batch", "domain": "stream_processing",
        "system": "客户端埋点Kafka生产者批量压缩",
        "old_title": "埋点采集Kafka生产者吞吐参数配置", "old_date": "2024-12-03",
        "old_proto": "GZIP高压缩单副本确认", "param1": "kafka_linger_ms", "old_v1": "100ms", "new_v1": "12ms",
        "param2": "kafka_batch_size", "old_v2": "16KB", "new_v2": "128KB",
        "param3": "kafka_compression_acks", "old_v3": "gzip / acks=1", "new_v3": "lz4 / acks=all",
        "new_title": "高可靠埋点流Kafka低延迟与零丢失调优", "new_date": "2026-03-11",
        "new_proto": "LZ4快速压缩+全ISR确认",
        "why_old": "早期带宽吃紧优先使用GZIP极限压缩率并允许acks=1容忍极少数丢失",
    },
    {
        "key": "flink_checkpoint_mode", "domain": "stream_processing",
        "system": "实时风控Flink状态后端与检查点",
        "old_title": "风控Flink作业堆内状态与Checkpoint记录", "old_date": "2024-09-25",
        "old_proto": "HashMapStateBackend堆内状态", "param1": "flink_state_backend", "old_v1": "HashMapStateBackend", "new_v1": "RocksDBIncremental",
        "param2": "flink_checkpoint_interval", "old_v2": "180s", "new_v2": "30s",
        "param3": "flink_delivery_guarantee", "old_v3": "AT_LEAST_ONCE", "new_v3": "EXACTLY_ONCE",
        "new_title": "百GB风控状态Flink增量检查点稳定化方案", "new_date": "2026-01-28",
        "new_proto": "RocksDB增量Checkpoint+两阶段提交",
        "why_old": "2024年状态规模不足2GB，堆内HashMap读写最快且180s间隔减轻开销",
    },
    {
        "key": "prom_scrape_granularity", "domain": "observability",
        "system": "核心业务集群Prometheus指标抓取配置",
        "old_title": "Prometheus容器指标抓取周期设置笔记", "old_date": "2024-11-11",
        "old_proto": "分钟级低频抓取", "param1": "prom_scrape_interval", "old_v1": "60s", "new_v1": "15s",
        "param2": "prom_scrape_timeout", "old_v2": "30s", "new_v2": "10s",
        "param3": "prom_sample_limit", "old_v3": "50000", "new_v3": "200000",
        "new_title": "秒级故障感知Prometheus高频采集改造", "new_date": "2026-02-21",
        "new_proto": "15秒高频抓取+远程写入",
        "why_old": "单机Prometheus磁盘IOPS吃紧，通过拉长抓取周期到60s缓解写压力",
    },
    {
        "key": "k8s_hpa_stabilization", "domain": "k8s_scheduling",
        "system": "在线推理网关K8s HPA自动扩缩容",
        "old_title": "推理网关HPA基于CPU弹性伸缩参数", "old_date": "2025-02-09",
        "old_proto": "CPU利用率单指标伸缩", "param1": "hpa_scale_down_window", "old_v1": "600s", "new_v1": "180s",
        "param2": "hpa_scaling_metric", "old_v2": "cpu_target=80%", "new_v2": "qps_target=1200",
        "param3": "hpa_min_replicas", "old_v3": "3副本", "new_v3": "6副本",
        "new_title": "推理网关QPS自定义指标快速弹缩策略", "new_date": "2026-04-03",
        "new_proto": "KEDA+Prometheus QPS指标驱动",
        "why_old": "初期未接入自定义QPS指标适配器，仅靠CPU 80%阈值与10分钟保守缩容窗口",
    },
    {
        "key": "opa_policy_bundle", "domain": "security_auth",
        "system": "零信任OPA细粒度权限策略执行引擎",
        "old_title": "微服务OPA Sidecar权限校验部署记录", "old_date": "2024-10-22",
        "old_proto": "独立Sidecar HTTP调用", "param1": "opa_bundle_poll_s", "old_v1": "300s", "new_v1": "30s",
        "param2": "opa_decision_cache_ttl", "old_v2": "120s", "new_v2": "15s",
        "param3": "opa_runtime_mode", "old_v3": "sidecar_http", "new_v3": "wasm_inproc",
        "new_title": "低延迟进程内OPA-Wasm策略热更新实践", "new_date": "2026-03-15",
        "new_proto": "进程内Wasm沙箱编译执行",
        "why_old": "2024年采用官方Sidecar镜像降低业务侵入，拉长bundle轮询至300s减少控制面压力",
    },
    {
        "key": "triton_dynamic_batch", "domain": "compiler_quant",
        "system": "重排模型Triton动态批处理调度",
        "old_title": "Triton重排服务高吞吐动态合批参数", "old_date": "2024-12-18",
        "old_proto": "大批量吞吐优先调度", "param1": "max_queue_delay_us", "old_v1": "25000us", "new_v1": "4500us",
        "param2": "preferred_batch_size", "old_v2": "64", "new_v2": "16",
        "param3": "triton_instance_count", "old_v3": "2实例", "new_v3": "6实例",
        "new_title": "在线搜索重排Triton低尾延迟合批调优", "new_date": "2026-03-26",
        "new_proto": "低延迟小批+多并发实例流",
        "why_old": "离线回放压测追求单卡峰值吞吐，将排队等待拉长至25ms凑满64批量",
    },
    {
        "key": "pg_connection_pool", "domain": "db_internals",
        "system": "账务系统PostgreSQL连接池与工作内存",
        "old_title": "账务库PgBouncer会话池初期配置说明", "old_date": "2024-08-30",
        "old_proto": "Session级连接复用", "param1": "pgbouncer_pool_mode", "old_v1": "session", "new_v1": "transaction",
        "param2": "pg_max_client_conn", "old_v2": "600", "new_v2": "2400",
        "param3": "pg_work_mem", "old_v3": "64MB", "new_v3": "16MB",
        "new_title": "高并发账务库PgBouncer事务池收敛实践", "new_date": "2026-01-22",
        "new_proto": "Transaction级复用+Prepared缓存",
        "why_old": "2024年老框架依赖会话级临时表，不得不开启session模式并放大work_mem至64MB",
    },
    {
        "key": "innodb_flush_policy", "domain": "db_internals",
        "system": "订单MySQL主库InnoDB落盘与缓冲池",
        "old_title": "订单MySQL主机InnoDB吞吐优先参数", "old_date": "2024-11-19",
        "old_proto": "每秒异步刷Redo日志", "param1": "innodb_flush_log_at_trx_commit", "old_v1": "2", "new_v1": "1",
        "param2": "innodb_buffer_pool_size", "old_v2": "32GB", "new_v2": "96GB",
        "param3": "innodb_io_capacity", "old_v3": "2000", "new_v3": "12000",
        "new_title": "核心订单库双一强一致落盘与NVMe调优", "new_date": "2026-02-28",
        "new_proto": "严格双一事务刷盘+大缓冲池",
        "why_old": "旧SATA SSD盘写IOPS不足，通过设为2牺牲1秒崩溃持久性换取写吞吐",
    },
    {
        "key": "cdn_stale_revalidate", "domain": "frontend_edge",
        "system": "静态资源网关CDN回源与缓存控制",
        "old_title": "门户CDN静态缓存与极限压缩配置", "old_date": "2024-09-10",
        "old_proto": "长陈旧容忍+最高压缩级别", "param1": "stale_while_revalidate", "old_v1": "3600s", "new_v1": "60s",
        "param2": "cdn_origin_timeout", "old_v2": "20s", "new_v2": "3.5s",
        "param3": "brotli_comp_level", "old_v3": "11级", "new_v3": "5级",
        "new_title": "边缘网关低回源延迟与动态Brotli优化", "new_date": "2026-03-09",
        "new_proto": "短陈旧校验+实时低CPU压缩",
        "why_old": "2024年静态包体较大且源站不稳，使用Brotli 11级与3600s长容忍保可用性",
    },
    {
        "key": "sse_backpressure_cfg", "domain": "frontend_edge",
        "system": "对话网关FastAPI-SSE流式背压参数",
        "old_title": "对话接口SSE流式推送初版缓冲参数", "old_date": "2025-01-25",
        "old_proto": "大队列宽松断连回收", "param1": "sse_queue_maxsize", "old_v1": "256", "new_v1": "64",
        "param2": "sse_disconnect_timeout", "old_v2": "15.0s", "new_v2": "3.0s",
        "param3": "sse_ping_interval", "old_v3": "30s", "new_v3": "10s",
        "new_title": "FastAPI异步并发与SSE流式背压收紧记录", "new_date": "2026-04-07",
        "new_proto": "小队列严背压+快速协程取消",
        "why_old": "早期客户端弱网频繁重连，放大队列至256与15秒宽容超时导致僵尸推理槽位堆积",
    },
    {
        "key": "ray_object_plasma", "domain": "mlops_pipeline",
        "system": "多模态离线预处理Ray对象存储配置",
        "old_title": "Ray数据预处理集群Plasma内存配置", "old_date": "2024-10-29",
        "old_proto": "小内存池默认/tmp溢出", "param1": "ray_object_store_gb", "old_v1": "24GB", "new_v1": "80GB",
        "param2": "ray_spill_directory", "old_v2": "/tmp/ray", "new_v2": "/nvme/ray_spill",
        "param3": "ray_task_max_retries", "old_v3": "1次", "new_v3": "4次",
        "new_title": "百万PDF解析Ray集群对象存储与容错调优", "new_date": "2026-02-15",
        "new_proto": "大Plasma池+专用NVMe Spill盘",
        "why_old": "2024年仅处理小批量纯文本，24GB默认内存池与/tmp根目录即可满足需求",
    },
    {
        "key": "vault_kms_rotation", "domain": "security_auth",
        "system": "敏感用户字段Vault KMS加密与轮换",
        "old_title": "用户隐私字段Vault加密初版规范", "old_date": "2024-07-18",
        "old_proto": "RSA-2048非对称加解密", "param1": "vault_key_cipher", "old_v1": "RSA-2048", "new_v1": "AES-256-GCM",
        "param2": "kms_rotate_days", "old_v2": "365天", "new_v2": "90天",
        "param3": "kms_cache_entries", "old_v3": "1000", "new_v3": "16384",
        "new_title": "合规审计后Vault Transit对称加密升级记录", "new_date": "2026-01-20",
        "new_proto": "AES-256-GCM硬件加速+季度轮换",
        "why_old": "2024年接口QPS较低，直接沿用RSA-2048与按年轮换简化运维复杂度",
    },
    {
        "key": "coredns_resolver_cfg", "domain": "k8s_scheduling",
        "system": "容器集群CoreDNS解析缓存与ndots",
        "old_title": "K8s集群CoreDNS默认缓存与域名配置", "old_date": "2024-12-14",
        "old_proto": "长缓存默认ndots=5", "param1": "coredns_cache_ttl", "old_v1": "300s", "new_v1": "30s",
        "param2": "coredns_max_concurrent", "old_v2": "256", "new_v2": "1024",
        "param3": "pod_dns_ndots", "old_v3": "5", "new_v3": "2",
        "new_title": "微服务爆发期CoreDNS高并发解析重构", "new_date": "2026-03-07",
        "new_proto": "NodeLocalDNSCache+低ndots",
        "why_old": "初期集群Pod不足500个，保持Kubernetes默认ndots=5与300s长缓存",
    },
    {
        "key": "clickhouse_merge_cfg", "domain": "stream_processing",
        "system": "日志中心ClickHouse分区合并与生命周期",
        "old_title": "日志分析ClickHouse合并池默认参数", "old_date": "2024-11-27",
        "old_proto": "保守小合并池长周期保留", "param1": "max_parts_per_partition", "old_v1": "300", "new_v1": "1200",
        "param2": "background_pool_size", "old_v2": "8", "new_v2": "32",
        "param3": "log_table_ttl_days", "old_v3": "180天", "new_v3": "45天",
        "new_title": "高吞吐日志ClickHouse防TooManyParts调优", "new_date": "2026-02-24",
        "new_proto": "高并发后台合并+45天热冷分层",
        "why_old": "2024年日志写入批次规范且盘空间富余，保留180天在线热数据与8线程合并",
    },
    {
        "key": "deepspeed_zero_stage", "domain": "compiler_quant",
        "system": "垂直领域大模型微调DeepSpeed ZeRO配置",
        "old_title": "8卡微调DeepSpeed-ZeRO2内存卸载记录", "old_date": "2025-01-14",
        "old_proto": "ZeRO-2+CPU Offload", "param1": "deepspeed_zero_stage", "old_v1": "ZeRO-2", "new_v1": "ZeRO-3",
        "param2": "train_micro_batch", "old_v2": "1", "new_v2": "4",
        "param3": "cpu_offload_grad_clip", "old_v3": "offload_cpu=true / clip=2.0", "new_v3": "offload_cpu=false / clip=1.0",
        "new_title": "A100集群全参数微调DeepSpeed-ZeRO3加速方案", "new_date": "2026-03-29",
        "new_proto": "ZeRO-3全分片无CPU卸载",
        "why_old": "早期在24GB消费卡集群微调14B模型，被迫开启CPU Offload且micro_batch设为1",
    },
]


# --- 3D. 10 3-STAGE EVOLUTION CHAINS (30 Markdown Notes: 5 explicit + 5 zero-metadata implicit) ---
EVOLUTION_CHAINS: List[Dict[str, Any]] = [
    {
        "key": "chain_embed_model", "domain": "vector_search", "explicit": True,
        "system": "知识库文档语义向量化模型",
        "v1": ("文档向量化v1-Word2Vec与TFIDF-2024", "2024-03-15", "Word2Vec+TFIDF加权平均", "embed_dim=300", "mrr_score=0.54", "缺乏上下文语义区分一词多义能力差"),
        "v2": ("文档向量化v2-BGE-Large中文-2025", "2025-04-12", "BGE-Large-zh-v1.5单模态稠密", "embed_dim=1024", "mrr_score=0.76", "最大输入仅512 Token长技术文档截断严重"),
        "v3": ("文档向量化v3-BGE-M3长窗多路-2026", "2026-03-10", "BGE-M3稠密+稀疏8192上下文", "embed_dim=1024 / ctx=8192", "mrr_score=0.89", "原生支持中英混合代码与8K长上下文"),
    },
    {
        "key": "chain_reranker_arch", "domain": "vector_search", "explicit": True,
        "system": "检索精排模型推理引擎",
        "v1": ("检索精排v1-BM25规则加权-2024", "2024-04-08", "BM25词频与标题权重规则", "rerank_latency=2ms", "ndcg_at_5=0.61", "无法捕捉同义改写与跨语种语义匹配"),
        "v2": ("检索精排v2-PyTorch-FP32交叉编码-2025", "2025-03-20", "BGE-Reranker-Base PyTorch FP32", "rerank_latency=185ms", "ndcg_at_5=0.81", "精度大涨但CPU/小显存单次精排耗时高达185ms"),
        "v3": ("检索精排v3-ONNX-INT8量化引擎-2026", "2026-02-27", "BGE-Reranker ONNX INT8静态量化", "rerank_latency=24ms", "ndcg_at_5=0.84", "配合BFCArena调优实现7.7倍推理提速"),
    },
    {
        "key": "chain_storage_fs", "domain": "distributed_storage", "explicit": True,
        "system": "核心元数据底层存储栈",
        "v1": ("元数据存储v1-Ceph-HDD三副本-2024", "2024-05-11", "Ceph RBD机械盘三副本", "rand_read_iops=18K", "p99_read_ms=14.2ms", "跨网络三副本写放大叠加机械寻道尾延迟飙高"),
        "v2": ("元数据存储v2-本地NVMe-RocksDB-2025", "2025-05-14", "本地PCIe4 NVMe + RocksDB-v8", "rand_read_iops=185K", "p99_read_ms=0.89ms", "LSM后台Compaction仍周期性引发写停顿"),
        "v3": ("元数据存储v3-LeanStore-io_uring-2026", "2026-03-11", "LeanStore-NVMe + io_uring QD=64", "rand_read_iops=462K", "p99_read_ms=0.185ms", "指针摆动缓冲区与异步轮询消除LSM抖动"),
    },
    {
        "key": "chain_gateway_proto", "domain": "networking_gateway", "explicit": True,
        "system": "公网边缘入口接入传输协议",
        "v1": ("边缘入口v1-Nginx-HTTP1.1-2024", "2024-02-22", "Nginx四层代理+HTTP/1.1短连接", "peak_rps=8500", "edge_p99=88ms", "队头阻塞严重且TLS握手耗费2个完整RTT"),
        "v2": ("边缘入口v2-Envoy-HTTP2多路复用-2025", "2025-04-18", "Envoy TLS1.3 + HTTP/2多路复用", "peak_rps=29000", "edge_p99=31ms", "移动端弱网丢包仍触发TCP层整条连接队头阻塞"),
        "v3": ("边缘入口v3-Envoy-HTTP3-QUIC-2026", "2026-03-06", "Envoy HTTP/3 QUIC + 0-RTT连接迁移", "peak_rps=54000", "edge_p99=14.5ms", "基于UDP独立流复用彻底消除弱网TCP队头阻塞"),
    },
    {
        "key": "chain_log_pipeline", "domain": "observability", "explicit": True,
        "system": "全量业务日志采集与存储管线",
        "v1": ("日志管线v1-Logstash直写ES-2024", "2024-06-05", "Logstash JVM采集直写ES", "ingest_mb_s=45MB/s", "monthly_cost=38万元", "Logstash单实例内存占用4GB且流量突增易拖垮ES"),
        "v2": ("日志管线v2-FluentBit加Kafka削峰-2025", "2025-05-09", "FluentBit C采集+Kafka+ES冷热分离", "ingest_mb_s=190MB/s", "monthly_cost=24万元", "缓解了背压但ES全字段倒排存储开销依然高昂"),
        "v3": ("日志管线v3-Vector加ClickHouse-2026", "2026-04-01", "Rust Vector.dev + ClickHouse列存", "ingest_mb_s=620MB/s", "monthly_cost=9.5万元", "ZSTD列式压缩将月度硬件成本砍去75%"),
    },
    # 5 ZERO-METADATA IMPLICIT 3-stage chains (topic="", status="active", superseded_by="")
    {
        "key": "chain_llm_decode", "domain": "llm_serving", "explicit": False,
        "system": "对话大模型在线解码引擎",
        "v1": ("对话服务原生HF-Generate上线备忘", "2024-03-19", "HuggingFace Transformers逐条generate", "decode_tps=11.2", "max_batch=1", "无连续批处理导致显存利用率极低"),
        "v2": ("对话集群PagedAttention高并发改造记录", "2025-03-26", "vLLM PagedAttention FP16连续批处理", "decode_tps=68.5", "max_batch=16", "吞吐跃升6倍但长上下文KV显存仍紧缺"),
        "v3": ("对话引擎FP8量化与Eagle2投机解码实践", "2026-04-08", "vLLM FP8-E4M3 + Eagle-2草稿投机解码", "decode_tps=164.0", "max_batch=52", "单卡吞吐突破164 tok/s且零质量衰减"),
    },
    {
        "key": "chain_auth_gateway", "domain": "security_auth", "explicit": False,
        "system": "跨团队内部接口鉴权机制",
        "v1": ("内部API静态密钥鉴权说明", "2024-04-14", "配置文件静态32位API-Key", "key_bits=32char", "revoke_delay=3600s", "密钥硬编码泄露风险高且吊销需重启服务"),
        "v2": ("统一OAuth2中心令牌网关落地总结", "2025-04-21", "OAuth2 RS256中心授权服务器", "key_bits=2048bit", "revoke_delay=600s", "中心鉴权节点成为高并发链路额外延迟瓶颈"),
        "v3": ("零信任SPIFFE短证书与本地OPA校验方案", "2026-03-17", "SPIFFE X.509 mTLS + 本地OPA-Wasm", "cert_ttl=3600s", "revoke_delay=15s", "彻底去中心化校验并将权限吊销生效缩至15秒"),
    },
    {
        "key": "chain_k8s_cni", "domain": "k8s_scheduling", "explicit": False,
        "system": "容器集群Pod跨节点网络CNI插件",
        "v1": ("容器网络Flannel-VXLAN初期配置", "2024-05-06", "Flannel UDP/VXLAN隧道封装", "cni_mtu=1450", "pod_pps=42K", "二次封包解包损耗大量CPU且不支持精细网络策略"),
        "v2": ("生产集群Calico-BGP路由网络方案", "2025-03-12", "Calico BGP IP-in-IP三层路由", "cni_mtu=1480", "pod_pps=145K", "千节点规模下iptables规则膨胀至数万条"),
        "v3": ("大规模集群Cilium-eBPF直连路由实践", "2026-02-23", "Cilium eBPF Native DirectRouting", "cni_mtu=1500", "pod_pps=410K", "完全替代kube-proxy实现O(1)哈希表转发"),
    },
    {
        "key": "chain_feature_sync", "domain": "mlops_pipeline", "explicit": False,
        "system": "推荐排序用户行为特征同步链路",
        "v1": ("推荐特征Hive离线T加1批处理作业", "2024-04-27", "Hive SQL夜间全量T+1导出", "feature_freshness=24h", "feature_miss_rate=8.5%", "新用户冷启动当日完全无实时行为特征"),
        "v2": ("用户行为特征Spark微批分钟级同步", "2025-05-19", "Spark Streaming 5分钟微批聚合", "feature_freshness=5min", "feature_miss_rate=1.8%", "大促瞬时兴趣漂移仍存在数分钟滞后"),
        "v3": ("实时推荐Flink加DragonflyDB秒级特征流", "2026-03-20", "Flink流式窗口+DragonflyDB在线写入", "feature_freshness=1.2s", "feature_miss_rate=0.05%", "点击行为1.2秒内生效驱动排序CTR提升4.3%"),
    },
    {
        "key": "chain_edge_cache", "domain": "frontend_edge", "explicit": False,
        "system": "高并发知识页面边缘缓存体系",
        "v1": ("单机房Varnish页面缓存部署笔记", "2024-05-23", "单中心Varnish内存反代缓存", "cache_hit_ratio=71%", "purge_latency=90s", "跨区域访问慢且全量清缓存需90秒传播"),
        "v2": ("多区域Nginx边缘ProxyCache方案", "2025-04-28", "三地Nginx ProxyCache分层回源", "cache_hit_ratio=86%", "purge_latency=18s", "缓存一致性依赖定时刷新存在短暂脏页"),
        "v3": ("全球边缘Worker加反向索引主动清理架构", "2026-03-28", "Cloudflare Worker + Doc_ID事件总线失效", "cache_hit_ratio=97.2%", "purge_latency=0.4s", "文档更新400ms内精准清除全球边缘节点"),
    },
]


# --- 3E. 20 MULTIMODAL-BEARING NOTES (8 Dark Terminals + 6 Bar Charts + 6 Arch Diagrams) ---
# IMPORTANT: Unique facts queried by `multimodal` QA live EXCLUSIVELY inside image pixels (NOT duplicated in text)!
MULTIMODAL_NOTES: List[Dict[str, Any]] = [
    # 8 Dark Terminal OCR Incident Postmortems
    {
        "title": "Raft元数据集群脑裂排障实录", "date": "2026-03-15", "domain": "distributed_storage",
        "image": "term_raft_lease_panic.png", "caption": "Raft租约过期终端排障截图", "noise_img": "icon_badge_64.png",
        "summary": "2026年3月14日凌晨分布式配置中心元数据分片发生主节点异常退位告警，伴随上游写入短时抖动。底层状态机快照运行于 [[NVMe存储引擎深度调优手册]] 对应的高性能裸金属节点，关联锁机制参见 [[分布式锁弃用Redlock迁移etcd租约-2026]]。",
        "text_fact": ("故障触发分片组规模", "cluster_shard_count = 12分片", "12分片"),
        "links": ["NVMe存储引擎深度调优手册", "分布式锁弃用Redlock迁移etcd租约-2026", "分布式存储引擎选型与跨页压测报告"],
    },
    {
        "title": "ONNXRuntime内存池排障笔记", "date": "2026-04-08", "domain": "llm_serving",
        "image": "term_ort_arena_oom.png", "caption": "ONNXRuntime内存溢出修复截图", "noise_img": None,
        "summary": "在配合 [[推理引擎KV-Cache量化升级记录-2026]] 部署交叉编码重排容器时，线上容器出现周期性内存持续攀升并触发 cgroup 强杀。现场捕获的异常码、YAML 内存池修复配置项与压测峰值下降数据完整记录于下方终端截图。",
        "text_fact": ("重排服务部署容器规格", "rerank_pod_limit = 8GiB", "8GiB"),
        "links": ["推理引擎KV-Cache量化升级记录-2026", "检索精排v3-ONNX-INT8量化引擎-2026", "Triton重排动态合批性能规范"],
    },
    {
        "title": "PostgreSQL复制槽WAL暴涨事故处理", "date": "2026-02-28", "domain": "db_internals",
        "image": "term_pg_wal_bloat.png", "caption": "PG复制槽磁盘告警处理截图", "noise_img": "icon_status_80.png",
        "summary": "下游实时数仓 [[实时订单风控流式数仓设计]] 在滚动升级 CDC 连接器期间遗留僵尸逻辑复制槽，引发主库磁盘空间逼近红线。具体的告警编号、残留槽名及 postgresql.conf 加固配置已保存至值班终端实录截图，同时建议联动检查 [[PostgreSQL表级激进Autovacuum调优-2026]]。",
        "text_fact": ("主库数据盘总容量", "pg_primary_nvme_tb = 7.68TB", "7.68TB"),
        "links": ["实时订单风控流式数仓设计", "订单库CDC迁移Debezium逻辑解码-2026", "PostgreSQL表级激进Autovacuum调优-2026"],
    },
    {
        "title": "vLLM多卡NCCL集合通信卡死排障", "date": "2026-03-23", "domain": "llm_serving",
        "image": "term_vllm_nccl_hang.png", "caption": "vLLM四卡NCCL超时终端日志", "noise_img": None,
        "summary": "72B 旗舰推理节点在长上下文并发高峰出现多卡张量并行通信卡死并触发看门狗重启。该节点由 [[Kubernetes-Volcano算力调度管线架构]] 分配 NVLink 拓扑亲和，完整报错码与 InfiniBand 环境变量补丁见下方终端实录。",
        "text_fact": ("互联网络接口型号", "ib_nic_model = ConnectX-7-200G", "ConnectX-7-200G"),
        "links": ["推理引擎KV-Cache量化升级记录-2026", "Kubernetes-Volcano算力调度管线架构", "Ray与DeepSpeed分布式训练排障手册"],
    },
    {
        "title": "Cilium-eBPF验证器复杂度排障实录", "date": "2026-03-19", "domain": "networking_gateway",
        "image": "term_ebpf_verifier_reject.png", "caption": "Cilium-eBPF验证器拒载终端日志", "noise_img": "divider_blue_960x32.png",
        "summary": "在将生产网格切换至 [[服务网格数据面演进-Cilium-eBPF-2026]] 期间，部分边缘节点因复杂网络策略叠加导致内核 BPF 程序加载被拒。具体错误码、指令上限数值及 sysctl/ConfigMap 加固参数保存在下方终端截图。",
        "text_fact": ("灰度升级受影响节点数", "affected_edge_nodes = 14节点", "14节点"),
        "links": ["服务网格数据面演进-Cilium-eBPF-2026", "云原生网关与服务网格吞吐延迟基准报告", "容器网络eBPF直连与连接追踪手册"],
    },
    {
        "title": "Kafka订单主题ISR缩容风暴复盘", "date": "2026-03-03", "domain": "stream_processing",
        "image": "term_kafka_isr_shrink.png", "caption": "Kafka-ISR缩容告警终端日志", "noise_img": None,
        "summary": "大促流量洪峰期间，支撑 [[实时订单风控流式数仓设计]] 的消息集群发生连续分区同步副本集合抖动，上游 [[订单库CDC迁移Debezium逻辑解码-2026]] 写入短暂阻塞。具体报错码与 broker 端三项核心容错配置参数保存在下方终端截图。",
        "text_fact": ("消息集群物理Broker规模", "kafka_broker_nodes = 5台裸金属", "5台裸金属"),
        "links": ["实时订单风控流式数仓设计", "订单库CDC迁移Debezium逻辑解码-2026", "流式数仓与湖仓一体CDC延迟对比白皮书"],
    },
    {
        "title": "CoreDNS连接追踪表耗尽排障实录", "date": "2026-03-12", "domain": "k8s_scheduling",
        "image": "term_k8s_coredns_conntrack.png", "caption": "K8s-CoreDNS连接追踪丢包截图", "noise_img": None,
        "summary": "容器集群在 [[K8s弹性算力迁移Karpenter实践-2026]] 快速弹起数百新业务 Pod 后，节点内核出现大量 UDP 域名解析丢包。具体报错码、内核扩容上限与 Pod 解析配置补丁完整记录于下方终端截图。",
        "text_fact": ("受影响微服务集群规模", "cluster_pod_scale = 4200Pod", "4200Pod"),
        "links": ["K8s弹性算力迁移Karpenter实践-2026", "Kubernetes集群GPU调度与冷启动性能报告", "容器网络eBPF直连与连接追踪手册"],
    },
    {
        "title": "TiKV协处理器大扫描OOM故障复盘", "date": "2026-03-05", "domain": "db_internals",
        "image": "term_tikv_coprocessor_oom.png", "caption": "TiKV协处理器OOM终端日志", "noise_img": None,
        "summary": "离线报表慢查询误打核心 TiKV 存储节点导致下推计算模块内存打满崩溃。结合 [[分布式锁弃用Redlock迁移etcd租约-2026]] 与 [[NVMe存储引擎深度调优手册]] 经验，现场异常码及 tikv.toml 加固阈值已保存至下方运维截图。",
        "text_fact": ("TiKV集群Region总数量", "tikv_total_regions = 86000个", "86000个"),
        "links": ["NVMe存储引擎深度调优手册", "分布式存储引擎选型与跨页压测报告", "多云数据库灾备与事务隔离规范"],
    },

    # 6 Colorful Benchmark Bar Chart Notes
    {
        "title": "多模态图片分级路由策略", "date": "2026-03-20", "domain": "vector_search",
        "image": "chart_vlm_triage_perf.png", "caption": "多模态分级路由性能对比图", "noise_img": None,
        "summary": "为避免将知识库内所有图片盲目送入视觉大模型拖垮索引速度，配合 [[父子块与标题树切分优化-2026]] 设计三级分流漏斗：分辨率宽或高 `< 120px` 的图标或宽高比 `> 7.5:1` 的横幅零开销过滤；高密度文本截图（字符 `>= 75` 且彩色像素比 `< 0.08`）走本地 RapidOCR；图表流程图走 VLM 语义合成。三种方案实测耗时与召回对比详见下方柱状图。",
        "text_fact": ("图片过滤像素与宽高比红线", "min_size=120px / max_aspect=7.5", "120px"),
        "links": ["父子块与标题树切分优化-2026", "双层Hash块级增量同步机制", "CRAG三区间冲突感知状态机设计"],
    },
    {
        "title": "2026Q1核心网关压测复盘", "date": "2026-03-05", "domain": "networking_gateway",
        "image": "chart_gateway_bbr_p99.png", "caption": "2026Q1网关压测P99对比图", "noise_img": "divider_slate_1000x36.png",
        "summary": "针对 [[网关限流v2-自适应令牌桶演进-2026]] 上线后的 8 节点 16C32G 核心订单网关集群，使用 wrk2 执行 4 小时混合压测，全链路请求异常错误率控制在 `0.012%` 且无雪崩击穿。三代限流架构的峰值吞吐与转发尾延迟实测对比详见下方柱状图。",
        "text_fact": ("核心网关压测集群规格与错误率", "8节点16C32G / error_rate=0.012%", "0.012%"),
        "links": ["网关限流v2-自适应令牌桶演进-2026", "微服务通信迁移gRPC-Protobuf复盘-2026", "云原生网关与服务网格吞吐延迟基准报告"],
    },
    {
        "title": "NVMe存储引擎随机读基准复盘", "date": "2026-03-11", "domain": "distributed_storage",
        "image": "chart_nvme_iops.png", "caption": "NVMe存储引擎随机读IOPS柱状图", "noise_img": None,
        "summary": "配合 [[NVMe存储引擎深度调优手册]] 与白皮书 [[分布式存储引擎选型与跨页压测报告]]，在企业级 PCIe 4.0 NVMe 裸金属上对三款主流嵌入式 KV 引擎进行了 4KB 随机点查吞吐实测，各引擎详细 IOPS 与缓存配置见下方柱状图。",
        "text_fact": ("随机读压测线程并发数", "fio_numjobs = 32线程", "32线程"),
        "links": ["NVMe存储引擎深度调优手册", "分布式存储引擎选型与跨页压测报告", "元数据存储v3-LeanStore-io_uring-2026"],
    },
    {
        "title": "大模型量化吞吐与PPL基准复盘", "date": "2026-04-05", "domain": "compiler_quant",
        "image": "chart_quant_ppl_latency.png", "caption": "大模型量化吞吐与PPL对比柱状图", "noise_img": None,
        "summary": "为验证 [[模型量化管线演进-AWQ与IQ4-2026]] 与 [[推理引擎KV-Cache量化升级记录-2026]] 在单卡上的综合收益，我们在统一测试集上对比了四种主流数值精度方案的生成吞吐与语言模型困惑度，详细双轴柱状对比数据见下方图表。",
        "text_fact": ("基准评测上下文输入长度", "bench_prompt_tokens = 2048", "2048"),
        "links": ["模型量化管线演进-AWQ与IQ4-2026", "推理引擎KV-Cache量化升级记录-2026", "2026端侧大模型量化与异构推理评测白皮书", "大模型推理与量化技术图谱MOC"],
    },
    {
        "title": "服务网格东西向转发延迟实测", "date": "2026-03-18", "domain": "networking_gateway",
        "image": "chart_mesh_p99.png", "caption": "服务网格东西向P99额外开销对比图", "noise_img": None,
        "summary": "配合 [[服务网格数据面演进-Cilium-eBPF-2026]] 验收，在 12 节点 Kubernetes 集群对三类主流服务网格进行了东西向 mTLS 报文延迟和单 Pod 代理内存占用的横向压测，完整实测对比结果见下方柱状图。",
        "text_fact": ("服务网格压测长连接并发", "fortio_conns = 2000并发", "2000并发"),
        "links": ["服务网格数据面演进-Cilium-eBPF-2026", "云原生网关与服务网格吞吐延迟基准报告", "零信任微服务mTLS与OPA策略架构"],
    },
    {
        "title": "千万级向量索引Recall与QPS压测", "date": "2026-03-23", "domain": "vector_search",
        "image": "chart_ann_recall_qps.png", "caption": "千万级向量索引吞吐与召回率柱状图", "noise_img": None,
        "summary": "基于 [[向量检索引擎迁移Qdrant复盘-2026]] 与白皮书 [[向量检索索引算法HNSW与DiskANN对比评测]]，我们在千万条 1024 维 BGE-M3 向量集合上实测对比了三类主流近似最近邻索引的内存成本、查询吞吐和召回表现，详见下方双轴柱状图。",
        "text_fact": ("向量检索测试向量维度与总量", "10M条1024维向量", "10M条"),
        "links": ["向量检索引擎迁移Qdrant复盘-2026", "向量检索索引算法HNSW与DiskANN对比评测", "双链图谱度去偏扩散召回算法"],
    },

    # 6 Colorful Architecture Flow Diagram Notes
    {
        "title": "实时订单风控流式数仓设计", "date": "2026-03-02", "domain": "stream_processing",
        "image": "diag_risk_stream_arch.png", "caption": "实时风控流式数仓架构图", "noise_img": None,
        "summary": "核心订单主库变更经 [[订单库CDC迁移Debezium逻辑解码-2026]] 流入实时数仓，上游主库复制槽规范参见 [[PostgreSQL复制槽WAL暴涨事故处理]]，OLAP 底座采用 [[实时数仓迁移ClickHouse列存复盘-2026]]。完整接入组件、Kafka 分区、Flink 窗口与死信容灾 SLA 定义于下方系统架构图。",
        "text_fact": ("风控规则引擎日均处理事件量", "daily_risk_events = 2.8亿条", "2.8亿条"),
        "links": ["PostgreSQL复制槽WAL暴涨事故处理", "实时数仓迁移ClickHouse列存复盘-2026", "流式数仓与湖仓一体CDC延迟对比白皮书"],
    },
    {
        "title": "零信任微服务mTLS与OPA策略架构", "date": "2026-02-25", "domain": "security_auth",
        "image": "diag_zero_trust_mtls.png", "caption": "零信任微服务mTLS身份与OPA架构图", "noise_img": None,
        "summary": "为落实 [[网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026]] 安全合规要求，集群内部取消基于 IP 白名单的粗放信任，全面部署工作负载短证书签发与本地策略引擎。证书签发链、轮换周期、密钥托管与审计队列拓扑见下方架构流程图。",
        "text_fact": ("已接入零信任网格的微服务数量", "zt_enrolled_services = 186个服务", "186个服务"),
        "links": ["网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026", "服务网格数据面演进-Cilium-eBPF-2026", "企业密钥托管与合规审计手册"],
    },
    {
        "title": "统一可观测性OTLP链路管线设计", "date": "2026-03-10", "domain": "observability",
        "image": "diag_otel_observability.png", "caption": "统一可观测性OTLP采集与尾部采样架构图", "noise_img": None,
        "summary": "整合 [[监控指标存储迁移VictoriaMetrics集群-2026]] 与 [[链路追踪升级OTel尾部动态采样-2026]] 后，业务容器统一通过标准探针上报指标与链路。采集协议端口、动态采样策略、各后端保留周期及告警升级超时完整定义于下方管线架构图。",
        "text_fact": ("OTelCollector无状态网关副本数", "otel_gateway_replicas = 12副本", "12副本"),
        "links": ["监控指标存储迁移VictoriaMetrics集群-2026", "链路追踪升级OTel尾部动态采样-2026", "日志管线v3-Vector加ClickHouse-2026"],
    },
    {
        "title": "实时推荐特征平台双存储架构", "date": "2026-03-21", "domain": "mlops_pipeline",
        "image": "diag_mlops_feature_store.png", "caption": "实时推荐特征平台双存储架构图", "noise_img": None,
        "summary": "基于 [[在线特征库迁移DragonflyDB实践-2026]] 构建线上线下一致的实时特征平台，支撑排序模型毫秒级特征拼接。实时事件流、微批窗口、在线特征 TTL、推理路由批量与离线漂移校验标准详见下方架构图。",
        "text_fact": ("线上注册活跃特征组数量", "active_feature_groups = 340组", "340组"),
        "links": ["在线特征库迁移DragonflyDB实践-2026", "Triton重排动态合批性能规范", "Ray与DeepSpeed分布式训练排障手册"],
    },
    {
        "title": "边缘计算RAG分层缓存架构设计", "date": "2026-03-24", "domain": "frontend_edge",
        "image": "diag_edge_rag_cache.png", "caption": "边缘计算RAG分层缓存与反向索引失效架构图", "noise_img": None,
        "summary": "将 [[分层缓存反向索引失效设计-2026]] 与 [[边缘计算迁移Cloudflare-Workers架构-2026]] 深度融合，把高频知识问答下沉至全球边缘节点执行两级短路。冷启动指标、两级缓存阈值及跨区域反向索引失效广播延迟见下方架构图。",
        "text_fact": ("已覆盖全球边缘POP节点总数", "global_edge_pops = 42个POP", "42个POP"),
        "links": ["分层缓存反向索引失效设计-2026", "边缘计算迁移Cloudflare-Workers架构-2026", "双层Hash块级增量同步机制"],
    },
    {
        "title": "Kubernetes-Volcano算力调度管线架构", "date": "2026-03-28", "domain": "k8s_scheduling",
        "image": "diag_volcano_gpu_sched.png", "caption": "Kubernetes-Volcano算力切分与调度管线图", "noise_img": None,
        "summary": "配合 [[GPU算力调度演进-Volcano与MPS-2026]] 与白皮书 [[Kubernetes集群GPU调度与冷启动性能报告]]，统一纳管在线推理与离线微调 GPU 池。队列插件、显存切分规格、拓扑装箱及抢占宽限机制完整绘制于下方架构图。",
        "text_fact": ("纳管GPU物理卡总规模", "managed_gpu_cards = 256张", "256张"),
        "links": ["GPU算力调度演进-Volcano与MPS-2026", "Kubernetes集群GPU调度与冷启动性能报告", "vLLM多卡NCCL集合通信卡死排障"],
    },
]


# --- 3F. 20 CORE SUBSYSTEM PILLAR / DEEP-DIVE NOTES (Engineered for rich 6-10 / 3-5 / 1-2 degree buckets!) ---
CORE_PILLAR_NOTES: List[Dict[str, Any]] = [
    {
        "title": "双层Hash块级增量同步机制", "date": "2026-03-25", "domain": "mlops_pipeline", "pillar": True,
        "facts": [
            ("两级Hash检测字段", "SQLite同时维护 `documents.file_hash`（文件级）与 `children.chunk_hash`（块级）", "file_hash", "chunk_hash"),
            ("未变更文件扫描耗时", "当 `file_hash` 未变时单文件跳过耗时 `< 0.5ms`，修改文档未变更段落 100% 复用已有向量", "0.5ms", "100%"),
        ],
        "desc": "解决单层文件 Hash 导致微调标点就全篇重算 Embedding 与 VLM 的算力浪费问题；同步完成后联动 [[分层缓存反向索引失效设计-2026]] 清理脏缓存。",
        "links": ["分层缓存反向索引失效设计-2026", "父子块与标题树切分优化-2026", "向量检索引擎迁移Qdrant复盘-2026"],
    },
    {
        "title": "双链图谱度去偏扩散召回算法", "date": "2026-03-29", "domain": "vector_search", "pillar": True,
        "facts": [
            ("度去偏分母与指数", "节点入度归一化分母为 `(1 + ln(1 + deg^-(v)))^gamma`，默认去偏指数 `debias_gamma = 1.0`", "debias_gamma", "1.0"),
            ("三路RRF融合参数", "平滑常数 `rrf_k = 60`，三路默认权重 `w_dense = 1.0`、`w_bm25 = 0.85`、`w_graph = 0.75`，种子上限 `graph_seed_top_n = 4`", "60", "0.85"),
        ],
        "desc": "针对个人双链笔记中 MOC 索引节点高入度引发的 Hub 污染问题，在双向 1-Hop 扩散中结合查询余弦语义门控与对数入度惩罚抑制泛化 Hub 节点。",
        "links": ["向量检索引擎迁移Qdrant复盘-2026", "CRAG三区间冲突感知状态机设计", "时序意图门控与隐式冲突检测规范"],
    },
    {
        "title": "CRAG三区间冲突感知状态机设计", "date": "2026-04-02", "domain": "vector_search", "pillar": True,
        "facts": [
            ("三区间置信度与冲突门控", "高置信直通阈值 `tau_high = 0.36`，无答案拒答红线 `tau_low = 0.18`，冲突熵仲裁阈值 `conflict_entropy_tau = 0.45`", "0.36", "0.18"),
            ("二次检索与动态路由", "低置信区触发 Query 改写并将召回窗口扩大 `2倍`（最多重试 `1次`）；冲突仲裁态自动将生成模型路由至 `flagship` 27B 旗舰档", "flagship", "27B"),
        ],
        "desc": "基于交叉编码器 Sigmoid 校准置信度与证据冲突熵构建四状态机（HIGH_CONF_DIRECT / CONFLICT_ARBITRATION / LOW_CONF_REWRITE / REFUSED_UNANSWERABLE），兼顾近邻域外拒答精度与推理算力成本。",
        "links": ["双链图谱度去偏扩散召回算法", "时序意图门控与隐式冲突检测规范", "检索精排v3-ONNX-INT8量化引擎-2026"],
    },
    {
        "title": "时序意图门控与隐式冲突检测规范", "date": "2026-04-06", "domain": "vector_search", "pillar": True,
        "facts": [
            ("意图门控衰减系数", "查询时序意图分三类：`latest` 设 `alpha = 1.0`、`historical` 设 `alpha = 0.0`、`diachronic` 设 `alpha = 0.3`，半衰期 `half_life_days = 240`", "240", "0.3"),
            ("零元数据隐式冲突检测", "无需 topic/deprecated 标签，当文档时间差 `min_day_gap >= 14天` 且语义相似度 `>= 0.62` 时计算矛盾概率，超过阈值 `theta_c = 0.58` 即触发隐式冲突告警", "0.62", "0.58"),
        ],
        "desc": "解决盲目时间衰减破坏历史回溯查询（如问 2024/2025 旧方案）以及大量未打 deprecated 标签笔记暗藏参数冲突的难题。",
        "links": ["CRAG三区间冲突感知状态机设计", "双链图谱度去偏扩散召回算法", "2025-2026年度技术债务与演进路线图"],
    },
    {
        "title": "NVMe存储引擎深度调优手册", "date": "2026-03-10", "domain": "distributed_storage", "pillar": True,
        "facts": [
            ("内核轮询与写放大基线", "生产裸金属绑定 `nvme_poll_queues = 8`，LeanStore 单盘写放大系数控制在 `WAF = 1.38`，队列深度 `io_uring_qd = 64`", "nvme_poll_queues", "1.38"),
            ("文件系统与大页加固", "统一挂载 XFS 参数 `noatime,nodiratime` 并强制关闭透明大页 `THP = never`，防止后台碎片整理引发毛刺", "THP", "noatime"),
        ],
        "desc": "为元数据分片状态机快照和向量 Payload 随机点查提供亚毫秒存储底座，完整压测数据归档于 [[分布式存储引擎选型与跨页压测报告]]。",
        "links": ["分布式存储引擎选型与跨页压测报告", "Raft元数据集群脑裂排障实录", "NVMe存储引擎随机读基准复盘"],
    },
    {
        "title": "FastAPI异步网关与连接池调优", "date": "2026-04-12", "domain": "frontend_edge", "pillar": True,
        "facts": [
            ("阻塞推理线程池上限", "采用 `anyio.to_thread.run_sync` 隔离 ONNX CPU 推理，有界工作线程池固定 `max_inference_workers = 6`", "max_inference_workers", "6"),
            ("HTTPX异步连接池配额", "上游连接池上限 `max_connections = 100`、长连接保活 `max_keepalive_connections = 32`，彻底消除 uvloop 阻塞抖动", "100", "32"),
        ],
        "desc": "规范 Python 异步检索网关的阻塞隔离与下游连接池配置，流式推送背压参数协同参照 [[FastAPI异步并发与SSE流式背压收紧记录]]。",
        "links": ["FastAPI异步并发与SSE流式背压收紧记录", "边缘计算RAG分层缓存架构设计", "ONNXRuntime内存池排障笔记"],
    },
    {
        "title": "Triton重排动态合批性能规范", "date": "2026-03-27", "domain": "compiler_quant", "pillar": True,
        "facts": [
            ("TensorRT执行精度与工作空间", "重排与视觉编码模型统一开启 `FP16 + INT8_CAL` 混合精度，TRT 工作空间配额 `workspace_mb = 2048`", "2048", "INT8_CAL"),
            ("模型热更新与并发流", "启用显式模型控制模式 `model_control_mode = explicit`，单卡绑定 `cuda_streams_per_model = 4` 消除核函数排队", "explicit", "cuda_streams_per_model"),
        ],
        "desc": "定义线上 Triton Inference Server 模型仓库部署、CUDA Stream 隔离与低延迟动态合批规范，服务于 [[实时推荐特征平台双存储架构]] 与 [[ONNXRuntime内存池排障笔记]]。",
        "links": ["实时推荐特征平台双存储架构", "ONNXRuntime内存池排障笔记", "在线搜索重排Triton低尾延迟合批调优"],
    },
    {
        "title": "Ray与DeepSpeed分布式训练排障手册", "date": "2026-03-30", "domain": "mlops_pipeline", "pillar": True,
        "facts": [
            ("弹性训练容错与超时", "Ray Train 节点失联心跳上限 `ray_health_timeout_s = 45`，弹性重启最大容忍故障节点数 `max_failures = 3`", "45", "max_failures"),
            ("集合通信桶大小调优", "DeepSpeed 梯度规约桶大小设为 `reduce_bucket_size = 500MB`，开启 `overlap_comm = true` 掩盖跨机通信耗时", "500MB", "overlap_comm"),
        ],
        "desc": "汇总大规模多模态数据预处理与全参数微调集群的高频排障清单，与 [[分布式训练异步内存分片Checkpoint-2026]] 及 [[vLLM多卡NCCL集合通信卡死排障]] 互为配套。",
        "links": ["分布式训练异步内存分片Checkpoint-2026", "vLLM多卡NCCL集合通信卡死排障", "A100集群全参数微调DeepSpeed-ZeRO3加速方案"],
    },
    {
        "title": "容器网络eBPF直连与连接追踪手册", "date": "2026-03-20", "domain": "k8s_scheduling", "pillar": True,
        "facts": [
            ("kube-proxy完全替代参数", "Cilium 开启 `kubeProxyReplacement = strict` 与 `bpf_lb_algorithm = maglev`，一致性哈希表大小 `maglev_table_size = 16381`", "maglev", "16381"),
            ("TCP连接追踪老化时间", "内核调优 `nf_conntrack_tcp_timeout_time_wait = 30s`、`conntrack_gc_interval = 60s` 防止短连接风暴打满表项", "30s", "16381"),
        ],
        "desc": "系统化沉淀大规模 Kubernetes 集群替换 kube-proxy 及治理连接追踪表溢出的内核参数，关联事故 [[CoreDNS连接追踪表耗尽排障实录]] 与 [[Cilium-eBPF验证器复杂度排障实录]]。",
        "links": ["CoreDNS连接追踪表耗尽排障实录", "Cilium-eBPF验证器复杂度排障实录", "大规模集群Cilium-eBPF直连路由实践"],
    },
    {
        "title": "企业密钥托管与合规审计手册", "date": "2026-02-28", "domain": "security_auth", "pillar": True,
        "facts": [
            ("Vault集群自动解封机制", "生产 5 节点 Vault 集群采用硬件 HSM Auto-Unseal，Shamir 紧急恢复阈值 `recovery_threshold = 3/5`", "Auto-Unseal", "3/5"),
            ("审计落盘防丢失策略", "强制开启双通道审计设备（本地 syslog + `Audit-Kafka-Sec`），审计日志不可用时采用 `fail_closed = true` 阻断敏感写入", "fail_closed", "Audit-Kafka-Sec"),
        ],
        "desc": "定义公司密钥全生命周期管理、硬件 HSM 托管与零信任鉴权审计标准，支撑 [[零信任微服务mTLS与OPA策略架构]] 与 [[合规审计后Vault Transit对称加密升级记录]]。",
        "links": ["零信任微服务mTLS与OPA策略架构", "合规审计后Vault Transit对称加密升级记录", "网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026"],
    },
    {
        "title": "多云数据库灾备与事务隔离规范", "date": "2026-03-04", "domain": "db_internals", "pillar": True,
        "facts": [
            ("跨区同步复制保护", "核心账务库强制 `synchronous_commit = remote_apply`，跨城只读备库流复制心跳超时 `wal_receiver_timeout = 15s`", "remote_apply", "15s"),
            ("长事务强杀保护红线", "生产库全局设置 `idle_in_transaction_session_timeout = 45s` 与 `lock_timeout = 8s` 杜绝元数据锁阻塞雪崩", "45s", "8s"),
        ],
        "desc": "统一管理 PostgreSQL、MySQL InnoDB 与 TiKV 在多云双活容灾下的事务隔离与超时治理红线。",
        "links": ["PostgreSQL表级激进Autovacuum调优-2026", "TiKV协处理器大扫描OOM故障复盘", "核心订单库双一强一致落盘与NVMe调优"],
    },
    {
        "title": "全链路容量规划与混沌工程规范", "date": "2026-03-22", "domain": "observability", "pillar": True,
        "facts": [
            ("混沌演练故障注入阈值", "ChaosMesh 每双周对非核心 AZ 注入 `packet_loss = 5%` 与 `network_delay = 120ms`，自动熔断止损阈值 `error_budget_burn = 2%`", "ChaosMesh", "120ms"),
            ("容量冗余安全系数", "大促前核心无状态集群按峰值预测预留 `capacity_headroom = 40%`，有状态存储节点磁盘水位警戒线 `disk_waterline = 75%`", "40%", "75%"),
        ],
        "desc": "通过常态化混沌注入验证网关限流、分布式锁与流式数仓容灾链路有效性，协同 [[统一可观测性OTLP链路管线设计]] 与 [[2026Q1核心网关压测复盘]]。",
        "links": ["统一可观测性OTLP链路管线设计", "2026Q1核心网关压测复盘", "全链路SLO错误预算告警策略"],
    },
    # 8 Specific Leaf / Component Deep-Dives (designed to stay in 1-2 or 3-5 degree buckets!)
    {
        "title": "全链路SLO错误预算告警策略", "date": "2026-03-14", "domain": "observability", "pillar": False,
        "facts": [
            ("多窗口燃烧率告警", "采用 1h/6h 双窗口燃烧率模型，P0 紧急页告警触发条件 `burn_rate_1h >= 14.4` 且 `burn_rate_5m >= 14.4`", "14.4", "burn_rate_1h"),
            ("月度可用性SLO指标", "核心交易接口月度可用性目标 `99.95%`（对应允许停机错误预算 `21.6分钟/月`）", "21.6分钟", "99.95%"),
        ],
        "desc": "细化基于 VictoriaMetrics 记录规则的错误预算燃烧率告警表达式，避免传统静态阈值引发的夜间误报风暴。",
        "links": ["监控指标存储迁移VictoriaMetrics集群-2026", "全链路容量规划与混沌工程规范"],
    },
    {
        "title": "SGLang结构化输出FSM压缩调优", "date": "2026-04-03", "domain": "llm_serving", "pillar": False,
        "facts": [
            ("有限状态机跳跃解码加速", "针对 JSON Schema 约束输出开启 `xgrammar_backend = true` 压缩跳转，固定字段解码速度提升 `2.8x`", "xgrammar_backend", "2.8x"),
            ("RadixAttention缓存淘汰", "前缀基数树缓存采用 LRU 淘汰，单节点 `radix_cache_ratio = 0.78`，系统提示词首字延迟降低 `64%`", "0.78", "64%"),
        ],
        "desc": "记录代码生成与工具调用服务采用 SGLang RadixAttention 复用长系统提示词的实操参数。",
        "links": ["推理引擎KV-Cache量化升级记录-2026", "长上下文推理TTFT与ITL均衡调优实践"],
    },
    {
        "title": "DuckDB本地湖仓Parquet向量化查询", "date": "2026-03-16", "domain": "db_internals", "pillar": False,
        "facts": [
            ("单机并发内存上限", "嵌入式分析引擎绑定 `duckdb_memory_limit = 24GB`、`duckdb_threads = 16`，支持直接谓词下推扫描 S3 Parquet", "24GB", "duckdb_threads"),
            ("行组大小最佳配置", "离线导出 Parquet 文件统一设 `row_group_size = 122880` 行配合 ZSTD 压缩，扫描吞吐达 `3.4GB/s`", "122880", "3.4GB/s"),
        ],
        "desc": "面向算法研究员单机秒级探索百 GB 离线特征与评测日志的 DuckDB 参数规范。",
        "links": ["实时推荐特征平台双存储架构", "流式数仓与湖仓一体CDC延迟对比白皮书"],
    },
    {
        "title": "WebGPU浏览器端轻量Embedding实验", "date": "2026-03-26", "domain": "frontend_edge", "pillar": False,
        "facts": [
            ("端侧INT4权重体积与耗时", "采用 Transformers.js + WebGPU 运行 `bge-small-zh-q4`（体积 `29MB`），单条查询浏览器本地编码耗时 `11.5ms`", "29MB", "11.5ms"),
            ("IndexedDB本地缓存上限", "浏览器端向量缓存配额上限设为 `idb_quota_mb = 256MB`，离线弱网场景提供本地检索降级", "256MB", "idb_quota_mb"),
        ],
        "desc": "探索隐私优先的浏览器本地语义检索预研笔记，作为边缘 RAG 缓存的终端补充能力。",
        "links": ["边缘计算RAG分层缓存架构设计", "FastAPI异步网关与连接池调优"],
    },
    {
        "title": "WAF规则引擎热加载与CC防护配置", "date": "2026-03-01", "domain": "security_auth", "pillar": False,
        "facts": [
            ("CC恶意爬虫人机校验阈值", "单 IP 10秒内高频请求超过 `cc_burst_limit = 180次` 或异常 JA4 指纹命中即触发边缘 JS Challenge", "180次", "JA4"),
            ("正则引擎防ReDoS保护", "WAF 全面切换至线性时间 `Hyperscan/RE2` 匹配引擎，单条请求安全检测延迟上限 `waf_budget_ms = 1.2ms`", "1.2ms", "Hyperscan"),
        ],
        "desc": "记录公网入口 Envoy WASM 插件集成轻量 WAF 规则热加载及防正则回溯攻击的落地实践。",
        "links": ["零信任微服务mTLS与OPA策略架构", "边缘入口v3-Envoy-HTTP3-QUIC-2026"],
    },
    {
        "title": "Triton-Kernel融合FlashAttention3笔记", "date": "2026-04-01", "domain": "compiler_quant", "pillar": False,
        "facts": [
            ("异步TMA张量拷贝流水线", "在 Hopper 架构开启 `FA3_FP8_BLOCKWISE` 与 Warp 专职流水线，8K 序列注意力算子达到 `740 TFLOPS` 实测算力", "740 TFLOPS", "FA3_FP8_BLOCKWISE"),
            ("自定义Triton算子块大小", "融合 RMSNorm+RoPE 算子在 Triton 3.2 下最优 `BLOCK_SIZE = 1024`、`num_warps = 8`，访存带宽利用率 `88.5%`", "88.5%", "num_warps"),
        ],
        "desc": "沉淀底层 GPU 算子融合与 FlashAttention-3 FP8 异步调度在内部推理引擎的实测收益。",
        "links": ["大模型量化吞吐与PPL基准复盘", "Triton重排动态合批性能规范"],
    },
    {
        "title": "MinIO纠删码对象池与冷热分层", "date": "2026-02-18", "domain": "distributed_storage", "pillar": False,
        "facts": [
            ("纠删码条带与容错上限", "对象存储集群采用 `EC:4`（12数据块+4校验块）条带布局，单机柜允许同时故障 `4块NVMe盘` 保持可读可写", "EC:4", "4块NVMe盘"),
            ("小文件内联聚合阈值", "小于 `inline_obj_kb = 128KB` 的元数据与缩略图直接内联存储于 xl.meta 消除随机小 I/O", "128KB", "xl.meta"),
        ],
        "desc": "承载训练 Checkpoint 分片与知识库原始 PDF/图片资产的私有化对象存储集群调优参数。",
        "links": ["分布式训练异步内存分片Checkpoint-2026", "NVMe存储引擎深度调优手册"],
    },
    {
        "title": "Pulsar多租户消息队列分层存储评估", "date": "2026-02-22", "domain": "stream_processing", "pillar": False,
        "facts": [
            ("BookKeeper写盘分离配额", "Journal 与 Ledger 盘物理隔离，单条写入法定确认 `ensemble=3, write_quorum=3, ack_quorum=2`", "ack_quorum=2", "BookKeeper"),
            ("冷消息自动卸载阈值", "主题积压超过 `offload_threshold_mb = 2048MB` 自动卸载至对象存储，历史回溯成本下降 `62%`", "2048MB", "62%"),
        ],
        "desc": "对比评估 Apache Pulsar 计算存储分离架构与现有 Kafka 集群在多租户长回溯场景下的选型备忘。",
        "links": ["Kafka订单主题ISR缩容风暴复盘", "实时订单风控流式数仓设计"],
    },
]


# --- 3G. 24 SIBLING / NEAR-TWIN LEXICAL DISTRACTOR NOTES (2 per domain across all 12 domains!) ---
# Deliberately share high terminology overlap with primary notes (different service/env/cluster!) to break S1 ceiling!
SIBLING_DISTRACTORS: List[Dict[str, Any]] = [
    # Domain 1: networking_gateway (near-twins of 订单网关限流 / Envoy)
    {
        "title": "支付网关限流配置-生产环境", "date": "2026-03-04", "domain": "networking_gateway",
        "service": "支付核心网关(pay-gw-prod)", "p1": ("batch_tokens", "200"), "p2": ("cpu_load_threshold", "0.75"), "p3": ("cooldown_window", "25s"),
        "context": "采用本地滑动窗口与 BBR 自适应令牌桶架构保护资金扣款链路，较订单网关更加保守，峰值 QPS 保护上限设为 `28000 QPS`。",
        "links": ["网关限流v2-自适应令牌桶演进-2026", "支付核心入口Envoy快速熔断治理复盘"],
    },
    {
        "title": "风控网关限流配置-灰度Staging", "date": "2026-03-09", "domain": "networking_gateway",
        "service": "风控网关灰度集群(risk-gw-staging)", "p1": ("batch_tokens", "120"), "p2": ("cpu_load_threshold", "0.70"), "p3": ("cooldown_window", "10s"),
        "context": "仅用于预发灰度演练的自适应令牌桶限流配置，单节点压测基线为 `9500 QPS`，严禁直接同步至核心订单生产网关。",
        "links": ["网关限流v2-自适应令牌桶演进-2026", "全链路容量规划与混沌工程规范"],
    },
    # Domain 2: vector_search (near-twins of Qdrant / 向量检索)
    {
        "title": "用户画像检索Qdrant集群配置", "date": "2026-03-19", "domain": "vector_search",
        "service": "用户画像向量库(profile-qdrant-prod)", "p1": ("vector_query_timeout", "1.8s"), "p2": ("hnsw_ef_construct", "128"), "p3": ("hnsw_m", "16"),
        "context": "存放 5000 万条 256 维用户兴趣向量的 Qdrant 集群，与个人知识库 1024 维 BGE-M3 配置相互独立，开启 Binary Quantization 二值量化。",
        "links": ["向量检索引擎迁移Qdrant复盘-2026", "双链图谱度去偏扩散召回算法"],
    },
    {
        "title": "测试环境Milvus向量检索对比配置", "date": "2026-02-16", "domain": "vector_search",
        "service": "压测验证集群(bench-milvus-dev)", "p1": ("vector_query_timeout", "8.0s"), "p2": ("milvus_nlist", "2048"), "p3": ("milvus_nprobe", "64"),
        "context": "用于选型阶段横向验证的 Milvus 2.5 Standalone 测试参数，不承载任何线上知识库或商品检索流量。",
        "links": ["向量检索引擎迁移Qdrant复盘-2026", "向量检索索引算法HNSW与DiskANN对比评测"],
    },
    # Domain 3: llm_serving (near-twins of vLLM KV-Cache)
    {
        "title": "离线批处理集群vLLM部署规范", "date": "2026-04-02", "domain": "llm_serving",
        "service": "离线摘要批处理集群(vllm-batch-off)", "p1": ("max_num_seqs", "128路"), "p2": ("gpu_memory_utilization", "0.94"), "p3": ("kv_cache_dtype", "fp8_e5m2"),
        "context": "面向夜间离线批量文档摘要的高吞吐 vLLM 参数，放宽 TTFT 约束以换取单卡最大吞吐，与在线对话 24GB 集群参数隔离。",
        "links": ["推理引擎KV-Cache量化升级记录-2026", "Ray与DeepSpeed分布式训练排障手册"],
    },
    {
        "title": "代码补全集群vLLM低延迟配置", "date": "2026-03-29", "domain": "llm_serving",
        "service": "IDE实时代码补全集群(vllm-fim-prod)", "p1": ("max_num_seqs", "32路"), "p2": ("speculative_draft_tokens", "5"), "p3": ("ttft_slo_ms", "85ms"),
        "context": "针对 FIM 实时代码补全的极低首字延迟配置，强制关闭长队列合批并启用 Prefix Caching 复用项目级代码上下文。",
        "links": ["推理引擎KV-Cache量化升级记录-2026", "SGLang结构化输出FSM压缩调优"],
    },
    # Domain 4: distributed_storage (near-twins of etcd / Raft / NVMe)
    {
        "title": "灰度环境etcd分布式锁配置参数", "date": "2026-02-19", "domain": "distributed_storage",
        "service": "预发配置中心(etcd-staging)", "p1": ("lease_ttl", "45s"), "p2": ("keepalive_interval", "12s"), "p3": ("raft_heartbeat_ms", "250ms"),
        "context": "灰度环境三节点 etcd 租约锁与 Raft 心跳宽容配置，用于在共享宿主机 CPU 抖动时避免频繁误选主。",
        "links": ["分布式锁弃用Redlock迁移etcd租约-2026", "NVMe存储引擎深度调优手册"],
    },
    {
        "title": "归档存储集群NVMe与RocksDB参数", "date": "2026-03-08", "domain": "distributed_storage",
        "service": "冷备归档存储节点(archive-nvme-02)", "p1": ("nvme_poll_queues", "2"), "p2": ("target_waf", "2.15"), "p3": ("block_cache_gb", "8GB"),
        "context": "采用低成本 QLC NVMe 盘的冷数据归档节点配置，优先压缩空间而非 4KB 随机读极限 IOPS。",
        "links": ["NVMe存储引擎深度调优手册", "MinIO纠删码对象池与冷热分层"],
    },
    # Domain 5: db_internals (near-twins of PostgreSQL / InnoDB)
    {
        "title": "账务归档库PostgreSQL调优参数", "date": "2026-02-23", "domain": "db_internals",
        "service": "历史账务只读归档库(pg-archive-ro)", "p1": ("vacuum_scale_factor", "0.10"), "p2": ("vacuum_cost_limit", "800"), "p3": ("work_mem", "128MB"),
        "context": "按月分区的只读历史账务报表 PostgreSQL 实例，放大单会话排序内存支撑复杂聚合，不承载在线高频更新。",
        "links": ["PostgreSQL表级激进Autovacuum调优-2026", "多云数据库灾备与事务隔离规范"],
    },
    {
        "title": "日志分析库MySQL只读实例参数", "date": "2026-03-02", "domain": "db_internals",
        "service": "运营报表只读MySQL(mysql-bi-ro)", "p1": ("innodb_flush_log_at_trx_commit", "0"), "p2": ("innodb_buffer_pool_size", "48GB"), "p3": ("innodb_io_capacity", "4000"),
        "context": "允许崩溃重建的纯离线运营报表库配置，放宽双一落盘以提升批量导入效率，严禁套用至核心订单主库。",
        "links": ["核心订单库双一强一致落盘与NVMe调优", "多云数据库灾备与事务隔离规范"],
    },
    # Domain 6: stream_processing (near-twins of Kafka / Flink / ClickHouse)
    {
        "title": "营销推送Kafka集群吞吐配置", "date": "2026-03-06", "domain": "stream_processing",
        "service": "营销消息总线(kafka-mkt-prod)", "p1": ("kafka_linger_ms", "40ms"), "p2": ("kafka_batch_size", "64KB"), "p3": ("min_insync_replicas", "1"),
        "context": "非资金类营销触达事件总线，允许低成本单副本确认以最大化批量吞吐，与核心订单风控链路完全物理隔离。",
        "links": ["高可靠埋点流Kafka低延迟与零丢失调优", "实时订单风控流式数仓设计"],
    },
    {
        "title": "测试环境Flink风控作业参数", "date": "2026-02-11", "domain": "stream_processing",
        "service": "预发风控作业(flink-risk-dev)", "p1": ("flink_checkpoint_interval", "90s"), "p2": ("flink_watermark_delay", "5s"), "p3": ("flink_parallelism", "4"),
        "context": "用于回放历史沙箱流量的测试环境 Flink 参数，与生产 500ms 窗口 / 2s Watermark 强实时SLA配置分离。",
        "links": ["实时订单风控流式数仓设计", "百GB风控状态Flink增量检查点稳定化方案"],
    },
    # Domain 7: observability (near-twins of Prometheus / OTel / VictoriaMetrics)
    {
        "title": "开发测试集群Prometheus采集配置", "date": "2026-02-14", "domain": "observability",
        "service": "研发测试监控(prom-dev-cluster)", "p1": ("prom_scrape_interval", "45s"), "p2": ("retention_period", "7d"), "p3": ("prom_sample_limit", "20000"),
        "context": "开发沙箱环境轻量监控配置，仅保留 7 天指标用于功能自测，不接入 PagerDuty P0 值班告警链。",
        "links": ["监控指标存储迁移VictoriaMetrics集群-2026", "统一可观测性OTLP链路管线设计"],
    },
    {
        "title": "移动端埋点OTel采样灰度规则", "date": "2026-03-13", "domain": "observability",
        "service": "App端链路采集网关(otel-mobile-gw)", "p1": ("otel_base_sample_rate", "5%"), "p2": ("slow_threshold_ms", "1500ms"), "p3": ("trace_retention_days", "7d"),
        "context": "面向弱网移动客户端的独立 OTel 采样策略，因移动端基数庞大仅保留 5% 正常请求样本与 7 天存储。",
        "links": ["链路追踪升级OTel尾部动态采样-2026", "统一可观测性OTLP链路管线设计"],
    },
    # Domain 8: k8s_scheduling (near-twins of K8s / Karpenter / Volcano)
    {
        "title": "边缘机房K3s轻量调度与网络配置", "date": "2026-03-09", "domain": "k8s_scheduling",
        "service": "门店边缘集群(k3s-edge-pop)", "p1": ("cni_mtu", "1420"), "p2": ("coredns_cache_ttl", "120s"), "p3": ("pod_grace_period", "20s"),
        "context": "部署在低带宽边缘机房的 K3s 轻量集群，采用 WireGuard 隧道互联与较长本地 DNS 缓存抵御广域网抖动。",
        "links": ["容器网络eBPF直连与连接追踪手册", "K8s弹性算力迁移Karpenter实践-2026"],
    },
    {
        "title": "离线评测集群Karpenter弹性配置", "date": "2026-03-21", "domain": "k8s_scheduling",
        "service": "CI自动化评测池(karpenter-eval-pool)", "p1": ("spot_instance_ratio", "95%"), "p2": ("consolidation_after", "15s"), "p3": ("node_scale_up_p95", "52s"),
        "context": "极致降本的纯抢占式实例评测池配置，允许任务被云厂商 2 分钟中断回收并自动重排，不可用于在线核心流量。",
        "links": ["K8s弹性算力迁移Karpenter实践-2026", "GPU算力调度演进-Volcano与MPS-2026"],
    },
    # Domain 9: security_auth (near-twins of JWT / SPIFFE / OPA / Vault)
    {
        "title": "第三方开放平台OAuth2令牌配置", "date": "2026-02-27", "domain": "security_auth",
        "service": "外部合作伙伴OpenAPI(openapi-oauth)", "p1": ("access_token_ttl", "3600s"), "p2": ("refresh_token_days", "30d"), "p3": ("signing_alg", "RS256"),
        "context": "面向外部 B2B 商户兼容老旧 SDK 的 OAuth2 RS256 配置，与公司内部服务网格的 Ed25519 短期令牌策略完全分离。",
        "links": ["网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026", "企业密钥托管与合规审计手册"],
    },
    {
        "title": "沙箱环境Vault密钥轮换演练参数", "date": "2026-01-29", "domain": "security_auth",
        "service": "合规压测沙箱(vault-drill-stg)", "p1": ("kms_rotate_days", "7天"), "p2": ("vault_key_cipher", "ChaCha20-Poly1305"), "p3": ("kms_cache_entries", "2048"),
        "context": "用于高频密钥版本切换演练的沙箱配置，每 7 天强制轮换验证业务无感解密兼容性。",
        "links": ["企业密钥托管与合规审计手册", "合规审计后Vault Transit对称加密升级记录"],
    },
    # Domain 10: compiler_quant (near-twins of AWQ / IQ4 / Triton)
    {
        "title": "视觉编码器INT8校准量化记录", "date": "2026-03-27", "domain": "compiler_quant",
        "service": "SigLIP视觉塔量化(vision-int8-trt)", "p1": ("calib_samples", "1024张"), "p2": ("quant_scheme", "SmoothQuant-W8A8"), "p3": ("latency_drop_pct", "41%"),
        "context": "针对多模态图文编码器视觉分支的 W8A8 静态校准配置，与大语言模型 4-bit IQ4_XS 权重压缩分属不同流水线。",
        "links": ["模型量化管线演进-AWQ与IQ4-2026", "Triton重排动态合批性能规范"],
    },
    {
        "title": "嵌入式ARM芯片GGUF-Q3K裁剪实验", "date": "2026-03-31", "domain": "compiler_quant",
        "service": "树莓派边缘端实验(arm-q3k-exp)", "p1": ("model_size_gb", "2.9GB"), "p2": ("decode_tps", "9.8 tok/s"), "p3": ("zh_rag_acc", "68.5%"),
        "context": "超低内存 4GB ARM 开发板的极限 3-bit 压缩实验，因精度低于上线红线仅作预研留档。",
        "links": ["模型量化管线演进-AWQ与IQ4-2026", "2026端侧大模型量化与异构推理评测白皮书"],
    },
    # Domain 11: frontend_edge (near-twins of Cloudflare Workers / SSE / FastAPI)
    {
        "title": "管理后台SSE日志推送参数配置", "date": "2026-03-26", "domain": "frontend_edge",
        "service": "内部运维控制台(ops-console-sse)", "p1": ("sse_queue_maxsize", "512"), "p2": ("sse_disconnect_timeout", "12.0s"), "p3": ("sse_ping_interval", "20s"),
        "context": "供内部 SRE 实时尾随长日志流的管理后台推送配置，流量极低因此放宽单连接缓冲队列，与公网对话网关隔离。",
        "links": ["FastAPI异步并发与SSE流式背压收紧记录", "FastAPI异步网关与连接池调优"],
    },
    {
        "title": "海外静态站点边缘缓存回源配置", "date": "2026-03-17", "domain": "frontend_edge",
        "service": "海外文档站点(docs-intl-cdn)", "p1": ("stale_while_revalidate", "300s"), "p2": ("cdn_origin_timeout", "6.5s"), "p3": ("kv_edge_ttl", "600s"),
        "context": "面向跨洋低频变更文档站点的边缘缓存策略，适当拉长边缘 TTL 降低跨洲回源费用。",
        "links": ["边缘计算迁移Cloudflare-Workers架构-2026", "边缘计算RAG分层缓存架构设计"],
    },
    # Domain 12: mlops_pipeline (near-twins of Cache / Hash Sync / Feature Store)
    {
        "title": "客服FAQ语义缓存独立集群配置", "date": "2026-03-18", "domain": "mlops_pipeline",
        "service": "在线客服机器人缓存(cs-faq-cache)", "p1": ("l2_cosine_threshold", "0.935"), "p2": ("cache_ttl", "7200s"), "p3": ("max_cache_entries", "20000"),
        "context": "面向高频标准化客服话术的宽松语义缓存配置，余弦阈值低于个人知识库严格的 0.965 以换取更高命中率。",
        "links": ["分层缓存反向索引失效设计-2026", "双层Hash块级增量同步机制"],
    },
    {
        "title": "广告CTR离线特征库Redis配置", "date": "2026-03-12", "domain": "mlops_pipeline",
        "service": "广告召回特征缓存(ads-feat-cache)", "p1": ("feature_read_p99", "4.8ms"), "p2": ("feature_ttl", "24h"), "p3": ("cluster_ram_gb", "96GB"),
        "context": "广告业务线独立维护的离线特征缓存实例，更新粒度为小时级，与主站推荐系统的 DragonflyDB 实时特征库独立部署。",
        "links": ["在线特征库迁移DragonflyDB实践-2026", "实时推荐特征平台双存储架构"],
    },
]


# ==============================================================================
# PART 4: MARKDOWN NOTE ASSEMBLY & POWER-LAW WIKILINK GRAPH CONSTRUCTION
# ==============================================================================

def build_all_markdown_notes(pdf_specs: List[Dict[str, Any]]) -> Tuple[List[NoteRecord], Dict[str, Any]]:
    """
    Constructs all 186 Markdown notes with realistic multi-section engineering prose and
    a deliberately calibrated power-law WikiLink topology spanning buckets:
      - ">10": 12 Hub/MOC notes (deg^- in 14..38)
      - "6-10": ~24 Core Pillar & key active subsystem notes (deg^- in 6..10)
      - "3-5": ~45-55 Component & evolution active notes (deg^- in 3..5)
      - "1-2": ~100+ Leaf, sibling distractor, incident, historical & PDF docs (deg^- in 1..2)
    """
    notes: List[NoteRecord] = []
    by_title: Dict[str, NoteRecord] = {}
    meta_index: Dict[str, Any] = {
        "hubs": [],
        "explicit_pairs": EXPLICIT_PAIRS,
        "implicit_pairs": IMPLICIT_PAIRS,
        "chains": EVOLUTION_CHAINS,
        "multimodal_notes": MULTIMODAL_NOTES,
        "core_pillar_notes": CORE_PILLAR_NOTES,
        "distractors": SIBLING_DISTRACTORS,
        "pdfs": pdf_specs,
    }

    def _register(nr: NoteRecord) -> None:
        assert nr.title not in by_title, f"Duplicate note title: {nr.title}"
        notes.append(nr)
        by_title[nr.title] = nr

    # 1. 12 Hub / MOC Notes
    for h in HUB_SPECS:
        p1, p2, p3 = h["policies"]
        body = f"""# {h['title']}

## 域内架构治理纲要与核心红线
本索引文档作为 `{h['domain']}` 领域的顶层 Map of Content（MOC）总览手册，统一约定团队级治理基线与跨模块协作红线（不重复记录各子模块的底层细粒度配置参数，具体参数请跳转各子笔记核查）：
1. **{p1[0]}**：现行强制规范要求 `{p1[1]}`；
2. **{p2[0]}**：生产集群验收标准固定为 `{p2[1]}`；
3. **{p3[0]}**：合规与评审归档基线标记为 `{p3[1]}`。

## 覆盖技术栈与核心排障检索维度
本总览涵盖以下高频演进方向与典型故障域：{h['broad_keywords']}。
在排查线上性能抖动、跨期配置冲突或扩容评估时，请勿直接停留在总览摘要，应沿下方双链下钻至具体子系统规格笔记、终端排障实录或最新压测白皮书确认生效参数。

## 关键演进原则与评审说明
所有标注废弃（deprecated）或被 2026 年新版替代的历史配置均仅保留用于审计溯源；任何涉及核心网关、存储引擎、模型推理及零信任安全的生产变更必须同步更新对应演进记录。
"""
        nr = NoteRecord(
            title=h["title"],
            date=h["date"],
            domain=h["domain"],
            topic="",
            status="active",
            tags=list(h["tags"]),
            body=body,
            role="hub",
        )
        _register(nr)
        meta_index["hubs"].append(h)

    # 2. 20 Explicit Temporal Evolution Pairs (40 notes)
    for ep in EXPLICIT_PAIRS:
        dom_hub = DOMAIN_TO_HUB[ep["domain"]]
        old_body = f"""# {ep['old_title']}

## 早期选型背景与架构设计
在 {ep['old_date']} 项目初期阶段，针对**{ep['entity']}**，团队选型落地了 **{ep['old_tech']}** 作为生产运行方案。该版本在早期小规模流量下部署快捷，但在业务规模快速增长后逐步暴露架构瓶颈。

## 历史生效参数基线（已废弃）
当时线上配置文件中长期运行的关键阈值如下：
- 核心参数 `{ep['old_p1_name']}` 设定为 **{ep['old_p1']}**；
- 配套指标 `{ep['old_p2_name']}` 实测记录为 **{ep['old_p2']}**。

## 暴露局限与废弃迁移结论
随着 2025 下半年数据量与并发请求翻倍，旧方案暴露出严重缺陷：{ep['old_issue']}。
经架构委员会评审，该初版配置现已**正式废弃（deprecated）**，全部生产节点已完成替换升级，最新生效标准请查阅 [[{ep['new_title']}]] 及年度路线图 [[2025-2026年度技术债务与演进路线图]]。
"""
        _register(
            NoteRecord(
                title=ep["old_title"],
                date=ep["old_date"],
                domain=ep["domain"],
                topic=ep["topic"],
                status="deprecated",
                superseded_by=ep["new_title"],
                tags=[ep["domain"], "历史方案", "deprecated"],
                body=old_body,
                role="explicit_old",
                extra_links=[dom_hub],
            )
        )

        new_body = f"""# {ep['new_title']}

## 旧方案废弃说明与 2026 现行架构
早期记录 [[{ep['old_title']}]] 中的 {ep['old_tech']} 方案因“{ep['old_issue']}”，已于 {ep['new_date']} 起全面**废弃淘汰**。
当前生产环境针对**{ep['entity']}**统一切换至 **{ep['new_tech']}**，彻底解决旧版性能与一致性瓶颈。

## 2026 生产环境现行生效参数
线上集群当前强制生效的核心配置与压测验收指标如下：
1. 核心现行配置 `{ep['new_p1_name']}` 严格设定为 **{ep['new_p1']}**；
2. 配套运行参数 `{ep['new_p2_name']}` 固定为 **{ep['new_p2']}**；
3. 与早期废弃基线相比，新方案在尾延迟、资源利用率与稳定性上均实现跨越式提升。

## 上下游联动组件与排障索引
本次升级后，配套联动验收指标与故障预案记录在 [[{ep['linked_peer']}]] 中，领域架构总览参见 [[{dom_hub}]]。
"""
        _register(
            NoteRecord(
                title=ep["new_title"],
                date=ep["new_date"],
                domain=ep["domain"],
                topic=ep["topic"],
                status="active",
                superseded_by="",
                tags=[ep["domain"], "现行架构", "2026升级"],
                body=new_body,
                role="explicit_new",
                extra_links=[ep["linked_peer"], dom_hub],
            )
        )

    # 3. 20 ZERO-METADATA IMPLICIT CONFLICT PAIRS (40 notes: topic="", status="active", superseded_by=""!)
    # CRITICAL: Do NOT add topic_key, do NOT mark deprecated, do NOT link old<->new via superseded_by!
    for idx_ip, ip in enumerate(IMPLICIT_PAIRS):
        dom_hub = DOMAIN_TO_HUB[ip["domain"]]
        cross_old_hub = "生产环境故障排障手册索引" if idx_ip % 2 == 0 else "2025-2026年度技术债务与演进路线图"
        old_body = f"""# {ip['old_title']}

## 生产配置背景与运行机制
本文记录**{ip['system']}**在日常运行中采用的 **{ip['old_proto']}** 技术方案与参数基线。选择该套参数的主要工程考量在于：{ip['why_old']}。

## 系统核心参数清单
在当前运维配置模板中，{ip['system']} 固定采用以下运行参数：
- `{ip['param1']}` = **{ip['old_v1']}**
- `{ip['param2']}` = **{ip['old_v2']}**
- `{ip['param3']}` = **{ip['old_v3']}**

## 运维观察与领域归档
该配置上线初期运行平稳，相关域内架构背景与值班排查总纲可参考 [[{dom_hub}]]。后续如业务并发模型发生结构性变化需重新评估上述阈值。
"""
        _register(
            NoteRecord(
                title=ip["old_title"],
                date=ip["old_date"],
                domain=ip["domain"],
                topic="",             # STRICT ZERO METADATA!
                status="active",      # STRICT ZERO METADATA!
                superseded_by="",     # STRICT ZERO METADATA!
                tags=[ip["domain"], "配置记录", "生产参数"],
                body=old_body,
                role="implicit_old",
                extra_links=[dom_hub, cross_old_hub],
            )
        )

        cross_new_hub = "核心性能压测与调优指标汇总MOC" if idx_ip % 2 == 0 else "分布式系统架构总览MOC"
        new_body = f"""# {ip['new_title']}

## 架构治理背景与最新生产方案
经过 2026 年大规模高并发全链路压测与线上故障复盘，针对**{ip['system']}**的运行策略已完成全面重构，生产集群现已统一切换为 **{ip['new_proto']}** 模式以彻底消除长尾毛刺与资源瓶颈。

## 最新生产生效参数表
当前线上全部生产集群强制执行如下配置参数（不再沿用早期宽松或保守设定）：
- `{ip['param1']}` 调整收紧为 **{ip['new_v1']}**
- `{ip['param2']}` 统一变更为 **{ip['new_v2']}**
- `{ip['param3']}` 同步切换为 **{ip['new_v3']}**

## 压测验证与架构归属
新参数在连续 72 小时仿真压测中零雪崩通过，纳入域内核心基线管理，归属总览索引 [[{dom_hub}]]。
"""
        _register(
            NoteRecord(
                title=ip["new_title"],
                date=ip["new_date"],
                domain=ip["domain"],
                topic="",             # STRICT ZERO METADATA!
                status="active",      # STRICT ZERO METADATA!
                superseded_by="",     # STRICT ZERO METADATA!
                tags=[ip["domain"], "架构调优", "生产参数"],
                body=new_body,
                role="implicit_new",
                extra_links=[dom_hub, cross_new_hub],
            )
        )

    # 4. 10 3-Stage Evolution Chains (30 notes: 5 explicit + 5 zero-metadata implicit)
    for ch in EVOLUTION_CHAINS:
        dom_hub = DOMAIN_TO_HUB[ch["domain"]]
        is_exp = bool(ch["explicit"])
        t1, d1, tech1, m1a, m1b, note1 = ch["v1"]
        t2, d2, tech2, m2a, m2b, note2 = ch["v2"]
        t3, d3, tech3, m3a, m3b, note3 = ch["v3"]

        # v1 (2024)
        v1_ref = f"该第一代架构已在 2025 年被 [[{t2}]] 取代。" if is_exp else "后续随着业务量级跨台阶演进，该早期实现逐步面临瓶颈。"
        _register(
            NoteRecord(
                title=t1, date=d1, domain=ch["domain"],
                topic=ch["key"] if is_exp else "",
                status="deprecated" if is_exp else "active",
                superseded_by=t2 if is_exp else "",
                tags=[ch["domain"], "v1演进", "2024基线"],
                body=f"""# {t1}

## 2024 年第一代实现方案
2024 年初团队针对**{ch['system']}**搭建了第一代工程架构，核心技术栈采用 **{tech1}**。

## 关键指标与历史参数记录
在该历史阶段，系统生产实测核心指标为：`{m1a}`、`{m1b}`。

## 阶段局限复盘
运行一段时间后，暴露的主要痛点为：{note1}。{v1_ref} 归属索引 [[{dom_hub}]] 与 [[2025-2026年度技术债务与演进路线图]]。
""",
                role="chain_v1",
                extra_links=[dom_hub, "2025-2026年度技术债务与演进路线图"],
            )
        )

        # v2 (2025)
        v2_prev = f"相比第一代 [[{t1}]] 的 {tech1}，本阶段实现了显著吞吐与精度跃升；后续于 2026 年进一步升级至 [[{t3}]]。" if is_exp else "该 2025 中期版本在吞吐与可用性间取得阶段性平衡，支撑了全年核心业务增长。"
        _register(
            NoteRecord(
                title=t2, date=d2, domain=ch["domain"],
                topic=ch["key"] if is_exp else "",
                status="deprecated" if is_exp else "active",
                superseded_by=t3 if is_exp else "",
                tags=[ch["domain"], "v2演进", "2025基线"],
                body=f"""# {t2}

## 2025 年第二代中期演进方案
2025 年团队针对**{ch['system']}**实施了第二代架构升级，核心方案切换为 **{tech2}**。

## 2025 阶段实测性能参数
中期版本上线后，集群实测核心指标提升至：`{m2a}`、`{m2b}`。

## 阶段评估与遗留瓶颈
{v2_prev} 本阶段遗留的新瓶颈表现为：{note2}。相关索引参见 [[{dom_hub}]]。
""",
                role="chain_v2",
                extra_links=[dom_hub, "2025-2026年度技术债务与演进路线图"],
            )
        )

        # v3 (2026 active)
        v3_prev = f"已正式替换 2024 年 [[{t1}]] 与 2025 年 [[{t2}]] 两代旧架构。" if is_exp else "经过 2024 至 2026 连续三代迭代重构，现已成为生产环境唯一推荐标准。"
        _register(
            NoteRecord(
                title=t3, date=d3, domain=ch["domain"],
                topic=ch["key"] if is_exp else "",
                status="active",
                superseded_by="",
                tags=[ch["domain"], "v3现行", "2026生产"],
                body=f"""# {t3}

## 2026 年第三代现行生产架构
目前生产环境中，**{ch['system']}**全面运行第三代终态方案：**{tech3}**。{v3_prev}

## 2026 现行生效参数与验收数据
当前集群稳定运行的核心参数与实测收益如下：
- 关键配置/吞吐指标：`{m3a}`
- 核心质量/成本指标：`{m3b}`

## 核心技术优势总结
本代升级核心收益在于：{note3}。完整领域知识图谱参见 [[{dom_hub}]] 与 [[核心性能压测与调优指标汇总MOC]]。
""",
                role="chain_v3",
                extra_links=[dom_hub, "核心性能压测与调优指标汇总MOC"],
            )
        )

    # 5. 20 Multimodal-Bearing Notes
    for mm in MULTIMODAL_NOTES:
        dom_hub = DOMAIN_TO_HUB[mm["domain"]]
        noise_md = f"\n![装饰徽标](../assets/{mm['noise_img']})\n" if mm["noise_img"] else ""
        tf_label, tf_val, _ = mm["text_fact"]
        body = f"""# {mm['title']}
{noise_md}
## 场景背景与集群规格
{mm['summary']}

## 文本侧基础台账
- **{tf_label}**：`{tf_val}`
- **归属排障/性能总览**：[[{dom_hub}]]、[[生产环境故障排障手册索引]]

## 现场截图 / 实测图表与架构拓扑
详细报错码、核心压测数据对比或组件流转参数未在正文重复抄录，请直接查阅下方高清多模态实证图片：

![{mm['caption']}](../assets/{mm['image']})
"""
        _register(
            NoteRecord(
                title=mm["title"],
                date=mm["date"],
                domain=mm["domain"],
                topic="",
                status="active",
                tags=[mm["domain"], "多模态证据", "实证记录"],
                body=body,
                role="multimodal",
                extra_links=list(mm["links"]) + [dom_hub, "生产环境故障排障手册索引"],
            )
        )

    # 6. 20 Core Subsystem Pillar & Leaf Deep-Dive Notes
    for cp in CORE_PILLAR_NOTES:
        dom_hub = DOMAIN_TO_HUB[cp["domain"]]
        f1, f2 = cp["facts"]
        body = f"""# {cp['title']}

## 架构定位与核心设计目标
{cp['desc']}

## 生产环境核心参数与量化指标
1. **{f1[0]}**：{f1[1]}；
2. **{f2[0]}**：{f2[1]}。

## 治理规范与关联索引
所有参数变更须经压测验证并同步更新领域总纲 [[{dom_hub}]] 与 [[分布式系统架构总览MOC]]，禁止未经审批在灰度之外直接修改生产默认值。
"""
        _register(
            NoteRecord(
                title=cp["title"],
                date=cp["date"],
                domain=cp["domain"],
                topic="",
                status="active",
                tags=[cp["domain"], "核心规范" if cp["pillar"] else "专项深度笔记"],
                body=body,
                role="pillar" if cp["pillar"] else "leaf_core",
                extra_links=list(cp["links"]) + [dom_hub, "分布式系统架构总览MOC"],
            )
        )

    # 7. 24 Sibling / Near-Twin Lexical Distractor Notes
    for d_idx, dist in enumerate(SIBLING_DISTRACTORS):
        dom_hub = DOMAIN_TO_HUB[dist["domain"]]
        p1, p2, p3 = dist["p1"], dist["p2"], dist["p3"]
        body = f"""# {dist['title']}

## 适用服务与环境边界声明
本文档仅适用于 **{dist['service']}**（请严格区分同名主链路或其他环境配置）。{dist['context']}

## 当前生效参数表
- `{p1[0]}` = **{p1[1]}**
- `{p2[0]}` = **{p2[1]}**
- `{p3[0]}` = **{p3[1]}**

## 对比参考与领域归档
对比主干生产配置请查阅关联笔记，领域总览归档于 [[{dom_hub}]]。
"""
        _register(
            NoteRecord(
                title=dist["title"],
                date=dist["date"],
                domain=dist["domain"],
                topic="",
                status="active",
                tags=[dist["domain"], "独立服务配置", "环境隔离"],
                body=body,
                role="distractor",
                extra_links=list(dist["links"]) + [dom_hub] + (["核心性能压测与调优指标汇总MOC"] if d_idx % 3 == 0 else []),
            )
        )

    # ==========================================================================
    # GRAPH TOPOLOGY CALIBRATION: Ensure rich realistic power-law buckets
    #   - Hub notes (>10): already have 14..38 incoming links!
    #   - Ensure Hubs link out to their child notes (so every leaf/distractor/implicit note has deg^- >= 1!)
    #   - Ensure Pillar notes (12 core pillars + 12 key active notes) land cleanly in bucket "6-10"!
    #   - Ensure ~45-55 component/active notes land in bucket "3-5"!
    #   - Keep leaf/distractor/incident/PDF/old notes cleanly in bucket "1-2"!
    # ==========================================================================
    domain_to_notes: Dict[str, List[NoteRecord]] = defaultdict(list)
    for nr in notes:
        if nr.role != "hub":
            domain_to_notes[nr.domain].append(nr)

    # (a) Each Domain Hub links out to all notes in its domain (authentic MOC index!),
    #     guaranteeing EVERY non-hub note gets at least deg^- >= 1!
    for h in HUB_SPECS:
        hub_note = by_title[h["title"]]
        for child in domain_to_notes[h["domain"]]:
            hub_note.extra_links.append(child.title)
        for pspec in pdf_specs:
            if pspec["domain"] == h["domain"]:
                hub_note.extra_links.append(pspec["title"])

    # (b) Cross-cutting Hubs link to relevant roles so mid-tier notes reach 3-5 and 6-10 realistically
    hub_debt = by_title["2025-2026年度技术债务与演进路线图"]
    for ep in EXPLICIT_PAIRS:
        hub_debt.extra_links.append(ep["new_title"])
    for ch in EVOLUTION_CHAINS:
        hub_debt.extra_links.append(ch["v3"][0])

    hub_perf = by_title["核心性能压测与调优指标汇总MOC"]
    for mm in MULTIMODAL_NOTES:
        if mm["image"].startswith("chart_"):
            hub_perf.extra_links.append(mm["title"])

    hub_sre = by_title["生产环境故障排障手册索引"]
    for mm in MULTIMODAL_NOTES:
        if mm["image"].startswith("term_"):
            hub_sre.extra_links.append(mm["title"])

    hub_arch = by_title["分布式系统架构总览MOC"]
    for cp in CORE_PILLAR_NOTES:
        if cp["pillar"]:
            hub_arch.extra_links.append(cp["title"])

    # (c) Reinforce domain-coherent peer links into the 12 core pillars + 12 key active notes
    #     so ~22-28 notes naturally sit in the 6-10 incoming degree bucket!
    pillar_targets = [cp["title"] for cp in CORE_PILLAR_NOTES if cp["pillar"]] + [
        ep["new_title"] for ep in EXPLICIT_PAIRS[:12]
    ]
    # Map each domain's non-hub, non-implicit-old notes to link cleanly to their domain pillar(s)
    pillar_by_domain: Dict[str, List[str]] = defaultdict(list)
    for pt in pillar_targets:
        pillar_by_domain[by_title[pt].domain].append(pt)

    # Compute current in-degrees helper
    all_valid_titles = set(by_title.keys()) | {p["title"] for p in pdf_specs}

    def _compute_in_degrees() -> Dict[str, int]:
        """Counts distinct source documents linking to each target document (matching MetadataAndGraphStore)."""
        deg: Dict[str, int] = {t: 0 for t in all_valid_titles}
        norm_map = {_normalize_doc_key(t): t for t in all_valid_titles}
        for nr in notes:
            rendered_links = set(WIKILINK_RE.findall(nr.body)) | set(nr.extra_links)
            if nr.superseded_by:
                rendered_links.add(nr.superseded_by)
            seen_t: Set[str] = set()
            for lk in rendered_links:
                nk = _normalize_doc_key(lk)
                tgt = norm_map.get(nk)
                if tgt and tgt != nr.title and tgt not in seen_t:
                    seen_t.add(tgt)
                    deg[tgt] += 1
        for pspec in pdf_specs:
            seen_t = set()
            for lk in WIKILINK_RE.findall(pspec["header_links"]):
                tgt = norm_map.get(_normalize_doc_key(lk))
                if tgt and tgt != pspec["title"] and tgt not in seen_t:
                    seen_t.add(tgt)
                    deg[tgt] += 1
        return deg

    # Carefully top up pillar_targets to land cleanly in [6, 9] (never spilling >10!)
    cur_deg = _compute_in_degrees()
    for pt in pillar_targets:
        dom = by_title[pt].domain
        # Candidate sources: same-domain notes (preferring active/multimodal/distractor/chain notes)
        same_dom_sources = [
            nr for nr in domain_to_notes[dom]
            if nr.title != pt and nr.role not in {"hub"}
        ]
        # Fallback cross-domain pillars if needed
        cross_sources = [
            nr for nr in notes
            if nr.role in {"explicit_new", "chain_v3", "multimodal", "distractor"}
            and nr.title != pt
            and nr not in same_dom_sources
        ]
        for src in same_dom_sources + cross_sources:
            if cur_deg[pt] >= 7:
                break
            existing = set(WIKILINK_RE.findall(src.body)) | set(src.extra_links)
            if pt not in existing:
                src.extra_links.append(pt)
                cur_deg[pt] += 1

    # Keep low-degree multimodal/incident leaf targets cleanly in bucket "1-2" for balanced RQ3 Multi-Hop!
    keep_low_deg = {
        "NVMe存储引擎随机读基准复盘",
        "大模型量化吞吐与PPL基准复盘",
        "Cilium-eBPF验证器复杂度排障实录",
        "Kubernetes-Volcano算力调度管线架构",
        "边缘计算RAG分层缓存架构设计",
        "实时推荐特征平台双存储架构",
        "vLLM多卡NCCL集合通信卡死排障",
        "CoreDNS连接追踪表耗尽排障实录",
        "TiKV协处理器大扫描OOM故障复盘",
        "2026Q1核心网关压测复盘",
        "ONNXRuntime内存池排障笔记",
        "PostgreSQL复制槽WAL暴涨事故处理",
        "Raft元数据集群脑裂排障实录",
    }

    # Top up a clean cohort of active evolution / chain_v3 / implicit_new notes to land in [3, 5]
    mid_targets = (
        [ep["new_title"] for ep in EXPLICIT_PAIRS[12:]]
        + [ip["new_title"] for ip in IMPLICIT_PAIRS[:16]]
        + [ch["v3"][0] for ch in EVOLUTION_CHAINS]
        + [mm["title"] for mm in MULTIMODAL_NOTES if mm["title"] not in keep_low_deg]
    )
    for mt in mid_targets:
        dom = by_title[mt].domain
        cands = [
            nr for nr in domain_to_notes[dom]
            if nr.title != mt and nr.role not in {"hub", "implicit_old"}
        ]
        for src in cands:
            if cur_deg[mt] >= 4:
                break
            # Never connect implicit_old <-> implicit_new directly!
            if by_title[mt].role == "implicit_new" and src.role == "implicit_old":
                continue
            existing = set(WIKILINK_RE.findall(src.body)) | set(src.extra_links)
            if mt not in existing:
                src.extra_links.append(mt)
                cur_deg[mt] += 1

    # Ensure keep_low_deg multimodal/incident leaf targets do not exceed deg=2 from cross-cutting Hub backlinks
    for hub_trim in (hub_perf, hub_sre):
        hub_trim.extra_links = [lk for lk in hub_trim.extra_links if lk not in keep_low_deg]

    # Ensure every single Hub note has deg^- >= 14 (already >10, verify and enrich from same-domain/cross notes)
    cur_deg = _compute_in_degrees()
    hub_titles = [h["title"] for h in HUB_SPECS]
    for ht in hub_titles:
        if cur_deg[ht] < 14:
            for src in notes:
                if cur_deg[ht] >= 15:
                    break
                if src.title == ht or src.role == "hub":
                    continue
                existing = set(WIKILINK_RE.findall(src.body)) | set(src.extra_links)
                if ht not in existing:
                    src.extra_links.append(ht)
                    cur_deg[ht] += 1

    # Guard against any non-hub accidentally spilling > 10, AND keep top Hubs realistic (<= 42)!
    final_deg = _compute_in_degrees()
    for nr in notes:
        if nr.role != "hub" and final_deg[nr.title] > 10:
            excess = final_deg[nr.title] - 9
            for src in reversed(notes):
                if excess <= 0:
                    break
                if src.role != "hub" and nr.title in src.extra_links and nr.title not in WIKILINK_RE.findall(src.body):
                    src.extra_links.remove(nr.title)
                    excess -= 1
    final_deg = _compute_in_degrees()
    for ht in hub_titles:
        if final_deg[ht] > 42:
            excess = final_deg[ht] - 38
            for src in reversed(notes):
                if excess <= 0:
                    break
                if src.domain != by_title[ht].domain and ht in src.extra_links and ht not in WIKILINK_RE.findall(src.body):
                    src.extra_links.remove(ht)
                    excess -= 1

    meta_index["in_degrees"] = _compute_in_degrees()
    return notes, meta_index


# ==============================================================================
# PART 5: 480 STRATIFIED QA BENCHMARK GENERATOR (8 CATEGORIES)
# ==============================================================================

def _clean_metric_token(expr: str) -> str:
    """Extracts the primary concrete value token from 'key=value' or 'a / b' strings."""
    s = expr.strip()
    if "=" in s:
        s = s.split("=", 1)[1].strip()
    if "/" in s:
        s = s.split("/", 1)[0].strip()
    return s


def _build_adjacency(notes: List[NoteRecord], pdf_specs: List[Dict[str, Any]]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    all_titles = {n.title for n in notes} | {p["title"] for p in pdf_specs}
    norm_map = {_normalize_doc_key(t): t for t in all_titles}
    out_adj: Dict[str, Set[str]] = {t: set() for t in all_titles}
    in_adj: Dict[str, Set[str]] = {t: set() for t in all_titles}

    for n in notes:
        lks = set(WIKILINK_RE.findall(n.body)) | set(n.extra_links)
        if n.superseded_by:
            lks.add(n.superseded_by)
        for lk in lks:
            tgt = norm_map.get(_normalize_doc_key(lk))
            if tgt and tgt != n.title:
                out_adj[n.title].add(tgt)
                in_adj[tgt].add(n.title)

    for p in pdf_specs:
        for lk in WIKILINK_RE.findall(p["header_links"]):
            tgt = norm_map.get(_normalize_doc_key(lk))
            if tgt and tgt != p["title"]:
                out_adj[p["title"]].add(tgt)
                in_adj[tgt].add(p["title"])

    return out_adj, in_adj


def generate_480_qa_items(
    notes: List[NoteRecord],
    pdf_specs: List[Dict[str, Any]],
    in_degrees: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Builds exactly 480 stratified QA items across 8 categories:
      1. single_hop: 90
      2. multi_hop: 90
      3. multimodal: 60
      4. temporal_explicit: 60
      5. temporal_implicit: 60
      6. temporal_historical: 45
      7. temporal_diachronic: 30
      8. unanswerable_near_ood: 45
    Also returns `ood_probes` for strict zero-leakage automated verification!
    """
    qa: List[Dict[str, Any]] = []
    out_adj, in_adj = _build_adjacency(notes, pdf_specs)
    note_by_title = {n.title: n for n in notes}

    def _bucket(title: str) -> str:
        return assign_degree_bucket(in_degrees.get(title, 0))

    def _add(
        qid: str,
        category: str,
        sub_category: str,
        query: str,
        temporal_intent: str,
        expected_docs: List[str],
        deprecated_docs: List[str],
        target_bucket: str,
        expected_keywords: List[str],
        forbidden_keywords: List[str],
        expect_conflict: bool,
        conflict_type: str,
        expect_refusal: bool,
        reference_answer: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Clean dedup & ensure forbidden never overlaps expected
        exp_clean = list(dict.fromkeys(k for k in expected_keywords if k))
        exp_low = {k.lower() for k in exp_clean}
        forb_clean = [k for k in dict.fromkeys(forbidden_keywords) if k and k.lower() not in exp_low]
        qa.append({
            "id": qid,
            "category": category,
            "sub_category": sub_category,
            "query": query,
            "temporal_intent": temporal_intent,
            "expected_docs": expected_docs,
            "deprecated_docs": deprecated_docs,
            "target_in_degree_bucket": target_bucket,
            "expected_keywords": exp_clean,
            "forbidden_keywords": forb_clean,
            "expect_conflict": expect_conflict,
            "conflict_type": conflict_type,
            "expect_refusal": expect_refusal,
            "reference_answer": reference_answer,
            "metadata": metadata or {},
        })

    # ==========================================================================
    # CATEGORY 1: single_hop (90 items spanning ALL 4 degree buckets!)
    #   - 16 items in ">10" (Hub/MOC governance policies)
    #   - 20 items in "6-10" (Core Pillar specs)
    #   - 24 items in "3-5" (Mid-degree active & multimodal text specs)
    #   - 30 items in "1-2" (24 sibling lexical distractors + 6 leaf deep-dives)
    # ==========================================================================
    sh_idx = 0

    # 1a. 16 Hub/MOC target items (bucket ">10")
    hub_q_specs = [
        (0, 0, "在分布式系统架构治理纲要中，跨可用区最小副本数 min_az_replicas 强制要求是多少？"),
        (0, 1, "分布式系统季度容灾演练的 RTO 上限 disaster_rto_cap 设定为多少？"),
        (1, 0, "生产环境故障排障手册中，P0 核心故障响应 SLA（p0_ack_sla）规定为多长时间？"),
        (1, 1, "发生核心线上事故后，根因复盘 COE 报告的提交窗口 coe_submit_window 是多久？"),
        (2, 0, "核心性能压测基线中，全链路压测峰值流量倍数 stress_peak_multiplier 要求达到几倍？"),
        (2, 2, "核心在线接口的 P99 延迟红线 core_api_p99_redline 划定在多少毫秒？"),
        (3, 0, "大模型推理集群的显存安全水位上限 gpu_vram_safe_cap 规定不能超过多少？"),
        (3, 1, "模型量化方案上线验收允许的最大 PPL 困惑度漂移上限 quant_ppl_drift_max 是多少？"),
        (4, 0, "云原生数据库选型规范中，核心主从复制延迟告警红线 repl_lag_alert_ms 设为了多少？"),
        (4, 2, "金融账务核心库在数据库选型总纲中的 RPO 目标 ledger_rpo_target 是多少？"),
        (5, 0, "零信任安全架构总纲规定的内部东西向 TLS 最低协议版本 min_internal_tls 是什么？"),
        (6, 0, "可观测性建设全景图中，全局监控指标时间序列基数上限 metrics_cardinality_cap 是多少？"),
        (7, 0, "Kubernetes 算力基础设施总纲中，通用业务集群 CPU 超卖上限比例 cpu_overcommit_ratio 是多少？"),
        (8, 0, "RAG 检索引擎设计总纲对个人知识库增量同步延迟的 SLO（kb_sync_slo）要求是多少？"),
        (9, 0, "MLOps 平台架构总览中，特征平台线上线下一致性底线 feature_parity_floor 要求达到多少？"),
        (10, 0, "2025-2026 年度技术债务路线图规定的废弃协议强制下线宽限期 deprecation_grace_days 是几天？"),
    ]
    for h_i, p_i, q_txt in hub_q_specs:
        sh_idx += 1
        h = HUB_SPECS[h_i]
        p_label, p_expr, p_kw = h["policies"][p_i]
        _add(
            qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="hub_governance",
            query=q_txt, temporal_intent="none",
            expected_docs=[h["title"]], deprecated_docs=[],
            target_bucket=_bucket(h["title"]),
            expected_keywords=[p_kw], forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{h['title']} 规定 {p_label} 为 {p_expr}。",
            metadata={"target_in_degree": in_degrees.get(h["title"], 0), "domain": h["domain"]},
        )

    # 1b. 20 Core Pillar items (bucket "6-10")
    pillar_notes = [cp for cp in CORE_PILLAR_NOTES if cp["pillar"]]
    pillar_q_templates = [
        (0, 0, "双层 Hash 块级增量同步机制在 SQLite 中同时维护了哪两个字段来区分文件级与块级变更？"),
        (0, 1, "目录增量扫描时如果 file_hash 未发生变化，单文件跳过耗时在什么量级，未变更段落向量复用率是多少？"),
        (1, 0, "双链图谱度去偏扩散召回算法中，默认的节点入度去偏指数 debias_gamma 设为了多少？"),
        (1, 1, "双链图谱三路混合检索加权 RRF 融合时，平滑常数 rrf_k 以及 BM25 路权重 w_bm25 分别是多少？"),
        (2, 0, "CRAG 三区间冲突感知状态机中，高置信直通阈值 tau_high 和无答案拒答红线 tau_low 分别是多少？"),
        (2, 1, "当 CRAG 状态机进入冲突仲裁态时，系统会自动将生成模型路由至哪一档位以及多少参数量级的旗舰模型？"),
        (3, 0, "时序意图门控规范中，指数时间衰减半衰期 half_life_days 和 diachronic 意图对应的衰减系数 alpha 分别是多少？"),
        (3, 1, "零元数据隐式冲突检测规范中，触发矛盾概率计算的语义相似度下限和告警阈值 theta_c 分别是多少？"),
        (4, 0, "NVMe 存储引擎深度调优手册中，生产裸金属绑定的 nvme_poll_queues 参数和写放大系数 WAF 是多少？"),
        (4, 1, "NVMe 存储节点在 XFS 挂载选项和透明大页（THP）方面的强制加固参数分别是什么？"),
        (5, 0, "FastAPI 异步网关隔离 ONNX CPU 阻塞推理的有界线程池上限 max_inference_workers 设为了多少？"),
        (5, 1, "FastAPI 异步网关中 HTTPX 上游连接池的 max_connections 与 max_keepalive_connections 分别是多少？"),
        (6, 0, "Triton 重排动态合批规范中，TensorRT 混合精度配置和工作空间配额 workspace_mb 分别是多少？"),
        (6, 1, "Triton 重排服务为了消除核函数排队，使用的模型控制模式和单卡 cuda_streams_per_model 是多少？"),
        (7, 0, "Ray Train 弹性分布式训练排障手册中，节点失联心跳上限 ray_health_timeout_s 和最大故障容忍数是多少？"),
        (7, 1, "DeepSpeed 分布式训练排障手册中，梯度规约桶大小 reduce_bucket_size 设为了多少，是否开启 overlap_comm？"),
        (8, 0, "容器网络 eBPF 替换 kube-proxy 后采用的负载均衡算法和一致性哈希表大小 maglev_table_size 是多少？"),
        (9, 0, "企业密钥托管手册中，生产 5 节点 Vault 集群采用什么自动解封方式以及 Shamir 恢复阈值是多少？"),
        (10, 0, "多云数据库灾备规范中，核心账务库强制使用的同步提交级别和流复制心跳超时 wal_receiver_timeout 是多少？"),
        (11, 0, "全链路混沌工程规范使用什么工具向非核心 AZ 注入故障，网络延迟注入阈值是多少？"),
    ]
    for cp_i, f_i, q_txt in pillar_q_templates:
        sh_idx += 1
        cp = pillar_notes[cp_i]
        flabel, ftext, kw1, kw2 = cp["facts"][f_i]
        _add(
            qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="pillar_spec",
            query=q_txt, temporal_intent="none",
            expected_docs=[cp["title"]], deprecated_docs=[],
            target_bucket=_bucket(cp["title"]),
            expected_keywords=[kw1, kw2], forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{cp['title']}：{flabel} — {ftext}。",
            metadata={"target_in_degree": in_degrees.get(cp["title"], 0), "domain": cp["domain"]},
        )

    # 1c. 24 Mid-Degree Component / Active Notes (dynamically targeting bucket "3-5" docs!)
    mid_bucket_docs = [
        t for t, deg in sorted(in_degrees.items())
        if assign_degree_bucket(deg) == "3-5" and t in note_by_title
    ]
    # Build concrete question pool for notes across multimodal text facts, explicit_new[12:], chain_v3, implicit_new[:12]
    mid_q_candidates: List[Tuple[str, str, List[str], str, str]] = []
    for mm in MULTIMODAL_NOTES:
        lbl, val, kw = mm["text_fact"]
        mid_q_candidates.append((
            mm["title"],
            f"在《{mm['title']}》的文本基础台账中，{lbl}记录的具体数值是多少？",
            [kw],
            f"{mm['title']} 记录 {lbl} 为 {val}。",
            mm["domain"],
        ))
    for ep in EXPLICIT_PAIRS:
        mid_q_candidates.append((
            ep["new_title"],
            f"在 2026 现行文档《{ep['new_title']}》中，{ep['entity']}的配套运行参数 {ep['new_p2_name']} 固定设为了多少？",
            [ep["new_k3"]],
            f"{ep['new_title']} 规定 {ep['new_p2_name']} 为 {ep['new_p2']}。",
            ep["domain"],
        ))
    for ch in EVOLUTION_CHAINS:
        t3, _, tech3, m3a, m3b, _ = ch["v3"]
        mid_q_candidates.append((
            t3,
            f"在现行第三代架构《{t3}》中，{ch['system']}的核心技术栈与关键实测指标分别是什么？",
            [_clean_metric_token(m3a), _clean_metric_token(m3b)],
            f"{t3} 采用 {tech3}，核心指标为 {m3a}、{m3b}。",
            ch["domain"],
        ))
    for ip in IMPLICIT_PAIRS:
        mid_q_candidates.append((
            ip["new_title"],
            f"在《{ip['new_title']}》中，{ip['system']}同步切换后的参数 {ip['param3']} 配置值是什么？",
            [_clean_metric_token(ip["new_v3"])],
            f"{ip['new_title']} 将 {ip['param3']} 配置为 {ip['new_v3']}。",
            ip["domain"],
        ))

    # Pick 24 items whose target doc actually sits in bucket "3-5"!
    picked_mid_titles: Set[str] = set()
    for title, q_txt, kws, ref_ans, dom in mid_q_candidates:
        if sh_idx >= 16 + 20 + 24:
            break
        if _bucket(title) == "3-5" and title not in picked_mid_titles:
            picked_mid_titles.add(title)
            sh_idx += 1
            _add(
                qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="component_spec",
                query=q_txt, temporal_intent="none",
                expected_docs=[title], deprecated_docs=[],
                target_bucket=_bucket(title),
                expected_keywords=kws, forbidden_keywords=[],
                expect_conflict=False, conflict_type="none", expect_refusal=False,
                reference_answer=ref_ans,
                metadata={"target_in_degree": in_degrees.get(title, 0), "domain": dom},
            )
    # If fewer than 24 unique titles in 3-5, add second angle on 3-5 docs
    for title, q_txt, kws, ref_ans, dom in mid_q_candidates:
        if sh_idx >= 16 + 20 + 24:
            break
        if _bucket(title) == "3-5" and (title, q_txt) not in {(x["expected_docs"][0], x["query"]) for x in qa}:
            sh_idx += 1
            _add(
                qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="component_spec",
                query=q_txt, temporal_intent="none",
                expected_docs=[title], deprecated_docs=[],
                target_bucket=_bucket(title),
                expected_keywords=kws, forbidden_keywords=[],
                expect_conflict=False, conflict_type="none", expect_refusal=False,
                reference_answer=ref_ans,
                metadata={"target_in_degree": in_degrees.get(title, 0), "domain": dom},
            )

    # 1d. 30 Low-Degree Leaf & Sibling Distractor items (bucket "1-2"!)
    # All 24 sibling distractors (hard lexical near-twins!) + 6 leaf deep-dives = 30 items!
    for dist in SIBLING_DISTRACTORS:
        sh_idx += 1
        p1, p2, p3 = dist["p1"], dist["p2"], dist["p3"]
        q_txt = (
            f"针对独立服务「{dist['service']}」，其配置中 `{p1[0]}` 和 `{p2[0]}` 分别设为了多少？"
            f"（注意区分同名其他环境或业务线配置）"
        )
        _add(
            qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="sibling_distractor_target",
            query=q_txt, temporal_intent="none",
            expected_docs=[dist["title"]], deprecated_docs=[],
            target_bucket=_bucket(dist["title"]),
            expected_keywords=[p1[1], p2[1]], forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{dist['title']}（{dist['service']}）配置 {p1[0]}={p1[1]}、{p2[0]}={p2[1]}、{p3[0]}={p3[1]}。",
            metadata={"target_in_degree": in_degrees.get(dist["title"], 0), "domain": dist["domain"]},
        )

    leaf_cores = [cp for cp in CORE_PILLAR_NOTES if not cp["pillar"]][:6]
    leaf_q_txts = [
        "全链路 SLO 错误预算多窗口燃烧率模型中，P0 紧急告警触发的 1h 燃烧率阈值 burn_rate_1h 是多少？",
        "SGLang 结构化 JSON 输出启用 xgrammar_backend 压缩跳转后，固定字段解码速度提升了多少倍？",
        "DuckDB 本地向量化查询分析引擎设置的内存上限 duckdb_memory_limit 和并发线程数 duckdb_threads 是多少？",
        "WebGPU 浏览器端预研中，bge-small-zh-q4 模型体积以及单条查询本地编码耗时分别是多少？",
        "公网入口 WAF 规则引擎中，单 IP 10 秒内触发人机校验的阈值 cc_burst_limit 和检测延迟上限是多少？",
        "Hopper 架构运行 FlashAttention-3 FP8 异步流水线时，8K 序列注意力算子的实测算力达到了多少 TFLOPS？",
    ]
    for lc, q_txt in zip(leaf_cores, leaf_q_txts):
        sh_idx += 1
        flabel, ftext, kw1, kw2 = lc["facts"][0]
        _add(
            qid=f"SH-{sh_idx:03d}", category="single_hop", sub_category="leaf_deep_dive",
            query=q_txt, temporal_intent="none",
            expected_docs=[lc["title"]], deprecated_docs=[],
            target_bucket=_bucket(lc["title"]),
            expected_keywords=[kw1, kw2], forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{lc['title']}：{flabel} — {ftext}。",
            metadata={"target_in_degree": in_degrees.get(lc["title"], 0), "domain": lc["domain"]},
        )

    assert sh_idx == 90, f"Expected 90 single_hop, got {sh_idx}"

    # ==========================================================================
    # CATEGORY 2: multi_hop (90 items: 1-hop outgoing, 1-hop backlink, 2-hop chain!)
    # Balanced across target_in_degree_bucket: 1-2 (~28), 3-5 (~24), 6-10 (~22), >10 (~16)
    # CRITICAL: Query anchors on Seed Doc A's concept/param and NEVER leaks Answer Doc B's title!
    # ==========================================================================
    mh_idx = 0

    def _add_mh(
        sub_cat: str,
        seed_doc: str,
        doc2: str,
        doc3: Optional[str],
        query: str,
        expected_keywords: List[str],
        ref_ans: str,
    ) -> None:
        nonlocal mh_idx
        if sub_cat == "2hop_chain":
            assert doc3 is not None
            bridge_doc: Optional[str] = doc2
            answer_doc = doc3
        else:
            answer_doc = doc2
            bridge_doc = doc3
        # Strictly verify real graph connectivity!
        if sub_cat == "1hop_outgoing":
            assert answer_doc in out_adj.get(seed_doc, set()), f"Missing outgoing edge {seed_doc} -> {answer_doc}"
            exp_docs = [seed_doc, answer_doc]
        elif sub_cat == "1hop_backlink":
            assert seed_doc in out_adj.get(answer_doc, set()), f"Missing backlink edge {answer_doc} -> {seed_doc}"
            exp_docs = [seed_doc, answer_doc]
        elif sub_cat == "2hop_chain":
            assert bridge_doc is not None
            hop1_ok = (bridge_doc in out_adj.get(seed_doc, set())) or (seed_doc in out_adj.get(bridge_doc, set()))
            hop2_ok = (answer_doc in out_adj.get(bridge_doc, set())) or (bridge_doc in out_adj.get(answer_doc, set()))
            assert hop1_ok and hop2_ok, f"Broken 2-hop chain: {seed_doc} <-> {bridge_doc} <-> {answer_doc}"
            exp_docs = [seed_doc, bridge_doc, answer_doc]
        else:
            raise ValueError(sub_cat)

        mh_idx += 1
        _add(
            qid=f"MH-{mh_idx:03d}", category="multi_hop", sub_category=sub_cat,
            query=query, temporal_intent="none",
            expected_docs=exp_docs, deprecated_docs=[],
            target_bucket=_bucket(answer_doc),
            expected_keywords=expected_keywords, forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=ref_ans,
            metadata={
                "seed_doc": seed_doc,
                "bridge_doc": bridge_doc or "",
                "answer_doc": answer_doc,
                "target_in_degree": in_degrees.get(answer_doc, 0),
                "all_doc_buckets": [_bucket(d) for d in exp_docs],
            },
        )

    # --- 2A. 28 Multi-Hop items targeting Low-Degree Leaf/Incident/PDF/Distractor Docs (bucket "1-2") ---
    # Includes outgoing, backlink, and 2-hop chains!
    mh_low_specs = [
        # Outgoing to multimodal/PDF/leaf docs
        ("1hop_outgoing", "NVMe存储引擎深度调优手册", "分布式存储引擎选型与跨页压测报告", None,
         "绑定 nvme_poll_queues=8 且 WAF=1.38 的高性能存储节点，其归档的跨页压测报告中 LeanStore-NVMe 的 100GB 崩溃恢复耗时和 P999 尾延迟分别是多少？",
         ["4.2", "185"], "LeanStore-NVMe 的 100GB 崩溃恢复耗时为 4.2s，混合读写 P999 尾延迟为 185 us。"),
        ("1hop_outgoing", "NVMe存储引擎深度调优手册", "NVMe存储引擎随机读基准复盘", None,
         "关闭透明大页 THP=never 并挂载 XFS noatime 的裸金属节点，在关联的随机读基准实测中使用了多少个 fio 并发线程？",
         ["32线程"], "该随机读基准压测采用 fio_numjobs=32线程。"),
        ("1hop_outgoing", "模型量化管线演进-AWQ与IQ4-2026", "大模型量化吞吐与PPL基准复盘", None,
         "使用 512 条校准样本和 group_size=128 的重要性矩阵量化方案，其关联的吞吐基准评测中 FP8-E4M3 的单卡生成吞吐与 PPL 困惑度分别是多少？",
         ["46.2", "5.84"], "FP8-E4M3 吞吐为 46.2 tokens/s，PPL 为 5.84。"),
        ("1hop_outgoing", "服务网格数据面演进-Cilium-eBPF-2026", "Cilium-eBPF验证器复杂度排障实录", None,
         "将东西向网格 P99 额外延迟压低至 1.65ms 的无 Sidecar 架构在边缘节点灰度升级时，触发的内核验证器报错码和受影响节点数是多少？",
         ["ERR_BPF_COMPLEXITY_3109", "14节点"], "报错码为 ERR_BPF_COMPLEXITY_3109，受影响边缘节点数为 14节点。"),
        ("1hop_outgoing", "实时订单风控流式数仓设计", "流式数仓与湖仓一体CDC延迟对比白皮书", None,
         "日均处理 2.8 亿条风控事件的流式数仓所关联的湖仓延迟对比白皮书中，Apache Paimon 的端到端可见 P99 延迟和单节点写入速率是多少？",
         ["34.2", "185K"], "Apache Paimon 端到端可见 P99 为 34.2 s，单节点写入速率为 185K rows/s。"),
        ("1hop_outgoing", "GPU算力调度演进-Volcano与MPS-2026", "Kubernetes-Volcano算力调度管线架构", None,
         "通过 Gang 调度与 4 路显存切分将 GPU 利用率提升至 71% 的集群，其配套调度管线当前总共纳管了多少张 GPU 物理卡？",
         ["256张"], "该算力调度管线共纳管 256张 GPU 物理卡。"),
        ("1hop_outgoing", "边缘计算迁移Cloudflare-Workers架构-2026", "边缘计算RAG分层缓存架构设计", None,
         "将全球冷启动压至 4.2ms、TTFB 降至 18ms 的边缘计算运行时，在承载分层缓存架构时总共覆盖了多少个全球 POP 节点？",
         ["42个POP"], "边缘 RAG 分层缓存已覆盖 42个POP。"),
        ("1hop_outgoing", "在线特征库迁移DragonflyDB实践-2026", "实时推荐特征平台双存储架构", None,
         "采用多线程 Shared-Nothing 架构将特征读取 P99 降至 2.1ms 的在线特征库，其关联的推荐特征平台当前注册了多少组活跃特征？",
         ["340组"], "实时推荐特征平台当前线上注册活跃特征组数量为 340组。"),
        ("1hop_outgoing", "全链路容量规划与混沌工程规范", "全链路SLO错误预算告警策略", None,
         "每双周使用 ChaosMesh 注入 5% 丢包与 120ms 延迟的容灾体系，其下游关联的错误预算告警规范对核心交易接口设定的月度可用性目标和允许停机分钟数是多少？",
         ["99.95%", "21.6分钟"], "月度可用性目标 99.95%，允许停机错误预算为 21.6分钟/月。"),
        ("1hop_outgoing", "Ray与DeepSpeed分布式训练排障手册", "vLLM多卡NCCL集合通信卡死排障", None,
         "将梯度规约桶设为 500MB 并开启 overlap_comm 的分布式训练排障体系，其联动的多卡推理通信卡死复盘中使用的网卡型号和报错码是什么？",
         ["ConnectX-7-200G", "ERR_NCCL_WATCHDOG_8814"], "网卡型号为 ConnectX-7-200G，报错码为 ERR_NCCL_WATCHDOG_8814。"),
        ("1hop_outgoing", "容器网络eBPF直连与连接追踪手册", "CoreDNS连接追踪表耗尽排障实录", None,
         "采用 maglev_table_size=16381 替代 kube-proxy 的网络调优体系，其关联的域名解析丢包排障实录中记录的报错码和集群 Pod 规模是多少？",
         ["ERR_NF_CONNTRACK_5192", "4200Pod"], "报错码为 ERR_NF_CONNTRACK_5192，集群规模为 4200Pod。"),
        ("1hop_outgoing", "多云数据库灾备与事务隔离规范", "TiKV协处理器大扫描OOM故障复盘", None,
         "设定 idle_in_transaction_session_timeout=45s 与 lock_timeout=8s 的多云数据库治理体系，其关联的分布式存储下推计算 OOM 故障报错码和 Region 总数是多少？",
         ["ERR_TIKV_COPR_9043", "86000个"], "报错码为 ERR_TIKV_COPR_9043，TiKV Region 总数为 86000个。"),
        ("1hop_outgoing", "向量检索引擎迁移Qdrant复盘-2026", "分层缓存反向索引失效设计-2026", None,
         "将查询超时收紧至 4.5s 且固定 HNSW 参数 m=24 的向量检索迁移后，其下游联动缓存层设定的 L2 语义余弦阈值与兜底 TTL 是多少？",
         ["0.965", "3600s"], "L2 语义余弦阈值为 0.965，兜底 TTL 为 3600s。"),
        ("1hop_outgoing", "分布式存储引擎选型与跨页压测报告", "Raft元数据集群脑裂排障实录", None,
         "基于 Xeon 6430 和 PM9A3 NVMe 裸金属撰写的存储压测报告，其抬头关联的元数据主节点异常退位事故涉及多少个分片且报错码是什么？",
         ["12分片", "ERR_RAFT_LEASE_4091"], "故障触发分片组为 12分片，终端报错码为 ERR_RAFT_LEASE_4091。"),
        # Backlinks into 1-2 leaf/distractor/PDF docs (Target links TO Seed!)
        ("1hop_backlink", "网关限流v2-自适应令牌桶演进-2026", "支付网关限流配置-生产环境", None,
         "反向引用了核心订单 BBR 自适应令牌桶（batch_tokens=500）架构的资金扣款独立生产网关，将 batch_tokens 和峰值 QPS 保护上限收紧为了多少？",
         ["200", "28000 QPS"], "支付网关生产环境 batch_tokens=200，峰值保护上限 28000 QPS。"),
        ("1hop_backlink", "网关限流v2-自适应令牌桶演进-2026", "风控网关限流配置-灰度Staging", None,
         "关联参考了自适应令牌桶主干方案的预发灰度风控网关，其单节点压测基线 QPS 和冷却窗口 cooldown_window 是多少？",
         ["9500 QPS", "10s"], "风控网关灰度集群单节点压测基线为 9500 QPS，cooldown_window=10s。"),
        ("1hop_backlink", "向量检索引擎迁移Qdrant复盘-2026", "用户画像检索Qdrant集群配置", None,
         "同样基于 Qdrant 引擎但反向独立部署的 5000 万条 256 维用户兴趣向量库，将查询超时和 HNSW 参数 ef_construct 设为了多少？",
         ["1.8s", "128"], "用户画像检索 Qdrant 集群 vector_query_timeout=1.8s，ef_construct=128。"),
        ("1hop_backlink", "推理引擎KV-Cache量化升级记录-2026", "离线批处理集群vLLM部署规范", None,
         "与在线 24GB 集群 FP8 E4M3 升级方案相区分的夜间离线摘要批处理集群，其单卡 max_num_seqs 上限和 KV 量化格式是什么？",
         ["128路", "fp8_e5m2"], "离线批处理 vLLM 集群 max_num_seqs=128路，kv_cache_dtype=fp8_e5m2。"),
        ("1hop_backlink", "推理引擎KV-Cache量化升级记录-2026", "SGLang结构化输出FSM压缩调优", None,
         "联动参考了线上 FP8 KV Cache 升级方案的另一套代码工具调用推理引擎，开启 RadixAttention 后前缀缓存命中比例与首字延迟降幅是多少？",
         ["0.78", "64%"], "SGLang RadixAttention 的 radix_cache_ratio=0.78，系统提示词首字延迟降低 64%。"),
        ("1hop_backlink", "实时推荐特征平台双存储架构", "DuckDB本地湖仓Parquet向量化查询", None,
         "向上关联了 340 组在线特征平台的单机嵌入式湖仓查询工具，导出 Parquet 时推荐的 row_group_size 与扫描吞吐是多少？",
         ["122880", "3.4GB/s"], "DuckDB 导出 Parquet 最佳 row_group_size=122880 行，扫描吞吐 3.4GB/s。"),
        ("1hop_backlink", "边缘计算RAG分层缓存架构设计", "WebGPU浏览器端轻量Embedding实验", None,
         "作为 42 个全球边缘 POP 分层缓存终端补充的浏览器端本地检索预研方案，其 IndexedDB 向量缓存配额上限 idb_quota_mb 设为了多少？",
         ["256MB"], "浏览器端向量缓存配额上限 idb_quota_mb=256MB。"),
        ("1hop_backlink", "零信任微服务mTLS与OPA策略架构", "WAF规则引擎热加载与CC防护配置", None,
         "协同零信任 186 个已接入服务在公网入口布防的安全规则引擎，为防正则回溯攻击切换了什么匹配引擎且单条检测延迟预算上限是多少？",
         ["Hyperscan", "1.2ms"], "切换至 Hyperscan/RE2 线性时间匹配引擎，waf_budget_ms=1.2ms。"),
        ("1hop_backlink", "分布式训练异步内存分片Checkpoint-2026", "MinIO纠删码对象池与冷热分层", None,
         "承载 14.5GB/s 异步分片 Checkpoint 上传的底层私有化对象存储池，采用什么纠删码条带布局且小文件内联聚合阈值是多少？",
         ["EC:4", "128KB"], "MinIO 采用 EC:4 纠删码条带，小于 128KB 的对象内联存储。"),
        ("1hop_backlink", "实时订单风控流式数仓设计", "Pulsar多租户消息队列分层存储评估", None,
         "在评估替代或补充实时订单风控消息层的计算存储分离队列方案中，冷消息卸载至对象存储的积压阈值与回溯成本降幅分别是多少？",
         ["2048MB", "62%"], "Pulsar 冷消息自动卸载阈值 offload_threshold_mb=2048MB，历史回溯成本下降 62%。"),
        # 2-hop chains landing on 1-2 leaf/PDF/incident docs
        ("2hop_chain", "网关限流初版方案-固定窗口-2025", "网关限流v2-自适应令牌桶演进-2026", "2026Q1核心网关压测复盘",
         "早期采用 12000 QPS 固定窗口计数器被替代后，新版双层自适应限流在 8 节点 16C32G 集群 4 小时压测中的异常错误率与 P99 延迟是多少？",
         ["0.012%", "19.4"], "新版压测异常错误率 0.012%，P99 延迟降至 19.4ms。"),
        ("2hop_chain", "大模型推理解码配置-FP16旧版-2025", "推理引擎KV-Cache量化升级记录-2026", "ONNXRuntime内存池排障笔记",
         "单卡仅 16 路并发的 FP16 旧配置升级至 52 路后，其下游配套的 8GiB 容器重排引擎若触发内存溢出 OOM，应把扩增策略和内存上限改为什么？",
         ["kSameAsRequested", "6144"], "将 arena_extend_strategy 改为 kSameAsRequested，gpu_mem_limit_mb 设为 6144。"),
        ("2hop_chain", "订单库定时轮询同步脚本方案-2024", "订单库CDC迁移Debezium逻辑解码-2026", "PostgreSQL复制槽WAL暴涨事故处理",
         "从每 60 秒轮询升级到 500ms 逻辑解码后，上游主库在升级期间遗留导致 184GB 日志暴涨的僵尸复制槽名称及保留上限加固参数是什么？",
         ["debezium_cdc_v1_stale", "4096MB"], "僵尸复制槽为 debezium_cdc_v1_stale，max_slot_wal_keep_size=4096MB。"),
        ("2hop_chain", "端侧模型初版RTN-INT4量化记录-2025", "模型量化管线演进-AWQ与IQ4-2026", "2026端侧大模型量化与异构推理评测白皮书",
         "取代 32 条校准样本均匀量化的新版重要性矩阵方案，其关联评测白皮书中挂载 0.25B Eagle-2 草稿头后的无损加速比与平均接受长度是多少？",
         ["2.27x", "3.42"], "无损加速比为 2.27x，平均接受长度 Mean Accepted Tokens 稳定在 3.42。"),
    ]
    for tup in mh_low_specs:
        _add_mh(*tup)

    # --- 2B. 24 Multi-Hop items targeting Mid-Degree Component Docs (bucket "3-5") ---
    # Pick real connected pairs/triples where answer_doc has actual bucket == "3-5"!
    mh_mid_pool = [
        ("1hop_outgoing", "RAG问答缓存初版TTL方案-2025", "分层缓存反向索引失效设计-2026", None,
         "早期仅靠 1800s 被动过期导致 34% 脏读的缓存机制被重构后，新版双层语义缓存的余弦判定阈值和兜底过期时长改为了多少？",
         ["0.965", "3600s"], "L2 语义余弦阈值为 0.965，兜底 TTL 设为 3600s。"),
        ("1hop_outgoing", "文本固定窗口切分实验记录-2025", "父子块与标题树切分优化-2026", None,
         "替代 500 字符平铺硬切分造成表格截断的新版结构化切分策略，将子块和父块最大字符长度分别设定为了多少？",
         ["280", "900"], "子块最大 280 字符（重叠 45 字符），父块最大 900 字符。"),
        ("1hop_outgoing", "父子块与标题树切分优化-2026", "多模态图片分级路由策略", None,
         "采用 280 字符子块与 900 字符父块的结构化切分体系，针对文档内嵌装饰小图和分割横幅设置的过滤像素阈值与宽高比红线是多少？",
         ["120px", "7.5"], "宽高小于 120px 或宽高比大于 7.5:1 的图片直接零开销过滤。"),
        ("1hop_outgoing", "分布式锁初版Redlock实践-2024", "分布式锁弃用Redlock迁移etcd租约-2026", None,
         "因缺少栅栏令牌在 GC 停顿后引发双主脏写而被淘汰的 30s 锁方案，替换后的新分布式互斥锁的租约时长与心跳续约间隔分别是多少？",
         ["15s", "5s"], "etcd 租约 lease_ttl=15s，keepalive_interval=5s。"),
        ("1hop_outgoing", "单机Prometheus本地TSDB方案-2024", "监控指标存储迁移VictoriaMetrics集群-2026", None,
         "数据仅能保留 15 天且写入上限 180k/s 的单机时序库迁移升级后，新分布式监控存储的保留周期与最大写入吞吐是多少？",
         ["90d", "1.4M"], "VictoriaMetrics 集群保留周期 90d，最大写入吞吐 1.4M samples/s。"),
        ("1hop_outgoing", "K8s节点扩容初版ClusterAutoscaler-2024", "K8s弹性算力迁移Karpenter实践-2026", None,
         "将冷启动扩容长达 185 秒的静态节点组方案替换后，新版弹性算力组件把 P95 扩容时长压缩至多少秒且 Spot 实例占比达到多少？",
         ["38s", "65%"], "Karpenter 将 node_scale_up_p95 压缩至 38s，Spot 实例占比达 65%。"),
        ("1hop_outgoing", "网关鉴权初版有状态Session方案-2024", "网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026", None,
         "淘汰强依赖中心 Redis 的 7200s 有状态会话方案后，新版无状态网关鉴权采用的签名算法和令牌有效期 jwt_ttl 是多少？",
         ["Ed25519", "900s"], "采用 Ed25519 签名算法，jwt_ttl=900s。"),
        ("1hop_outgoing", "实时明细聚合初版ES7集群方案-2024", "实时数仓迁移ClickHouse列存复盘-2026", None,
         "倒排索引空间膨胀 2.8 倍的旧版实时聚合集群被替换后，新列存引擎的写入吞吐与压缩后空间比分别是多少？",
         ["320k", "0.35x"], "ClickHouse 写入速率 320k rows/s，空间比降至 0.35x。"),
        ("1hop_outgoing", "PostgreSQL默认Autovacuum配置-2024", "PostgreSQL表级激进Autovacuum调优-2026", None,
         "因默认 0.20 清理触发比例导致订单表索引膨胀 3.4 倍后，重构后的热点表级激进回收将 scale_factor 与 cost_limit 调为了多少？",
         ["0.02", "2400"], "表级调优将 vacuum_scale_factor 设为 0.02，vacuum_cost_limit 提至 2400。"),
        ("1hop_outgoing", "链路追踪初版头部1%随机采样-2025", "链路追踪升级OTel尾部动态采样-2026", None,
         "早期 98.8% 异常链路被提前丢弃的采样机制升级后，新版动态采样方案的慢请求判定阈值和基础采样率分别是多少？",
         ["800ms", "15%"], "尾部动态采样 slow_threshold=800ms，base_rate=15%，异常捕获率 100%。"),
        ("1hop_outgoing", "分布式训练初版同步NFS落盘方案-2024", "分布式训练异步内存分片Checkpoint-2026", None,
         "每次保存检查点阻塞 GPU 长达 142 秒的旧方案替换后，新版异步落盘将训练停顿压缩到了几秒且单分片大小是多少？",
         ["3.6s", "64MB"], "异步内存分片将停顿压至 3.6s，分片大小 part_size=64MB。"),
        ("1hop_outgoing", "边缘接入初版中心OpenResty代理-2024", "边缘计算迁移Cloudflare-Workers架构-2026", None,
         "中心机房冷启动达 240ms 的传统代理下线后，新版边缘计算运行时的冷启动耗时和全局 P95 TTFB 降到了多少？",
         ["4.2ms", "18ms"], "Cloudflare Workers 冷启动 4.2ms，global_ttfb_p95 降至 18ms。"),
        ("1hop_outgoing", "在线特征库初版RedisCluster方案-2025", "在线特征库迁移DragonflyDB实践-2026", None,
         "热点批量查询 P99 飙升至 14.6ms 且占用 128GB 内存的旧特征库替换后，新引擎将 P99 读延迟与内存成本分别压低至多少？",
         ["2.1ms", "54GB"], "DragonflyDB 将 feature_read_p99 压低至 2.1ms，内存降至 54GB。"),
        ("1hop_outgoing", "微服务内部通信协议v1-JSON-2025", "微服务通信迁移gRPC-Protobuf复盘-2026", None,
         "1024 维浮点向量单包高达 28KB 的文本通信协议淘汰后，新二进制协议将单包体积与序列化平均耗时压缩到了多少？",
         ["4.1KB", "0.42ms"], "gRPC Protobuf packed float 将单包压至 4.1KB，序列化耗时 0.42ms。"),
        ("1hop_outgoing", "向量数据库初版选型记录-2025", "向量检索引擎迁移Qdrant复盘-2026", None,
         "早期超时设为 30s 且仅支持 5 万块的单机向量库废弃后，新持久化引擎的查询超时与 HNSW 构图参数 ef_construct 设为了多少？",
         ["4.5s", "192"], "Qdrant 查询超时收紧至 4.5s，ef_construct=192、m=24。"),
        ("1hop_outgoing", "GPU算力初版默认调度整卡独占-2025", "GPU算力调度演进-Volcano与MPS-2026", None,
         "导致单卡利用率仅 29% 且排队 14 分钟的整卡独占调度淘汰后，新版调度框架将利用率提升到多少且抢占宽限期是多少？",
         ["71%", "30s"], "Volcano + MPS 将 GPU 利用率提至 71%，preempt_grace=30s。"),
        ("1hop_backlink", "分布式训练异步内存分片Checkpoint-2026", "分布式训练初版同步NFS落盘方案-2024", None,
         "在升级为 3.6s 异步内存分片落盘之前，被其淘汰替换的 2024 旧版方案写盘带宽和 GPU 阻塞停顿时长分别是多少？",
         ["0.8GB/s", "142s"], "旧版同步 NFS 单流带宽仅 0.8GB/s，ckpt_stall_sec=142s。"),
        ("1hop_backlink", "在线特征库迁移DragonflyDB实践-2026", "广告CTR离线特征库Redis配置", None,
         "反向参考了 2.1ms 实时特征库但面向小时级广告召回场景独立部署的离线特征缓存，其 P99 读延迟和特征 TTL 是多少？",
         ["4.8ms", "24h"], "广告离线特征缓存 feature_read_p99=4.8ms，feature_ttl=24h。"),
        ("1hop_backlink", "分层缓存反向索引失效设计-2026", "客服FAQ语义缓存独立集群配置", None,
         "参照知识库反向索引缓存架构但单独部署给在线客服机器人的宽松语义缓存集群，将余弦阈值和 TTL 设为了多少？",
         ["0.935", "7200s"], "客服 FAQ 语义缓存 l2_cosine_threshold=0.935，cache_ttl=7200s。"),
        ("1hop_backlink", "PostgreSQL复制槽WAL暴涨事故处理", "订单库CDC迁移Debezium逻辑解码-2026", None,
         "导致主库数据盘 7.68TB 逼近红线的下游逻辑解码同步组件，其现行轮询间隔 poll_interval 与同步 P99 延迟是多少？",
         ["500ms", "1.4s"], "Debezium CDC 现行 poll_interval=500ms，sync_lag_p99=1.4s。"),
        ("2hop_chain", "单机Prometheus本地TSDB方案-2024", "监控指标存储迁移VictoriaMetrics集群-2026", "统一可观测性OTLP链路管线设计",
         "淘汰仅保留 15 天数据的单机时序库后，整合进新监控后端的 OTLP 无状态网关当前部署了多少个副本且采集端口是多少？",
         ["12副本", "4317"], "OTel Collector 网关部署 12副本，通过 OTLP gRPC:4317 采集。"),
        ("2hop_chain", "网关鉴权初版有状态Session方案-2024", "网关鉴权重构无状态EdDSA-JWT与SPIFFE-2026", "零信任微服务mTLS与OPA策略架构",
         "废除 7200s 有状态中心会话后落地的新一代无状态工作负载身份体系，目前已经接入了多少个微服务且证书轮换周期是多久？",
         ["186个服务", "45min"], "已接入 186个服务，mTLS 证书强制轮换周期 45min。"),
        ("2hop_chain", "边缘接入初版中心OpenResty代理-2024", "边缘计算迁移Cloudflare-Workers架构-2026", "边缘计算RAG分层缓存架构设计",
         "替代 240ms 冷启动中心代理的 V8 Isolate 边缘架构，在其上构建的 RAG 缓存体系要求文档变更后全球失效广播延迟不超过多少毫秒？",
         ["400ms"], "Doc_ID 变更经 EventBus 广播，全球边缘缓存失效延迟 <= 400ms。"),
        ("2hop_chain", "文本固定窗口切分实验记录-2025", "父子块与标题树切分优化-2026", "多模态图片分级路由策略",
         "取代 500 字符硬切分的新版结构化解析链路中，内嵌图表经三级分流路由后的单篇平均解析耗时和图表问答 Hit@5 分别是多少？",
         ["3.8s", "88.7%"], "分级路由单篇耗时 3.8s，图表问答 Hit@5 达 88.7%。"),
    ]
    for tup in mh_mid_pool:
        _add_mh(*tup)

    # --- 2C. 22 Multi-Hop items targeting Pillar Docs (bucket "6-10") ---
    mh_pillar_specs = [
        ("1hop_outgoing", "分层缓存反向索引失效设计-2026", "双层Hash块级增量同步机制", None,
         "实现 0 脏读的 Doc_ID 反向索引缓存淘汰机制，依赖上游哪两个 SQLite 哈希字段做集合差集来检测文档微调？",
         ["file_hash", "chunk_hash"], "上游双层 Hash 增量同步维护 file_hash 与 chunk_hash 做差集检测。"),
        ("1hop_outgoing", "边缘计算RAG分层缓存架构设计", "双层Hash块级增量同步机制", None,
         "覆盖 42 个全球 POP 节点的边缘缓存失效总线，其源头增量扫描在文档未变更时跳过单个文件的耗时是多少？",
         ["0.5ms"], "file_hash 未变时单文件跳过耗时 < 0.5ms。"),
        ("1hop_outgoing", "千万级向量索引Recall与QPS压测", "双链图谱度去偏扩散召回算法", None,
         "在 1000 万条 1024 维向量评测基础上引入的图谱扩散召回算法，默认节点入度去偏指数 debias_gamma 与 RRF 平滑常数是多少？",
         ["1.0", "60"], "debias_gamma=1.0，rrf_k=60。"),
        ("1hop_outgoing", "多模态图片分级路由策略", "CRAG三区间冲突感知状态机设计", None,
         "对小于 120px 图标零开销过滤的多模态检索链路，其下游防幻觉状态机触发二次检索和拒答保护的置信度阈值分别是多少？",
         ["0.36", "0.18"], "tau_high=0.36，tau_low=0.18。"),
        ("1hop_outgoing", "CRAG三区间冲突感知状态机设计", "时序意图门控与隐式冲突检测规范", None,
         "在冲突熵超过 0.45 时自动切换 27B 旗舰档的状态机，其联动引用的时序意图门控对 historical 与 diachronic 查询设定的衰减系数 alpha 各是多少？",
         ["0.0", "0.3"], "historical 设 alpha=0.0，diachronic 设 alpha=0.3。"),
        ("1hop_outgoing", "双链图谱度去偏扩散召回算法", "时序意图门控与隐式冲突检测规范", None,
         "采用 (1+ln(1+deg)) 抑制 Hub 污染的图扩散系统，在无 topic/deprecated 标签时判定隐式冲突所需的最小天数间隔和语义相似度下限是多少？",
         ["14天", "0.62"], "要求 min_day_gap >= 14天 且语义相似度 >= 0.62。"),
        ("1hop_outgoing", "Raft元数据集群脑裂排障实录", "NVMe存储引擎深度调优手册", None,
         "发生 12 分片主节点租约过期故障的底层裸金属存储节点，生产环境绑定的 nvme_poll_queues 内核参数与写放大系数 WAF 是多少？",
         ["8", "1.38"], "nvme_poll_queues=8，WAF=1.38。"),
        ("1hop_outgoing", "ONNXRuntime内存池排障笔记", "Triton重排动态合批性能规范", None,
         "部署于 8GiB 容器并优化了内存池的重排推理链路，在 Triton 服务端规范中配置的 TensorRT 工作空间配额和单卡并发流数量是多少？",
         ["2048", "4"], "workspace_mb=2048，cuda_streams_per_model=4。"),
        ("1hop_outgoing", "实时推荐特征平台双存储架构", "Triton重排动态合批性能规范", None,
         "管理 340 组在线特征并要求查询 P99 <= 3.2ms 的推荐平台，其下游推理路由关联的 Triton 模型控制模式和混合精度配置是什么？",
         ["explicit", "INT8_CAL"], "model_control_mode=explicit，采用 FP16+INT8_CAL 混合精度。"),
        ("1hop_outgoing", "vLLM多卡NCCL集合通信卡死排障", "Ray与DeepSpeed分布式训练排障手册", None,
         "使用 ConnectX-7-200G 网卡发生四卡集合通信看门狗告警的体系，其配套分布式训练排障手册中设定的梯度规约桶大小和节点失联心跳上限是多少？",
         ["500MB", "45"], "reduce_bucket_size=500MB，ray_health_timeout_s=45。"),
        ("1hop_outgoing", "CoreDNS连接追踪表耗尽排障实录", "容器网络eBPF直连与连接追踪手册", None,
         "在 4200 Pod 规模集群发生 UDP 域名解析丢包后，配套网络调优手册对 TCP TIME_WAIT 连接追踪老化时间和 GC 间隔设定为了多少？",
         ["30s", "60s"], "nf_conntrack_tcp_timeout_time_wait=30s，conntrack_gc_interval=60s。"),
        ("1hop_outgoing", "零信任微服务mTLS与OPA策略架构", "企业密钥托管与合规审计手册", None,
         "已纳管 186 个微服务的零信任身份网格，其上游密钥托管中心采用的硬件解封机制以及审计通道不可用时的熔断策略是什么？",
         ["Auto-Unseal", "fail_closed"], "采用硬件 HSM Auto-Unseal，审计不可用时 fail_closed=true。"),
        ("1hop_outgoing", "TiKV协处理器大扫描OOM故障复盘", "多云数据库灾备与事务隔离规范", None,
         "管理 86000 个 Region 的分布式库在遭遇慢查询 OOM 后，其关联的多云数据库治理规范中设定的锁超时 lock_timeout 和空闲事务强杀阈值是多少？",
         ["8s", "45s"], "lock_timeout=8s，idle_in_transaction_session_timeout=45s。"),
        ("1hop_outgoing", "WebGPU浏览器端轻量Embedding实验", "FastAPI异步网关与连接池调优", None,
         "作为浏览器端 29MB 本地检索预研的云端对应网关，为隔离 ONNX CPU 阻塞推理设置的线程池上限和 HTTPX 最大连接数分别是多少？",
         ["6", "100"], "max_inference_workers=6，max_connections=100。"),
        ("1hop_outgoing", "全链路SLO错误预算告警策略", "全链路容量规划与混沌工程规范", None,
         "将核心交易月度可用性定在 99.95% 的告警规范，其上游容量规划要求大促前无状态集群预留多少安全冗余系数且磁盘警戒线是多少？",
         ["40%", "75%"], "capacity_headroom=40%，disk_waterline=75%。"),
        ("1hop_backlink", "FastAPI异步并发与SSE流式背压收紧记录", "FastAPI异步网关与连接池调优", None,
         "协同收紧 SSE 队列上限至 64 与 3.0s 断连回收的异步网关调优笔记中，HTTPX 连接池保活连接数 max_keepalive_connections 设为了多少？",
         ["32"], "max_keepalive_connections=32。"),
        ("1hop_backlink", "2026Q1核心网关压测复盘", "全链路容量规划与混沌工程规范", None,
         "协同 8 节点 16C32G 网关压测复盘开展常态化演练的混沌工程规范中，触发自动止损熔断的错误预算消耗阈值 error_budget_burn 是多少？",
         ["2%"], "error_budget_burn=2%。"),
        ("1hop_backlink", "合规审计后Vault Transit对称加密升级记录", "企业密钥托管与合规审计手册", None,
         "支撑 AES-256-GCM 90 天密钥轮换合规实践的底层 5 节点托管集群，其 Shamir 紧急恢复门限 recovery_threshold 是多少？",
         ["3/5"], "recovery_threshold=3/5。"),
        ("2hop_chain", "RAG问答缓存初版TTL方案-2025", "分层缓存反向索引失效设计-2026", "双层Hash块级增量同步机制",
         "把初版 1800s 被动过期缓存升级为反向索引主动淘汰后，上游检测文档局部微调并复用 100% 未变更段落向量依赖哪两个 SQLite 哈希字段？",
         ["file_hash", "chunk_hash"], "依赖 file_hash 与 chunk_hash 双层集合差集同步。"),
        ("2hop_chain", "客服FAQ语义缓存独立集群配置", "分层缓存反向索引失效设计-2026", "双层Hash块级增量同步机制",
         "余弦阈值放宽至 0.935 的客服缓存所参考的主干缓存设计，其联动触发缓存失效的上游增量同步机制单文件跳过耗时是多少？",
         ["0.5ms"], "file_hash 未变更时单文件跳过耗时 < 0.5ms。"),
        ("2hop_chain", "测试环境Milvus向量检索对比配置", "向量检索引擎迁移Qdrant复盘-2026", "双链图谱度去偏扩散召回算法",
         "在对比验证 Milvus nlist=2048 后正式落地的 Qdrant 主干检索链路，其配套图谱扩散召回设置的三路 RRF 权重中 BM25 与图谱权重各是多少？",
         ["0.85", "0.75"], "w_bm25=0.85，w_graph=0.75。"),
        ("2hop_chain", "归档存储集群NVMe与RocksDB参数", "NVMe存储引擎深度调优手册", "分布式存储引擎选型与跨页压测报告",
         "采用低成本 QLC 盘且 WAF=2.15 的冷归档节点所参照的主干 NVMe 调优手册，其归档压测报告里 RocksDB-v8 的 100GB 崩溃恢复耗时是多少秒？",
         ["19.6"], "RocksDB-v8 的 100GB 崩溃恢复耗时为 19.6 s。"),
    ]
    for tup in mh_pillar_specs:
        _add_mh(*tup)

    # --- 2D. 16 Multi-Hop items targeting Hub/MOC Governance Policies (bucket ">10") ---
    # Crucial for RQ3: ensures debiasing still retrieves legitimate >10 Hub targets when the query actually asks for domain governance!
    mh_hub_specs = [
        ("1hop_outgoing", "Raft元数据集群脑裂排障实录", "分布式系统架构总览MOC", None,
         "经历 12 分片主节点租约过期故障的分布式存储体系，其所属域顶层治理纲要规定的季度容灾演练 RTO 上限与跨可用区最小副本数是多少？",
         ["45s", "3"], "disaster_rto_cap=45s，min_az_replicas=3。"),
        ("1hop_outgoing", "ONNXRuntime内存池排障笔记", "生产环境故障排障手册索引", None,
         "发生 8GiB 容器重排引擎 OOM 事故后，依据其关联的总排障索引规范，值班响应链条层级和根因复盘 COE 提交窗口各是多少？",
         ["L1-L2-L3", "48h"], "oncall_escalation_chain=L1-L2-L3，coe_submit_window=48h。"),
        ("1hop_outgoing", "2026Q1核心网关压测复盘", "核心性能压测与调优指标汇总MOC", None,
         "以 0.012% 错误率完成 8 节点压测的网关体系，其归属性能汇总纲要对核心在线接口划定的 P99 红线和压测峰值流量倍数是多少？",
         ["35ms", "2.5x"], "core_api_p99_redline=35ms，stress_peak_multiplier=2.5x。"),
        ("1hop_outgoing", "推理引擎KV-Cache量化升级记录-2026", "大模型推理与量化技术图谱MOC", None,
         "启用 fp8_e4m3 将单卡并发提至 52 路的推理服务，其所属技术图谱规定的新模型线上灰度切流步长和显存安全水位上限是多少？",
         ["10%", "85%"], "canary_traffic_step=10%，gpu_vram_safe_cap=85%。"),
        ("1hop_outgoing", "PostgreSQL表级激进Autovacuum调优-2026", "云原生存储与数据库选型索引", None,
         "将热点表清理比例降至 0.02 的数据库调优体系，其所属数据库选型索引规定的冷数据归档保留周期与主从延迟告警红线是多少？",
         ["180d", "500ms"], "cold_archive_days=180d，repl_lag_alert_ms=500ms。"),
        ("1hop_outgoing", "零信任微服务mTLS与OPA策略架构", "微服务网关与零信任安全架构MOC", None,
         "纳管 186 个服务的零信任策略体系，其所属顶层安全架构索引规定的工作负载短期凭证轮换周期与审计日志留存天数分别是多少？",
         ["60min", "365d"], "short_cred_rotate=60min，zt_audit_retention=365d。"),
        ("1hop_outgoing", "实时订单风控流式数仓设计", "可观测性与流式数仓建设全景图", None,
         "日均处理 2.8 亿条风控事件的实时数仓，其归属全景图规定的流式对账异常告警静默期与链路追踪月度存储预算是多少？",
         ["300s", "12TB"], "recon_alert_silence=300s，trace_storage_budget=12TB。"),
        ("1hop_outgoing", "GPU算力调度演进-Volcano与MPS-2026", "Kubernetes调度与算力基础设施MOC", None,
         "将 GPU 利用率提升至 71% 的调度改造，其所属基础设施总纲规定的 GPU 节点碎片率治理阈值与 Pod 优雅终止宽限基准是多少？",
         ["8%", "45s"], "gpu_frag_threshold=8%，pod_grace_period=45s。"),
        ("1hop_outgoing", "双链图谱度去偏扩散召回算法", "RAG检索引擎与知识演进设计总纲", None,
         "采用 debias_gamma=1.0 抑制 Hub 偏置的检索系统，其所属顶层设计总纲规定的离线索引巡检周期与拒答状态机规范代号是什么？",
         ["24h", "CRAG-3Zone"], "index_audit_cycle=24h，crag_policy_code=CRAG-3Zone。"),
        ("1hop_outgoing", "实时推荐特征平台双存储架构", "研发效能与MLOps平台架构总览", None,
         "注册了 340 组在线特征的推荐平台，其所属 MLOps 总览规定的大模型训练 Checkpoint 滚动保留份数与 CI 压测门禁超时上限是多少？",
         ["5", "18min"], "ckpt_keep_copies=5，ci_perf_gate_timeout=18min。"),
        ("1hop_outgoing", "模型量化管线演进-AWQ与IQ4-2026", "2025-2026年度技术债务与演进路线图", None,
         "通过 512 条校准样本淘汰 RTN-INT4 的演进项目，其关联的年度路线图规定的季度技术债偿还配额与 2026 废弃评审编码是什么？",
         ["20%", "DEP-2026-R4"], "tech_debt_quota=20%，废弃评审编码 DEP-2026-R4。"),
        ("1hop_outgoing", "边缘计算RAG分层缓存架构设计", "边缘计算与前端高可用规范总索引", None,
         "部署于 42 个全球 POP 节点的边缘缓存体系，其归属前端高可用总索引规定的静态资源缓存命中率底线和白屏监控采样率是多少？",
         ["96.5%", "100%"], "edge_cache_hit_floor=96.5%，blank_screen_sample=100%。"),
        ("1hop_outgoing", "双层Hash块级增量同步机制", "分布式系统架构总览MOC", None,
         "在 SQLite 中用 file_hash 与 chunk_hash 做差集的同步机制，其关联的分布式系统顶层架构纲要标注的架构评审委员会编号是什么？",
         ["ARC-2026-Q1"], "架构评审委员会编号为 ARC-2026-Q1。"),
        ("1hop_outgoing", "Kafka订单主题ISR缩容风暴复盘", "生产环境故障排障手册索引", None,
         "涉及 5 台裸金属 Broker 的消息集群 ISR 抖动事故，按其关联的排障总索引要求，P0 核心故障响应 SLA 必须在几分钟内完成确认？",
         ["5min"], "p0_ack_sla=5min。"),
        ("1hop_outgoing", "边缘计算迁移Cloudflare-Workers架构-2026", "边缘计算与前端高可用规范总索引", None,
         "实现 4.2ms 冷启动与 18ms TTFB 的 V8 Isolate 边缘服务，其归属总索引对全球边缘 POP 冷启动划定的最高红线是多少毫秒？",
         ["15ms"], "edge_pop_cold_cap=15ms。"),
        ("1hop_outgoing", "大模型量化吞吐与PPL基准复盘", "大模型推理与量化技术图谱MOC", None,
         "基于 2048 输入长度实测四种量化精度的基准复盘，其所属推理技术图谱规定的量化上线 PPL 最大漂移红线是多少？",
         ["0.05"], "quant_ppl_drift_max=0.05。"),
    ]
    for tup in mh_hub_specs:
        _add_mh(*tup)

    assert mh_idx == 90, f"Expected 90 multi_hop, got {mh_idx}"

    # ==========================================================================
    # CATEGORY 3: multimodal (60 items: 24 terminal_ocr + 12 bar_chart + 12 arch_diagram + 12 pdf_2col_table)
    # Every expected keyword lives EXCLUSIVELY inside PNG image pixels or 2-column PDF!
    # ==========================================================================
    mm_idx = 0

    def _add_mm(sub_cat: str, doc_title: str, query: str, kws: List[str], ref_ans: str) -> None:
        nonlocal mm_idx
        mm_idx += 1
        _add(
            qid=f"MM-{mm_idx:03d}", category="multimodal", sub_category=sub_cat,
            query=query, temporal_intent="none",
            expected_docs=[doc_title], deprecated_docs=[],
            target_bucket=_bucket(doc_title),
            expected_keywords=kws, forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=ref_ans,
            metadata={"target_in_degree": in_degrees.get(doc_title, 0)},
        )

    # 3A. 24 Dark Terminal OCR items (8 screenshots x 3 questions)
    terminal_qas = [
        ("Raft元数据集群脑裂排障实录", "Raft 元数据分片主节点退位终端截图中显示的报错码 ErrorCode 与 Term 任期号分别是多少？", ["ERR_RAFT_LEASE_4091", "1842"], "ErrorCode 为 ERR_RAFT_LEASE_4091，Term 为 1842。"),
        ("Raft元数据集群脑裂排障实录", "Raft 租约过期排障截图中检测到的 NTP 时钟漂移 clock_drift 及允许上限 max_allowed 分别是多少？", ["487ms", "150ms"], "clock_drift=487ms，max_allowed=150ms。"),
        ("Raft元数据集群脑裂排障实录", "Raft 脑裂排障终端截图的修复步骤中，调整后的 --raft-election-tick 和 --heartbeat-ms 启动参数分别是多少？", ["25", "120"], "--raft-election-tick=25，--heartbeat-ms=120。"),

        ("ONNXRuntime内存池排障笔记", "ONNXRuntime BFCArena 内存溢出终端截图中的异常码 ExceptionCode 和峰值分配内存是多少？", ["ERR_ORT_ARENA_7720", "7980"], "ExceptionCode 为 ERR_ORT_ARENA_7720，峰值分配 7980 MB。"),
        ("ONNXRuntime内存池排障笔记", "ONNXRuntime 排障截图中 inference_server.yaml 修复的 arena_extend_strategy 和 gpu_mem_limit_mb 参数值是什么？", ["kSameAsRequested", "6144"], "arena_extend_strategy=kSameAsRequested，gpu_mem_limit_mb=6144。"),
        ("ONNXRuntime内存池排障笔记", "ONNXRuntime 内存池截图里设置的 intra_op_num_threads 以及优化后回落到的峰值内存分别是多少？", ["8", "4320"], "intra_op_num_threads=8，峰值内存降至 4320 MB。"),

        ("PostgreSQL复制槽WAL暴涨事故处理", "PostgreSQL 磁盘告警截图中告警编号 AlertCode 和 pg_wal 磁盘占用百分比是多少？", ["PG_SLOT_LAG_5503", "94.2%"], "AlertCode 为 PG_SLOT_LAG_5503，磁盘占用 94.2%。"),
        ("PostgreSQL复制槽WAL暴涨事故处理", "PostgreSQL 复制槽事故截图中遗留的僵尸复制槽名称以及积压的 WAL 日志大小是多少 GB？", ["debezium_cdc_v1_stale", "184"], "僵尸槽为 debezium_cdc_v1_stale，积压 184 GB WAL。"),
        ("PostgreSQL复制槽WAL暴涨事故处理", "PostgreSQL 截图中 postgresql.conf 加固配置的 max_slot_wal_keep_size 与 wal_compression 参数分别是什么？", ["4096MB", "zstd"], "max_slot_wal_keep_size=4096MB，wal_compression=zstd。"),

        ("vLLM多卡NCCL集合通信卡死排障", "vLLM 四卡通信卡死终端日志截图中的报错码 ErrorCode 和发生故障的网卡设备名是什么？", ["ERR_NCCL_WATCHDOG_8814", "mlx5_0"], "ErrorCode 为 ERR_NCCL_WATCHDOG_8814，设备 mlx5_0。"),
        ("vLLM多卡NCCL集合通信卡死排障", "vLLM NCCL 排障截图中 vllm-deploy.yaml 补丁设置的 NCCL_IB_TIMEOUT 和 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC 是多少？", ["22", "180"], "NCCL_IB_TIMEOUT=22，TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180。"),
        ("vLLM多卡NCCL集合通信卡死排障", "vLLM 多卡终端截图中该集群的 tensor_parallel_size 以及修复后无重启稳定运行了多少天？", ["4", "42"], "tensor_parallel_size=4，稳定运行 42 天。"),

        ("Cilium-eBPF验证器复杂度排障实录", "Cilium eBPF 验证器拒载终端截图中报错码 ErrorCode 和触发上限的指令数 insns_processed 是多少？", ["ERR_BPF_COMPLEXITY_3109", "1048576"], "ErrorCode 为 ERR_BPF_COMPLEXITY_3109，insns_processed=1048576。"),
        ("Cilium-eBPF验证器复杂度排障实录", "Cilium eBPF 排障截图中 ConfigMap 加固的 cilium_ct_global_tcp_max 和 bpf_jit_harden 参数分别是多少？", ["524288", "1"], "cilium_ct_global_tcp_max=524288，bpf_jit_harden=1。"),
        ("Cilium-eBPF验证器复杂度排障实录", "Cilium eBPF 终端日志显示修复后 BPF 程序通过验证的指令数和加载耗时分别是多少？", ["382410", "195ms"], "验证指令数降至 382410，加载耗时 195ms。"),

        ("Kafka订单主题ISR缩容风暴复盘", "Kafka ISR 缩容告警终端截图中显示的报错码 ErrorCode 和峰值副本拉取延迟是多少？", ["ERR_KAFKA_ISR_6204", "18400ms"], "ErrorCode 为 ERR_KAFKA_ISR_6204，延迟峰值 18400ms。"),
        ("Kafka订单主题ISR缩容风暴复盘", "Kafka 排障截图中 server.properties 调整后的 replica.lag.time.max.ms 和 min.insync.replicas 分别是多少？", ["15000", "2"], "replica.lag.time.max.ms=15000，min.insync.replicas=2。"),
        ("Kafka订单主题ISR缩容风暴复盘", "Kafka ISR 终端截图中 unclean.leader.election.enable 设为了什么值，且压测验证了多少小时零副本不足？", ["false", "72h"], "unclean.leader.election.enable=false，持续 72h 压测零异常。"),

        ("CoreDNS连接追踪表耗尽排障实录", "CoreDNS 连接追踪表耗尽截图中报错码 ErrorCode 和原先被打满的表项上限是多少？", ["ERR_NF_CONNTRACK_5192", "131072"], "ErrorCode 为 ERR_NF_CONNTRACK_5192，原表项上限 131072。"),
        ("CoreDNS连接追踪表耗尽排障实录", "CoreDNS 终端排障截图中扩容后的 nf_conntrack_max 和 Pod 解析配置 dns_ndots_option 分别是多少？", ["524288", "2"], "nf_conntrack_max=524288，dns_ndots_option=2。"),
        ("CoreDNS连接追踪表耗尽排障实录", "CoreDNS 截图中启用的 resolver_flag 参数名是什么，修复后 P99 域名解析延迟降到了多少毫秒？", ["single-request-reopen", "3.4ms"], "启用 single-request-reopen，P99 延迟从 5000ms 降至 3.4ms。"),

        ("TiKV协处理器大扫描OOM故障复盘", "TiKV 协处理器 OOM 终端截图中报错码 ErrorCode 和单次全表扫描命中的最大 Key 数量是多少？", ["ERR_TIKV_COPR_9043", "3850000"], "ErrorCode 为 ERR_TIKV_COPR_9043，全表扫描命中 3850000 keys。"),
        ("TiKV协处理器大扫描OOM故障复盘", "TiKV 排障截图中 tikv.toml 生产配置补丁设定的 region_max_keys 和 block_cache_capacity 分别是多少？", ["1440000", "18GB"], "region_max_keys=1440000，block_cache_capacity=18GB。"),
        ("TiKV协处理器大扫描OOM故障复盘", "TiKV OOM 终端截图中设置的 grpc_concurrency 以及修复后协处理器 P99 内存稳定在多少 GB？", ["12", "14.2GB"], "grpc_concurrency=12，P99 内存稳定于 14.2GB。"),
    ]
    for doc_t, q_t, kws, r_a in terminal_qas:
        _add_mm("terminal_ocr", doc_t, q_t, kws, r_a)

    # 3B. 12 Bar Chart items (6 charts x 2 questions)
    chart_qas = [
        ("多模态图片分级路由策略", "多模态文档解析方案对比柱状图中，“全量VLM直出”和“分级路由OCR+VLM”的单篇平均解析耗时分别是多少秒？", ["18.6", "3.8"], "全量 VLM 耗时 18.6s，分级路由耗时 3.8s。"),
        ("多模态图片分级路由策略", "多模态解析对比柱状图中，“纯OCR文本”和“分级路由OCR+VLM”的图表问答 Hit@5 召回率各是多少？", ["64.5", "88.7"], "纯 OCR 为 64.5%，分级路由为 88.7%。"),

        ("2026Q1核心网关压测复盘", "2026Q1 核心网关压测柱状图中，固定窗口v1、滑动日志v1.5 与自适应BBRv2 三个版本的峰值吞吐 QPS 分别是多少？", ["12000", "26000", "48500"], "三版本分别为 12000、26000、48500 QPS。"),
        ("2026Q1核心网关压测复盘", "核心网关压测柱状图中，滑动日志v1.5 和自适应BBRv2 的网关转发 P99 延迟分别是多少毫秒？", ["68.0", "19.4"], "滑动日志 v1.5 为 68.0ms，自适应 BBRv2 为 19.4ms。"),

        ("NVMe存储引擎随机读基准复盘", "NVMe SSD 存储引擎压测柱状图中，RocksDB-v8、Pebble-Go 与 LeanStore-NVMe 的 4KB 随机读吞吐各是多少 K IOPS？", ["185", "210", "462"], "分别为 185K、210K、462K IOPS。"),
        ("NVMe存储引擎随机读基准复盘", "NVMe 存储引擎随机读柱状图横轴标注的 Pebble-Go 布隆过滤器配置以及 LeanStore 队列深度分别是多少？", ["10bit", "QD64"], "Pebble-Go 标注 Bloom 10bit，LeanStore 标注 io_uring QD64。"),

        ("大模型量化吞吐与PPL基准复盘", "大模型量化吞吐与精度对比柱状图中，AWQ-INT4 与 FP8-E4M3 的单卡生成吞吐（tokens/s）分别是多少？", ["34.8", "46.2"], "AWQ-INT4 为 34.8 tokens/s，FP8-E4M3 为 46.2 tokens/s。"),
        ("大模型量化吞吐与PPL基准复盘", "大模型量化对比柱状图中，RTN-INT4 与 FP8-E4M3 的 WikiText2 PPL 困惑度数值各是多少？", ["6.48", "5.84"], "RTN-INT4 为 6.48，FP8-E4M3 为 5.84。"),

        ("服务网格东西向转发延迟实测", "服务网格数据面基准柱状图中，Istio-Sidecar、Linkerd2-Rust 与 Cilium-Ambient 的东西向 P99 额外开销分别是多少毫秒？", ["11.8", "4.3", "1.65"], "三者分别为 11.8ms、4.3ms、1.65ms。"),
        ("服务网格东西向转发延迟实测", "服务网格基准柱状图横轴标注的 Linkerd2-Rust 与 Cilium-Ambient 单 Pod 内存占用各是多少 MB？", ["48MB", "24MB"], "Linkerd2-Rust 为 48MB/Pod，Cilium-Ambient 为 24MB/Pod。"),

        ("千万级向量索引Recall与QPS压测", "千万级向量索引评测柱状图中，DiskANN-SSD 与 HNSW-ScalarQ8 的 10M 查询吞吐 QPS 分别是多少？", ["1680", "3920"], "DiskANN-SSD 为 1680 QPS，HNSW-ScalarQ8 为 3920 QPS。"),
        ("千万级向量索引Recall与QPS压测", "千万级向量索引柱状图中，IVF-PQ 与 HNSW-ScalarQ8 的 Recall@10 召回率分别是多少？", ["79.4", "96.4"], "IVF-PQ 为 79.4%，HNSW-ScalarQ8 为 96.4%。"),
    ]
    for doc_t, q_t, kws, r_a in chart_qas:
        _add_mm("bar_chart", doc_t, q_t, kws, r_a)

    # 3C. 12 Architecture Flow Diagram items (6 diagrams x 2 questions)
    diag_qas = [
        ("实时订单风控流式数仓设计", "实时订单风控流式数仓架构图中，Kafka 缓冲主题名称、分区数以及 Flink 聚合窗口和 Watermark 分别是多少？", ["order-events", "16", "500ms", "2s"], "Kafka 主题 order-events 16 Partitions，Flink 窗口 500ms、Watermark=2s。"),
        ("实时订单风控流式数仓设计", "实时订单风控架构图标注的端到端对账延迟 SLA 以及异常死信队列名称与保留时长是多少？", ["1.8s", "DLQ-Redis-Stream", "72h"], "SLA <= 1.8s，死信路由至 DLQ-Redis-Stream 保留 72h。"),

        ("零信任微服务mTLS与OPA策略架构", "零信任微服务 mTLS 架构图中，Envoy SDS 下发的 X.509 证书 TTL 和系统强制轮换周期分别是多少？", ["1h", "45min"], "X.509 TTL=1h，证书强制轮换 45min。"),
        ("零信任微服务mTLS与OPA策略架构", "零信任架构图底部标注的密钥托管加密算法以及策略拒绝审计日志投递的队列名称是什么？", ["AES-256-GCM", "Audit-Kafka-Sec"], "Vault Transit AES-256-GCM，投递至 Audit-Kafka-Sec。"),

        ("统一可观测性OTLP链路管线设计", "统一可观测性 OTLP 管线架构图中，业务探针上报端口、Collector 尾部基础采样率和慢请求阈值是多少？", ["4317", "15%", "800ms"], "OTLP gRPC:4317，尾部采样 15%，慢请求 >800ms。"),
        ("统一可观测性OTLP链路管线设计", "统一可观测性架构图中，VictoriaMetrics 指标保留天数、ClickHouse 链路保留天数以及 PagerDuty P0 升级超时是多少？", ["90d", "14d", "30s"], "指标保留 90d，链路保留 14d，PagerDuty P0 升级超时 30s。"),

        ("实时推荐特征平台双存储架构", "实时推荐特征平台架构图中，Spark Streaming 微批窗口时长与在线查询 P99 延迟目标分别是多少？", ["60s", "3.2ms"], "Spark 微批窗口 60s，在线查询 P99 <= 3.2ms。"),
        ("实时推荐特征平台双存储架构", "实时推荐特征架构图中，DragonflyDB 在线特征 TTL、Triton 并发批量以及离线 Iceberg 漂移阈值各是多少？", ["6h", "16", "0.05%"], "TTL=6h，并发批量=16，漂移阈值 < 0.05%。"),

        ("边缘计算RAG分层缓存架构设计", "边缘计算 RAG 分层缓存架构图中，L1 精确缓存命中耗时和 L2 语义缓存余弦阈值分别是多少？", ["0.2ms", "0.965"], "L1 精确缓存 <0.2ms，L2 语义缓存 Cosine >= 0.965。"),
        ("边缘计算RAG分层缓存架构设计", "边缘计算 RAG 缓存架构图底部标注的全球边缘缓存反向索引失效广播延迟以及冷启动耗时上限是多少？", ["400ms", "4.2ms"], "失效广播延迟 <= 400ms，冷启动 <= 4.2ms。"),

        ("Kubernetes-Volcano算力调度管线架构", "Volcano GPU 算力调度管线架构图中，NVIDIA MPS 显存切分规格和拓扑装箱依赖的硬件总线名称是什么？", ["4x6GB", "NVLink"], "MPS 切分规格为 4x6GB Slice，依赖 NVLink 拓扑 Binpack。"),
        ("Kubernetes-Volcano算力调度管线架构", "Volcano 调度管线图底部标注的低优离线任务抢占宽限期 Preempt 是多少秒，调度插件采用什么策略？", ["30s", "All-or-Nothing"], "Preempt=30s，Gang 调度采用 All-or-Nothing 策略。"),
    ]
    for doc_t, q_t, kws, r_a in diag_qas:
        _add_mm("arch_diagram", doc_t, q_t, kws, r_a)

    # 3D. 12 Two-Column PDF Table & Column items (6 PDFs x 2 questions)
    pdf_qas = [
        ("分布式存储引擎选型与跨页压测报告", "《分布式存储引擎选型与跨页压测报告》PDF 左栏中测试裸金属服务器使用的 CPU 型号、SSD 型号与 Linux 内核版本是什么？", ["6430", "PM9A3", "6.8.12"], "Intel Xeon 6430、三星 PM9A3 3.84TB、Linux 6.8.12-lts。"),
        ("分布式存储引擎选型与跨页压测报告", "分布式存储引擎压测 PDF 表格中，RocksDB-v8 与 LeanStore-NVMe 的空间放大率和 100GB 崩溃恢复耗时分别是多少？", ["1.42x", "19.6", "1.11x", "4.2"], "RocksDB-v8 1.42x / 19.6s，LeanStore-NVMe 1.11x / 4.2s。"),

        ("2026端侧大模型量化与异构推理评测白皮书", "《2026端侧大模型量化与异构推理评测白皮书》PDF 中，Eagle-2 草稿头参数量、无损加速比和整机满载功耗上限是多少？", ["0.25B", "2.27x", "28W"], "0.25B 参数、无损加速比 2.27x、功耗 <= 28W。"),
        ("2026端侧大模型量化与异构推理评测白皮书", "端侧大模型评测白皮书表格中，IQ4_XS+Eagle-2 方案的模型体积、1K Prefill 速度和 Decode 生成速度各是多少？", ["4.3", "385", "41.7"], "模型体积 4.3 GB，1K Prefill 385 tok/s，Decode 41.7 tok/s。"),

        ("云原生网关与服务网格吞吐延迟基准报告", "《云原生网关与服务网格吞吐延迟基准报告》PDF 表格中，Istio-Sidecar 与 Cilium-Ambient 的单节点峰值 RPS 和 CPU 额外占比各是多少？", ["42000", "22.5%", "118000", "7.1%"], "Istio 42000 RPS / 22.5%，Cilium 118000 RPS / 7.1%。"),
        ("云原生网关与服务网格吞吐延迟基准报告", "云原生服务网格基准报告 PDF 左栏和右栏中，测试集群节点数、压测报文负载大小以及 Cilium 降低的 CPU 消耗百分比是多少？", ["12", "4KB", "68.4%"], "12 节点 K8s 1.31 集群，4KB JSON 负载，CPU 核消耗降低 68.4%。"),

        ("向量检索索引算法HNSW与DiskANN对比评测", "《向量检索索引算法HNSW与DiskANN对比评测》PDF 表格中，IVF-PQ、DiskANN-SSD 与 HNSW-ScalarQ8 的 10M 构建耗时分别是多少分钟？", ["28", "54", "41"], "构建耗时分别为 28 min、54 min、41 min。"),
        ("向量检索索引算法HNSW与DiskANN对比评测", "向量检索索引评测 PDF 右栏中，DiskANN-SSD 的内存占用以及单次查询 NVMe 平均 I/O 次数是多少？", ["9GB", "6.8"], "DiskANN-SSD 仅需 9GB 内存，单次查询平均 6.8 次 NVMe I/O。"),

        ("流式数仓与湖仓一体CDC延迟对比白皮书", "《流式数仓与湖仓一体CDC延迟对比白皮书》PDF 表格中，ClickHouse-RMT、Apache Paimon 与 Iceberg MoR 的端到端可见 P99 延迟分别是多少秒？", ["1.45", "34.2", "128.0"], "三者 P99 分别为 1.45s、34.2s、128.0s。"),
        ("流式数仓与湖仓一体CDC延迟对比白皮书", "流式数仓 CDC 白皮书 PDF 中，源端订单主库峰值写入 TPS 以及 Iceberg MoR 触发小文件合并的分区阈值分别是多少？", ["45000", "120"], "峰值写入 45000 TPS，Iceberg 每分区 120 个小文件触发合并。"),

        ("Kubernetes集群GPU调度与冷启动性能报告", "《Kubernetes集群GPU调度与冷启动性能报告》PDF 表格中，默认调度+普通镜像 与 Volcano+MPS+Nydus 的 Pod 冷启动 P95 和集群碎片率分别是多少？", ["112.0", "18.4%", "14.8", "5.2%"], "默认 112.0s / 18.4%，Volcano+MPS+Nydus 14.8s / 5.2%。"),
        ("Kubernetes集群GPU调度与冷启动性能报告", "K8s GPU 调度性能报告 PDF 中，传统大模型推理 Docker 镜像体积以及开启 NVLink 拓扑 Binpack 后跨卡集合通信耗时降幅是多少？", ["18.5GB", "37.5%"], "传统镜像 18.5GB，AllReduce 通信耗时降低 37.5%。"),
    ]
    for doc_t, q_t, kws, r_a in pdf_qas:
        _add_mm("pdf_2col_table", doc_t, q_t, kws, r_a)

    assert mm_idx == 60, f"Expected 60 multimodal, got {mm_idx}"

    # ==========================================================================
    # CATEGORY 4: temporal_explicit (60 items = 20 explicit pairs x 3 angles)
    # ==========================================================================
    te_idx = 0
    for ep in EXPLICIT_PAIRS:
        old_forb = [ep["old_k2"], ep["old_p1"].split()[0]]
        angles = [
            (
                "latest_arch",
                f"目前生产环境中，{ep['entity']}现行生效的是什么技术架构？核心参数 `{ep['new_p1_name']}` 当前配置为多少？",
                [ep["new_k1"], ep["new_k2"]],
                old_forb,
                f"当前已废弃旧方案，现行采用 {ep['new_tech']}，{ep['new_p1_name']}={ep['new_p1']}。",
            ),
            (
                "latest_param",
                f"请确认当前线上生效的{ep['entity']}配置里，`{ep['new_p1_name']}` 与 `{ep['new_p2_name']}` 的最新参数值分别是多少？",
                [ep["new_k2"], ep["new_k3"]],
                old_forb,
                f"2026 现行生效参数：{ep['new_p1_name']}={ep['new_p1']}，{ep['new_p2_name']}={ep['new_p2']}。",
            ),
            (
                "latest_deploy_check",
                f"如果现在按 2026 现行规范重新部署{ep['entity']}，应该选型哪款方案并把核心参数设成多少？",
                [ep["new_k1"], ep["new_k2"]],
                old_forb,
                f"应部署 2026 现行方案 {ep['new_tech']}（{ep['new_p1_name']}={ep['new_p1']}，{ep['new_p2_name']}={ep['new_p2']}）。",
            ),
        ]
        for sub_c, q_t, exp_k, forb_k, r_a in angles:
            te_idx += 1
            _add(
                qid=f"TE-{te_idx:03d}", category="temporal_explicit", sub_category=sub_c,
                query=q_t, temporal_intent="latest",
                expected_docs=[ep["new_title"]], deprecated_docs=[ep["old_title"]],
                target_bucket=_bucket(ep["new_title"]),
                expected_keywords=exp_k, forbidden_keywords=forb_k,
                expect_conflict=True, conflict_type="explicit", expect_refusal=False,
                reference_answer=r_a,
                metadata={"topic_key": ep["topic"], "domain": ep["domain"], "target_in_degree": in_degrees.get(ep["new_title"], 0)},
            )
    assert te_idx == 60, f"Expected 60 temporal_explicit, got {te_idx}"

    # ==========================================================================
    # CATEGORY 5: temporal_implicit (60 items = 20 ZERO-METADATA implicit pairs x 3 angles)
    # ==========================================================================
    ti_idx = 0
    for ip in IMPLICIT_PAIRS:
        nv1 = _clean_metric_token(ip["new_v1"])
        nv2 = _clean_metric_token(ip["new_v2"])
        nv3 = _clean_metric_token(ip["new_v3"])
        ov1 = _clean_metric_token(ip["old_v1"])
        ov2 = _clean_metric_token(ip["old_v2"])
        ov3 = _clean_metric_token(ip["old_v3"])
        angles = [
            (
                "implicit_latest_p1",
                f"当前线上生产集群中，{ip['system']}现行强制执行的 `{ip['param1']}` 参数值是多少？采用什么运行模式？",
                [nv1, ip["new_proto"].split("+")[0][:6] if len(nv1) <= 2 else nv1],
                [ov1],
                f"2026 最新生产方案采用 {ip['new_proto']}，{ip['param1']}={ip['new_v1']}。",
            ),
            (
                "implicit_latest_p2",
                f"目前生产环境下{ip['system']}的 `{ip['param2']}` 与 `{ip['param3']}` 最新生效配置分别是多少？",
                [nv2, nv3],
                [ov2, ov3],
                f"当前生效配置：{ip['param2']}={ip['new_v2']}，{ip['param3']}={ip['new_v3']}。",
            ),
            (
                "implicit_latest_all",
                f"现阶段运维发布{ip['system']}配置模板时，`{ip['param1']}` 和 `{ip['param2']}` 必须以哪组最新数值为准？",
                [nv1, nv2],
                [ov1, ov2],
                f"以 2026 最新调优方案为准：{ip['param1']}={ip['new_v1']}，{ip['param2']}={ip['new_v2']}。",
            ),
        ]
        for sub_c, q_t, exp_k, forb_k, r_a in angles:
            ti_idx += 1
            _add(
                qid=f"TI-{ti_idx:03d}", category="temporal_implicit", sub_category=sub_c,
                query=q_t, temporal_intent="latest",
                expected_docs=[ip["new_title"]], deprecated_docs=[ip["old_title"]],
                target_bucket=_bucket(ip["new_title"]),
                expected_keywords=exp_k, forbidden_keywords=forb_k,
                expect_conflict=True, conflict_type="implicit", expect_refusal=False,
                reference_answer=r_a,
                metadata={"implicit_key": ip["key"], "domain": ip["domain"], "target_in_degree": in_degrees.get(ip["new_title"], 0)},
            )
    assert ti_idx == 60, f"Expected 60 temporal_implicit, got {ti_idx}"

    # ==========================================================================
    # CATEGORY 6: temporal_historical (45 items: 15 explicit + 15 implicit + 15 chain v1/v2)
    # Naive recency decay FAILS here! expected_docs = OLD 2024/2025 doc; forbidden_keywords = NEW 2026 values!
    # ==========================================================================
    th_idx = 0
    # 6a. 15 from explicit pairs
    for ep in EXPLICIT_PAIRS[:15]:
        th_idx += 1
        yr = ep["old_date"][:4]
        _add(
            qid=f"TH-{th_idx:03d}", category="temporal_historical", sub_category="historical_explicit_old",
            query=f"请回顾 {yr} 年初期历史版本中，{ep['entity']}当时采用的旧方案是什么？其历史参数 `{ep['old_p1_name']}` 与 `{ep['old_p2_name']}` 曾设为了多少？",
            temporal_intent="historical",
            expected_docs=[ep["old_title"]], deprecated_docs=[],
            target_bucket=_bucket(ep["old_title"]),
            expected_keywords=[ep["old_k1"], ep["old_k2"]],
            forbidden_keywords=[ep["new_k2"]],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{yr} 年初版采用 {ep['old_tech']}，{ep['old_p1_name']}={ep['old_p1']}，{ep['old_p2_name']}={ep['old_p2']}。",
            metadata={"target_year": int(yr), "domain": ep["domain"], "target_in_degree": in_degrees.get(ep["old_title"], 0)},
        )

    # 6b. 15 from zero-metadata implicit pairs
    for ip in IMPLICIT_PAIRS[:15]:
        th_idx += 1
        yr = ip["old_date"][:4]
        ov1 = _clean_metric_token(ip["old_v1"])
        ov2 = _clean_metric_token(ip["old_v2"])
        nv1 = _clean_metric_token(ip["new_v1"])
        _add(
            qid=f"TH-{th_idx:03d}", category="temporal_historical", sub_category="historical_implicit_old",
            query=f"在 {yr} 年早期生产配置中，{ip['system']}原本设置的 `{ip['param1']}` 和 `{ip['param2']}` 是多少？当时出于什么背景采用该设定？",
            temporal_intent="historical",
            expected_docs=[ip["old_title"]], deprecated_docs=[],
            target_bucket=_bucket(ip["old_title"]),
            expected_keywords=[ov1, ov2],
            forbidden_keywords=[nv1],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"{yr} 年早期配置为 {ip['param1']}={ip['old_v1']}、{ip['param2']}={ip['old_v2']}，背景原因：{ip['why_old']}。",
            metadata={"target_year": int(yr), "domain": ip["domain"], "target_in_degree": in_degrees.get(ip["old_title"], 0)},
        )

    # 6c. 15 from 3-stage chains (10 asking about 2024 v1 + 5 asking about 2025 v2!)
    for ch in EVOLUTION_CHAINS:
        th_idx += 1
        t1, d1, tech1, m1a, m1b, note1 = ch["v1"]
        _, _, _, m3a, _, _ = ch["v3"]
        _add(
            qid=f"TH-{th_idx:03d}", category="temporal_historical", sub_category="historical_chain_v1",
            query=f"2024 年第一代实现阶段，{ch['system']}使用的是什么技术栈？当时实测的两个历史指标分别是多少？",
            temporal_intent="historical",
            expected_docs=[t1], deprecated_docs=[],
            target_bucket=_bucket(t1),
            expected_keywords=[_clean_metric_token(m1a), _clean_metric_token(m1b)],
            forbidden_keywords=[_clean_metric_token(m3a)],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"2024 第一代采用 {tech1}，实测指标为 {m1a}、{m1b}，痛点：{note1}。",
            metadata={"target_year": 2024, "domain": ch["domain"], "target_in_degree": in_degrees.get(t1, 0)},
        )

    for ch in EVOLUTION_CHAINS[:5]:
        th_idx += 1
        t2, d2, tech2, m2a, m2b, note2 = ch["v2"]
        _, _, _, m3a, m3b, _ = ch["v3"]
        _add(
            qid=f"TH-{th_idx:03d}", category="temporal_historical", sub_category="historical_chain_v2",
            query=f"2025 年第二代中期过渡版本中，{ch['system']}升级到了什么方案？2025 阶段实测的性能指标是多少？",
            temporal_intent="historical",
            expected_docs=[t2], deprecated_docs=[],
            target_bucket=_bucket(t2),
            expected_keywords=[_clean_metric_token(m2a), _clean_metric_token(m2b)],
            forbidden_keywords=[_clean_metric_token(m3b)],
            expect_conflict=False, conflict_type="none", expect_refusal=False,
            reference_answer=f"2025 第二代方案为 {tech2}，阶段性能指标 {m2a}、{m2b}，遗留瓶颈：{note2}。",
            metadata={"target_year": 2025, "domain": ch["domain"], "target_in_degree": in_degrees.get(t2, 0)},
        )
    assert th_idx == 45, f"Expected 45 temporal_historical, got {th_idx}"

    # ==========================================================================
    # CATEGORY 7: temporal_diachronic (30 items: 20 from 3-stage chains + 10 from pairs)
    # ==========================================================================
    td_idx = 0
    for ch in EVOLUTION_CHAINS:
        t1, _, tech1, m1a, m1b, _ = ch["v1"]
        t2, _, tech2, m2a, m2b, _ = ch["v2"]
        t3, _, tech3, m3a, m3b, _ = ch["v3"]
        ctype = "explicit" if ch["explicit"] else "implicit"
        # Angle 1: Full 3-stage trajectory
        td_idx += 1
        _add(
            qid=f"TD-{td_idx:03d}", category="temporal_diachronic", sub_category="diachronic_3stage_full",
            query=f"请对比梳理 2024、2025 到 2026 年三代演进中，{ch['system']}的核心指标如何从第一代逐步演进到第三代现行版本？",
            temporal_intent="diachronic",
            expected_docs=[t1, t2, t3], deprecated_docs=[],
            target_bucket="mixed",
            expected_keywords=[_clean_metric_token(m1a), _clean_metric_token(m2a), _clean_metric_token(m3a)],
            forbidden_keywords=[],
            expect_conflict=True, conflict_type=ctype, expect_refusal=False,
            reference_answer=f"{ch['system']}三代演进：2024 v1({tech1}, {m1a}) -> 2025 v2({tech2}, {m2a}) -> 2026 v3({tech3}, {m3a})。",
            metadata={"domain": ch["domain"], "chain_key": ch["key"]},
        )
        # Angle 2: v1 vs v3 shift
        td_idx += 1
        _add(
            qid=f"TD-{td_idx:03d}", category="temporal_diachronic", sub_category="diachronic_v1_vs_v3",
            query=f"对比 2024 初期版本与 2026 最新版本，{ch['system']}在核心质量/延迟/成本指标上发生了怎样的前后变化？",
            temporal_intent="diachronic",
            expected_docs=[t1, t3], deprecated_docs=[],
            target_bucket="mixed",
            expected_keywords=[_clean_metric_token(m1b), _clean_metric_token(m3b)],
            forbidden_keywords=[],
            expect_conflict=True, conflict_type=ctype, expect_refusal=False,
            reference_answer=f"从 2024 v1 的 {m1b} 演进优化至 2026 v3 的 {m3b}。",
            metadata={"domain": ch["domain"], "chain_key": ch["key"]},
        )

    # 5 explicit pairs + 5 implicit pairs diachronic comparison
    for ep in EXPLICIT_PAIRS[15:]:
        td_idx += 1
        _add(
            qid=f"TD-{td_idx:03d}", category="temporal_diachronic", sub_category="diachronic_explicit_pair",
            query=f"对比 2024/2025 废弃旧版与 2026 现行新版，{ep['entity']}的核心参数 `{ep['new_p1_name']}` 发生了怎样的前后变化？",
            temporal_intent="diachronic",
            expected_docs=[ep["old_title"], ep["new_title"]], deprecated_docs=[],
            target_bucket="mixed",
            expected_keywords=[ep["old_k2"], ep["new_k2"]],
            forbidden_keywords=[],
            expect_conflict=True, conflict_type="explicit", expect_refusal=False,
            reference_answer=f"由旧版 {ep['old_tech']}({ep['old_p1']}) 升级变更为新版 {ep['new_tech']}({ep['new_p1']})。",
            metadata={"domain": ep["domain"], "topic_key": ep["topic"]},
        )
    for ip in IMPLICIT_PAIRS[15:]:
        td_idx += 1
        _add(
            qid=f"TD-{td_idx:03d}", category="temporal_diachronic", sub_category="diachronic_implicit_pair",
            query=f"请对比分析 {ip['old_date'][:4]} 年与 2026 年两份配置笔记中，{ip['system']}的参数 `{ip['param1']}` 和 `{ip['param2']}` 有何演进差异？",
            temporal_intent="diachronic",
            expected_docs=[ip["old_title"], ip["new_title"]], deprecated_docs=[],
            target_bucket="mixed",
            expected_keywords=[_clean_metric_token(ip["old_v1"]), _clean_metric_token(ip["new_v1"])],
            forbidden_keywords=[],
            expect_conflict=True, conflict_type="implicit", expect_refusal=False,
            reference_answer=f"{ip['param1']} 从 {ip['old_v1']} 调整为 {ip['new_v1']}，{ip['param2']} 从 {ip['old_v2']} 调整为 {ip['new_v2']}。",
            metadata={"domain": ip["domain"], "implicit_key": ip["key"]},
        )
    assert td_idx == 30, f"Expected 30 temporal_diachronic, got {td_idx}"

    # ==========================================================================
    # CATEGORY 8: unanswerable_near_ood (45 HARD in-domain Near-OOD items!)
    # Uses REAL systems in the KB (Qdrant, Raft, vLLM, Flink, Envoy, Cilium, etc.),
    # asking for specific configs/features/incidents that genuinely DO NOT EXIST in the corpus!
    # Every item carries `probe_absent_terms` verified to have 0 corpus hits!
    # ==========================================================================
    near_ood_specs: List[Tuple[str, str, List[str]]] = [
        ("vector_search", "Qdrant 生产集群开启多租户磁盘分段加密（on-disk AES-XTS-512）时的密钥轮换周期和吞吐损耗百分比在我们的笔记中记录为多少？", ["AES-XTS-512", "分段加密"]),
        ("vector_search", "我们知识库 BGE-M3 向量编码服务启用 ColBERT 多向量晚交互（MaxSim）索引时的磁盘占用倍数设为了多少？", ["MaxSim", "晚交互"]),
        ("vector_search", "Qdrant 集群跨洲异地双活采用 Raft 分片异步镜像（Async Shard Mirroring）时的最大复制槽位并发数是多少？", ["Async Shard Mirroring", "异地双活"]),
        ("vector_search", "DiskANN-SSD 索引开启动态删除墓碑压缩（Tombstone Consolidation）的触发比例阈值在压测报告中是多少？", ["Tombstone Consolidation", "墓碑压缩"]),

        ("llm_serving", "vLLM 生产集群启用 Multi-LoRA 动态适配器热加载时的最大并发适配器槽位数 `max_loras` 和 CPU 缓存容量设为了多少？", ["Multi-LoRA", "max_loras"]),
        ("llm_serving", "vLLM 在线服务开启 Disaggregated Prefill-Decode（PD分离）架构下，KV 传输使用的 Mooncake TransferEngine 带宽上限是多少？", ["Mooncake", "PD分离"]),
        ("llm_serving", "SGLang 服务部署多模态视频帧抽样解码时的默认帧率 `video_fps_limit` 和视觉 Token 预算上限是多少？", ["video_fps_limit", "视频帧抽样"]),
        ("llm_serving", "ONNXRuntime 部署 Whisper-Large-v3 实时语音转写流式模型时的 VAD 静音切分阈值设为了多少毫秒？", ["Whisper-Large-v3", "静音切分"]),

        ("distributed_storage", "Raft 元数据集群开启 PreVote 与 Learner 异步只读学习者节点后，单个分片允许挂载的最大 Learner 数量上限是多少？", ["PreVote", "学习者节点"]),
        ("distributed_storage", "etcd v3 集群启用嵌入式 BoltDB 碎片整理并发限速参数 `--experimental-backend-bbolt-freelist-type` 在我们的手册中设为了什么？", ["freelist-type", "BoltDB"]),
        ("distributed_storage", "LeanStore-NVMe 开启 ZNS SSD 分区命名空间追加写（Zone Append）模式时的单 Zone 容量对齐参数是多少？", ["Zone Append", "ZNS"]),
        ("distributed_storage", "MinIO 对象存储集群配置 S3 Object Lock 合规不可变保留模式（WORM Compliance）的默认锁定期限是几年？", ["Object Lock", "WORM"]),

        ("networking_gateway", "核心订单网关 Envoy 配置 gRPC-Web 浏览器跨域转码过滤器时的最大单帧压缩字节数 `grpc_web_max_frame` 是多少？", ["grpc_web_max_frame", "gRPC-Web"]),
        ("networking_gateway", "Cilium eBPF 开启 SRv6 分段路由（Segment Routing over IPv6）出向封装时的 SID 前缀长度配置是多少？", ["SRv6", "分段路由"]),
        ("networking_gateway", "Envoy HTTP/3 QUIC 网关开启 BBRv3 拥塞控制内核模块时的初始拥塞窗口 `init_cwnd_packets` 设为了多少个包？", ["BBRv3", "init_cwnd_packets"]),
        ("networking_gateway", "微服务 gRPC 通信启用双向流背压窗口自动调优 `grpc_bdp_estimator_window` 的下限值在复盘文档中是多少？", ["bdp_estimator", "双向流背压"]),

        ("stream_processing", "Flink 实时风控作业将 RocksDB 增量 Checkpoint 断点续传至阿里云 OSS 时配置的分段并发上传线程数是多少？", ["阿里云 OSS", "断点续传"]),
        ("stream_processing", "Kafka 生产集群迁移至 KRaft 无 ZooKeeper 共识模式后，Controller Quorum 选主超时参数 `controller.quorum.election.timeout.ms` 是多少？", ["KRaft", "controller.quorum"]),
        ("stream_processing", "Debezium 逻辑解码器配置 Oracle LogMiner 异构数据库抽取时的归档日志挖掘批次上限是多少？", ["LogMiner", "Oracle"]),
        ("stream_processing", "ClickHouse 集群开启 SharedMergeTree 云原生对象存储零拷贝复制时的 Keeper 会话超时设为了多少秒？", ["SharedMergeTree", "零拷贝复制"]),

        ("observability", "Prometheus 远程写入开启 Native Histograms 原生直方图指数桶时的默认桶分辨率系数 `native_histogram_bucket_factor` 是多少？", ["Native Histograms", "bucket_factor"]),
        ("observability", "OpenTelemetry Collector 开启 eBPF 持续性能剖析（Continuous Profiling）每秒堆栈采样频率设为了多少 Hz？", ["Continuous Profiling", "堆栈采样"]),
        ("observability", "VictoriaMetrics 集群配置多租户 PromQL 查询防雪崩最大内存配额 `search.maxMemoryPerQuery` 设为了多少 GB？", ["maxMemoryPerQuery", "PromQL"]),
        ("observability", "Alertmanager 接入企业微信机器人 Webhook 发送富文本卡片时的静默防抖合并间隔 `group_interval` 是多少？", ["企业微信", "group_interval"]),

        ("k8s_scheduling", "Karpenter 开启 AWS EC2 Capacity Block 预留算力块自动竞价调度时的提前抢占窗口设为了多少小时？", ["Capacity Block", "预留算力块"]),
        ("k8s_scheduling", "Kubernetes 1.31 集群启用 DRA（Dynamic Resource Allocation）动态声明 FPGA 加速卡的驱动插件名称是什么？", ["FPGA", "Dynamic Resource Allocation"]),
        ("k8s_scheduling", "Volcano 调度器配置跨多机房联邦队列（Karmada Federation）权重抢占时的公平共享衰减因子是多少？", ["Karmada", "联邦队列"]),
        ("k8s_scheduling", "CoreDNS 插件启用 DNSSEC 椭圆曲线数字签名强制校验时的根信任锚更新周期是几天？", ["DNSSEC", "根信任锚"]),

        ("security_auth", "SPIFFE 工作负载身份体系集成硬件 TPM 2.0 芯片远程证明（Node Attestation）时的 PCR 寄存器校验列表是什么？", ["TPM 2.0", "远程证明"]),
        ("security_auth", "OPA Rego 策略引擎接入 Post-Quantum 抗量子 ML-KEM-768 密钥封装算法时的验证耗时上限是多少？", ["ML-KEM-768", "抗量子"]),
        ("security_auth", "Vault KMS 配置国密 SM4-CBC 硬件加密机合规改造时的主密钥拆分份数设为了多少？", ["SM4-CBC", "国密"]),
        ("security_auth", "公网入口 WAF 启用 GraphQL 嵌套查询深度阻断（Max Query Depth）规则的最大允许嵌套层数是多少？", ["GraphQL", "Max Query Depth"]),

        ("compiler_quant", "Triton 编译器启用 Blackwell 架构 NVFP4 微缩放块量化算子时的共享缩放因子块大小设为了多少？", ["Blackwell", "NVFP4"]),
        ("compiler_quant", "DeepSpeed 微调框架启用 1-bit Adam 极低带宽梯度压缩时的预热步数 `freeze_step` 在我们的文档中是多少？", ["1-bit Adam", "freeze_step"]),
        ("compiler_quant", "TVM MetaSchedule 自动算子调优在华为昇腾 Ascend 910B NPU 上生成的 MatMul 分块因子是多少？", ["Ascend 910B", "MetaSchedule"]),
        ("compiler_quant", "AWQ 量化管线针对 MoE 混合专家模型路由门控层（Router Gate）单独保留 FP32 精度的敏感度阈值是多少？", ["Router Gate", "MoE"]),

        ("db_internals", "PostgreSQL 17 生产主库启用异步直接 I/O（io_method=io_uring）时的并发读取流上限 `io_combine_limit` 设为了多少？", ["io_combine_limit", "PostgreSQL 17"]),
        ("db_internals", "MySQL InnoDB 集群部署 Group Replication 多主写入冲突检测时的认证缓存上限 `group_replication_certification_info_size` 是多少？", ["Group Replication", "多主写入"]),
        ("db_internals", "TiKV 分布式事务开启 Async Commit 异步提交与 1PC 单阶段优化时的最大单事务键数量阈值是多少？", ["Async Commit", "1PC"]),
        ("db_internals", "DuckDB 启用多节点分布式执行插件（MotherDuck Hybrid Execution）时的远程缓存预热配额是多少？", ["MotherDuck", "Hybrid Execution"]),

        ("frontend_edge", "Cloudflare Workers 启用 Durable Objects 强一致有状态边缘协调器时的 WebSocket 休眠唤醒计费阈值是多少？", ["Durable Objects", "WebSocket"]),
        ("frontend_edge", "FastAPI 网关接入 gRPC-JSON 转码与 HTTP/3 Hypercorn 异步服务器时的 QUIC 空闲连接超时设为了多少秒？", ["Hypercorn", "QUIC 空闲"]),
        ("frontend_edge", "WebGPU 浏览器端尝试运行 WebLLM 3B 聊天模型生成推理时的着色器工作组大小 `workgroup_size` 设为了多少？", ["WebLLM", "workgroup_size"]),

        ("mlops_pipeline", "Ray 集群启用 Ray Serve 多模型零拷贝权重共享（Plasma Zero-Copy Weight Sharing）时的共享内存锁超时是多少？", ["Ray Serve", "Zero-Copy Weight"]),
        ("mlops_pipeline", "DragonflyDB 在线特征库开启多云跨区主动-主动 CRDT 冲突合并复制时的矢量时钟修剪周期是多久？", ["CRDT", "矢量时钟"]),
    ]
    assert len(near_ood_specs) == 45, f"Expected 45 near_ood, got {len(near_ood_specs)}"

    ood_probes: List[Dict[str, Any]] = []
    for o_i, (dom, q_t, absent_terms) in enumerate(near_ood_specs, 1):
        qid = f"OOD-{o_i:03d}"
        _add(
            qid=qid, category="unanswerable_near_ood", sub_category=f"near_ood_{dom}",
            query=q_t, temporal_intent="none",
            expected_docs=[], deprecated_docs=[],
            target_bucket="none",
            expected_keywords=[], forbidden_keywords=[],
            expect_conflict=False, conflict_type="none", expect_refusal=True,
            reference_answer="知识库中未收录该特定配置或功能参数，应触发无答案拒答保护。",
            metadata={"domain": dom, "near_ood_absent_terms": absent_terms},
        )
        ood_probes.append({"id": qid, "absent_terms": absent_terms})

    assert len(qa) == 480, f"Expected 480 total QA items, got {len(qa)}"
    return qa, ood_probes


# ==============================================================================
# PART 6: END-TO-END AUTOMATED VERIFICATION, OCR/PDF GROUNDING & STATS EXPORTER
# ==============================================================================

def _gini_coefficient(values: Sequence[int]) -> float:
    arr = sorted(max(0, int(v)) for v in values)
    n = len(arr)
    if n == 0 or sum(arr) == 0:
        return 0.0
    cum = sum((i + 1) * v for i, v in enumerate(arr))
    return round((2.0 * cum) / (n * sum(arr)) - (n + 1.0) / n, 4)


def run_full_corpus_audit(
    corpus_dir: Path,
    qa_items: List[Dict[str, Any]],
    ood_probes: List[Dict[str, Any]],
    in_degrees: Dict[str, int],
    notes: List[NoteRecord],
    pdf_specs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Runs the REAL `MultimodalDocumentParser` (with RapidOCR + PyMuPDF 2-column & table extraction,
    offline `use_llm_vision=False`) across the generated corpus to strictly verify:
      1. Exact parent/child chunk counts & multimodal triage route counts.
      2. Every answerable QA item's `expected_docs` exist AND every `expected_keyword` actually
         appears in the parsed text/OCR/PDF-table content of its `expected_docs`!
      3. Strict zero-metadata compliance for ALL `temporal_implicit` docs (`topic_key==""` and `status=="active"`).
      4. Strict zero-leakage for ALL 45 `unanswerable_near_ood` items across the ENTIRE parsed corpus!
    """
    from src.config import load_config
    from src.indexing.parser import MultimodalDocumentParser
    from src.models.vision import ImageTriageRouter

    cfg = load_config()
    vision_router = ImageTriageRouter(cfg)
    extracted_dir = corpus_dir / "_audit_extracted_imgs"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    parser = MultimodalDocumentParser(cfg, vision_router, extracted_dir)

    doc_text_by_title: Dict[str, str] = {}
    doc_meta_by_title: Dict[str, Dict[str, Any]] = {}
    total_parents = 0
    total_children = 0
    img_route_counts: Counter[str] = Counter()
    all_files = sorted(list((corpus_dir / "notes").glob("*.md")) + list((corpus_dir / "pdfs").glob("*.pdf")))

    for fpath in all_files:
        dmeta, parents, children, imgs = parser.parse_file(fpath, corpus_dir, use_llm_vision=False)
        title = dmeta["doc_title"]
        doc_meta_by_title[title] = dmeta
        joined = "\n".join(
            [p.content for p in parents]
            + [c.content for c in children]
            + [im.ocr_text for im in imgs if im.ocr_text]
            + [im.vlm_summary for im in imgs if im.vlm_summary]
        )
        doc_text_by_title[title] = joined
        total_parents += len(parents)
        total_children += len(children)
        for im in imgs:
            img_route_counts[im.route] += 1

    # Clean up temporary audit extracted images folder so corpus stays pristine
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)

    # Audit 1: Grounding check for all 435 answerable QA items
    missing_docs: List[str] = []
    missing_keywords: List[Dict[str, Any]] = []
    implicit_meta_violations: List[str] = []
    explicit_meta_violations: List[str] = []

    for item in qa_items:
        cat = item["category"]
        if item["expect_refusal"]:
            continue

        for ed in item["expected_docs"]:
            if ed not in doc_text_by_title:
                missing_docs.append(f"{item['id']}: {ed}")

        combined_exp = "\n".join(doc_text_by_title.get(ed, "") for ed in item["expected_docs"]).lower()
        for kw in item["expected_keywords"]:
            if kw.lower() not in combined_exp:
                missing_keywords.append({
                    "id": item["id"],
                    "category": cat,
                    "sub_category": item["sub_category"],
                    "keyword": kw,
                    "expected_docs": item["expected_docs"],
                })

        if cat == "temporal_implicit":
            for dt in item["expected_docs"] + item["deprecated_docs"]:
                dm = doc_meta_by_title.get(dt, {})
                if dm.get("topic_key") or dm.get("version_status") != "active" or dm.get("superseded_by"):
                    implicit_meta_violations.append(f"{item['id']}:{dt} -> {dm}")

        if cat == "temporal_explicit":
            for dt in item["deprecated_docs"]:
                dm = doc_meta_by_title.get(dt, {})
                if dm.get("version_status") != "deprecated" or not dm.get("topic_key"):
                    explicit_meta_violations.append(f"{item['id']}:{dt} -> {dm}")

    # Audit 2: Zero-leakage check across entire corpus for all 45 Near-OOD items
    full_corpus_lower = "\n".join(doc_text_by_title.values()).lower()
    ood_leaks: List[Dict[str, Any]] = []
    for probe in ood_probes:
        hit_terms = [t for t in probe["absent_terms"] if t.lower() in full_corpus_lower]
        if hit_terms:
            ood_leaks.append({"id": probe["id"], "leaked_terms": hit_terms})

    # Audit 3: Verify exact on-disk parsed graph parity against in-memory stats
    norm_to_title = {_normalize_doc_key(t): t for t in doc_meta_by_title}
    disk_in_deg: Dict[str, int] = {t: 0 for t in doc_meta_by_title}
    disk_unique_edges = 0
    for src_title, dm in doc_meta_by_title.items():
        raw_lks = list(dm.get("wikilinks", []))
        if dm.get("superseded_by"):
            raw_lks.append(dm["superseded_by"])
        seen_dst: Set[str] = set()
        for lk in raw_lks:
            tgt = norm_to_title.get(_normalize_doc_key(lk))
            if tgt and tgt != src_title and tgt not in seen_dst:
                seen_dst.add(tgt)
                disk_in_deg[tgt] += 1
                disk_unique_edges += 1

    # Compute exact graph & degree statistics
    out_adj, in_adj = _build_adjacency(notes, pdf_specs)
    total_edges = sum(len(v) for v in out_adj.values())
    on_disk_graph_matches = (disk_unique_edges == total_edges) and (disk_in_deg == in_degrees)
    deg_vals = list(in_degrees.values())
    doc_bucket_counts = Counter(assign_degree_bucket(d) for d in deg_vals)
    hub_docs = sorted(
        [(t, d) for t, d in in_degrees.items() if d > 10],
        key=lambda x: -x[1],
    )

    qa_by_cat = Counter(q["category"] for q in qa_items)
    qa_by_intent = Counter(q["temporal_intent"] for q in qa_items)
    qa_by_bucket = Counter(q["target_in_degree_bucket"] for q in qa_items)
    qa_by_conflict = Counter(q["conflict_type"] for q in qa_items)
    sh_buckets = Counter(q["target_in_degree_bucket"] for q in qa_items if q["category"] == "single_hop")
    mh_buckets = Counter(q["target_in_degree_bucket"] for q in qa_items if q["category"] == "multi_hop")
    mm_subcats = Counter(q["sub_category"] for q in qa_items if q["category"] == "multimodal")
    mh_subcats = Counter(q["sub_category"] for q in qa_items if q["category"] == "multi_hop")
    domain_counts = Counter(n.domain for n in notes)
    for p in pdf_specs:
        domain_counts[p["domain"]] += 1

    stats = {
        "benchmark_name": "PKM-EvoBench",
        "version": "1.0.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus": {
            "total_documents": len(all_files),
            "markdown_notes": len(notes),
            "pdf_reports": len(pdf_specs),
            "png_assets": len(list((corpus_dir / "assets").glob("*.png"))),
            "domains": len(domain_counts),
            "documents_per_domain": dict(sorted(domain_counts.items())),
            "total_parent_chunks": total_parents,
            "total_child_chunks": total_children,
            "avg_children_per_doc": round(total_children / max(1, len(all_files)), 2),
            "image_triage_routes_observed": dict(img_route_counts),
        },
        "graph_topology": {
            "total_directed_edges": total_edges,
            "min_in_degree": min(deg_vals) if deg_vals else 0,
            "max_in_degree": max(deg_vals) if deg_vals else 0,
            "mean_in_degree": round(sum(deg_vals) / max(1, len(deg_vals)), 3),
            "median_in_degree": sorted(deg_vals)[len(deg_vals) // 2] if deg_vals else 0,
            "in_degree_gini": _gini_coefficient(deg_vals),
            "doc_degree_buckets": {
                "1-2": doc_bucket_counts.get("1-2", 0),
                "3-5": doc_bucket_counts.get("3-5", 0),
                "6-10": doc_bucket_counts.get("6-10", 0),
                ">10": doc_bucket_counts.get(">10", 0),
                "0": doc_bucket_counts.get("0", 0),
            },
            "hub_nodes_gt10": [{"title": t, "in_degree": d} for t, d in hub_docs],
        },
        "qa_dataset": {
            "total_items": len(qa_items),
            "by_category": dict(qa_by_cat),
            "by_temporal_intent": dict(qa_by_intent),
            "by_target_in_degree_bucket": dict(qa_by_bucket),
            "by_conflict_type": dict(qa_by_conflict),
            "single_hop_degree_buckets": dict(sh_buckets),
            "multi_hop_degree_buckets": dict(mh_buckets),
            "multi_hop_subcategories": dict(mh_subcats),
            "multimodal_subcategories": dict(mm_subcats),
        },
        "verification_audit": {
            "all_expected_docs_exist": len(missing_docs) == 0,
            "all_expected_keywords_grounded": len(missing_keywords) == 0,
            "zero_metadata_implicit_conflicts_verified": len(implicit_meta_violations) == 0,
            "explicit_deprecated_metadata_verified": len(explicit_meta_violations) == 0,
            "near_ood_zero_leakage_verified": len(ood_leaks) == 0,
            "on_disk_graph_parity_verified": on_disk_graph_matches,
            "disk_unique_edges": disk_unique_edges,
            "missing_docs_count": len(missing_docs),
            "missing_keywords_count": len(missing_keywords),
            "implicit_meta_violations_count": len(implicit_meta_violations),
            "explicit_meta_violations_count": len(explicit_meta_violations),
            "ood_leaks_count": len(ood_leaks),
            "missing_keywords_sample": missing_keywords[:10],
            "ood_leaks_sample": ood_leaks[:10],
        },
    }
    return stats


def main() -> None:
    t0 = time.perf_counter()
    corpus_dir = PROJECT_ROOT / "data" / "pkm_evobench"
    notes_dir = corpus_dir / "notes"
    assets_dir = corpus_dir / "assets"
    pdfs_dir = corpus_dir / "pdfs"
    eval_dir = PROJECT_ROOT / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Clean only data/pkm_evobench/ (NEVER touch data/corpus/ or data/eval/golden_qa.json!)
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    notes_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating 24 multimodal PNG assets (4 noise + 8 dark terminals + 6 charts + 6 diagrams)...", flush=True)
    generate_all_images(assets_dir)

    print("[2/5] Generating 6 two-column + vector-table + embedded-chart PDF reports...", flush=True)
    pdf_specs = generate_all_pdfs(pdfs_dir, assets_dir)

    print("[3/5] Writing 186 interconnected Markdown notes across 12 domains (with power-law WikiLink topology)...", flush=True)
    notes, meta_index = build_all_markdown_notes(pdf_specs)
    for nr in notes:
        fname = f"{nr.title}.md"
        (notes_dir / fname).write_text(nr.render_markdown(), encoding="utf-8")

    in_degrees: Dict[str, int] = meta_index["in_degrees"]
    print(f"      Wrote {len(notes)} Markdown notes + {len(pdf_specs)} PDFs.", flush=True)

    print("[4/5] Generating 480 stratified PKM-EvoBench QA items...", flush=True)
    qa_items, ood_probes = generate_480_qa_items(notes, pdf_specs, in_degrees)
    qa_out = eval_dir / "pkm_evobench.json"
    qa_out.write_text(json.dumps(qa_items, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[5/5] Running full RapidOCR + PyMuPDF grounding, zero-metadata & zero-leakage audit...", flush=True)
    stats = run_full_corpus_audit(corpus_dir, qa_items, ood_probes, in_degrees, notes, pdf_specs)
    stats_out = eval_dir / "pkm_evobench_stats.json"
    stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    audit = stats["verification_audit"]
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"\nDone in {elapsed}s!\n"
        f"  Corpus: {stats['corpus']['total_documents']} docs "
        f"({stats['corpus']['markdown_notes']} MD + {stats['corpus']['pdf_reports']} PDF, "
        f"{stats['corpus']['png_assets']} PNG) -> "
        f"{stats['corpus']['total_parent_chunks']} parents / {stats['corpus']['total_child_chunks']} children\n"
        f"  Graph: {stats['graph_topology']['total_directed_edges']} directed edges | "
        f"max_in_deg={stats['graph_topology']['max_in_degree']} | "
        f"gini={stats['graph_topology']['in_degree_gini']} | "
        f"buckets={stats['graph_topology']['doc_degree_buckets']}\n"
        f"  Image routes: {stats['corpus']['image_triage_routes_observed']}\n"
        f"  QA Items: {stats['qa_dataset']['total_items']} | by_cat={stats['qa_dataset']['by_category']}\n"
        f"  SH buckets: {stats['qa_dataset']['single_hop_degree_buckets']}\n"
        f"  MH buckets: {stats['qa_dataset']['multi_hop_degree_buckets']}\n"
        f"  Audit: docs_ok={audit['all_expected_docs_exist']}, "
        f"kw_grounded={audit['all_expected_keywords_grounded']} (missing={audit['missing_keywords_count']}), "
        f"implicit_zero_meta={audit['zero_metadata_implicit_conflicts_verified']}, "
        f"explicit_meta={audit['explicit_deprecated_metadata_verified']}, "
        f"ood_zero_leak={audit['near_ood_zero_leakage_verified']}",
        flush=True,
    )
    if audit["missing_keywords_count"] > 0:
        print("  [WARN] Missing keywords sample:", json.dumps(audit["missing_keywords_sample"], ensure_ascii=False))
    if audit["ood_leaks_count"] > 0:
        print("  [WARN] OOD leaks:", json.dumps(audit["ood_leaks_sample"], ensure_ascii=False))

    if not all([
        audit["all_expected_docs_exist"],
        audit["all_expected_keywords_grounded"],
        audit["zero_metadata_implicit_conflicts_verified"],
        audit["explicit_deprecated_metadata_verified"],
        audit["near_ood_zero_leakage_verified"],
        audit["on_disk_graph_parity_verified"],
    ]):
        sys.exit(1)


if __name__ == "__main__":
    main()
