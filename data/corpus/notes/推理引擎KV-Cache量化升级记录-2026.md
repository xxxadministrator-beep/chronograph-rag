---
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
