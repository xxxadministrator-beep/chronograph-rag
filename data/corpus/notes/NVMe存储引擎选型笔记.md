---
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
