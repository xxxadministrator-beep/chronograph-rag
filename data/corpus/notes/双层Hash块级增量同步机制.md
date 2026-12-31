---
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
