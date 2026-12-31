---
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
