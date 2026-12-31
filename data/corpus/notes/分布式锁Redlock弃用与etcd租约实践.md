---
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
