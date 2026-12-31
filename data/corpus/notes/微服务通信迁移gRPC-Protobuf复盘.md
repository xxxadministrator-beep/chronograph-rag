---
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
