---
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
