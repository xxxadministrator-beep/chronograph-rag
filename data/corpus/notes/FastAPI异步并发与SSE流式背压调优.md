---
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
