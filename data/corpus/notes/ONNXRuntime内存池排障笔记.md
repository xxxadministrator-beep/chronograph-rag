---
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
