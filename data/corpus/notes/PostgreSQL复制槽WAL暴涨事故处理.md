---
title: PostgreSQL复制槽WAL暴涨事故处理
date: "2026-02-28"
topic: pg_wal_incident
status: active
tags: [PostgreSQL, 数据库运维, CDC]
---
# PostgreSQL复制槽WAL暴涨事故处理

## 故障经过与联动影响
下游实时数仓（架构详见 [[实时订单风控流式数仓设计]]）在升级 CDC 消费组时遗留了一个僵尸逻辑复制槽，导致主库磁盘告警。当时的具体告警码、残留复制槽名称及 `postgresql.conf` 加固参数全部保存在下方运维终端截图中：

![PG复制槽磁盘告警处理截图](../assets/pg_wal_slot_alert.png)
