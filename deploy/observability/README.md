# AtlasInfer 观测与告警资产（Prometheus + Grafana）

本目录提供与 AtlasInfer 管理面 `/metrics`（默认 `http://127.0.0.1:18091/metrics`）严格契约对齐的开箱观测配置：

- `prometheus-alerts.yaml`：11 条商用告警规则（覆盖 `L0_ACTIVE` 就绪状态、`ENOSPC`/写错熔断、坏 `.img` 自愈、PLE P99 尾延迟、读优先重叠不变式、Swap/权重影子页泄漏、Cgroup 与磁盘配额水位）。
- `grafana-dashboard.json`：10 面板运维大盘，可直接通过 Grafana UI（Dashboards → Import）导入。

## Prometheus 抓取片段示例

```yaml
scrape_configs:
  - job_name: atlasinfer
    scrape_interval: 5s
    static_configs:
      - targets: ["127.0.0.1:18091"]
    metrics_path: /metrics

rule_files:
  - /path/to/AtlasInfer/deploy/observability/prometheus-alerts.yaml
```

> 所有指标名均由 `tests/atlas/test_v0224_commercial_delivery.py` 自动对照 `src/serve/atlas_admin_http.cpp` 导出清单校验，并在实机 RTX 5090 D 活体 `/metrics` 上完成契约验证。
