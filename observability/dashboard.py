"""Generate the provisioned Grafana dashboard without extra dependencies."""

import json
from pathlib import Path

RATE = 'sum(rate(flux_requests_total{outcome="success"}[5m]))'
TOTAL = "sum(rate(flux_requests_total[5m]))"
DS = {"type": "prometheus", "uid": "flux-prometheus"}


def percentiles(metric):
    """Prometheus histograms aggregate across events, not pod-level percentiles."""
    return [
        (f"histogram_quantile({q}, sum by (le) (rate({metric}[5m])))", label)
        for q, label in [(0.50, "P50"), (0.95, "P95"), (0.99, "P99")]
    ]


ROWS = [
    [
        ("Successful images/s", "reqps", "Success rate over five minutes.", [(RATE, "images/s")]),
        (
            "Failures / completed requests",
            "percentunit",
            "Includes queue overload, deadline expiration and backend errors.",
            [
                (
                    f'(sum(rate(flux_requests_total{{outcome!="success"}}[5m])) or vector(0)) / ({TOTAL} > 0)',
                    "failure fraction",
                )
            ],
        ),
        (
            "Requests waiting",
            "short",
            "Increasing queue and wait time indicate saturation.",
            [
                ("sum(flux_queue_depth)", "queued"),
                ("sum(flux_active_batch_images)", "active batch images"),
            ],
        ),
    ],
    [
        (
            "Successful request latency",
            "s",
            "Server-side successful request duration. Client benchmark is authoritative for end-to-end.",
            percentiles('flux_request_duration_seconds_bucket{outcome="success"}'),
        ),
        (
            "Queue wait",
            "s",
            "Time before picked up by the worker; excludes work rejected straight away.",
            percentiles("flux_queue_wait_seconds_bucket"),
        ),
        (
            "Successful backend batch duration",
            "s",
            "Wall time per successful batch, not time per image.",
            percentiles('flux_batch_duration_seconds_bucket{status="success"}'),
        ),
    ],
    [
        (
            "GPU utilization, sampled",
            "percent",
            "Real NVML/DCGM hardware utilization. No series means no functioning exporter or GPU.",
            [('DCGM_FI_DEV_GPU_UTIL{job="dcgm"}', "{{gpu}} {{modelName}}")],
        ),
        (
            "GPU frame-buffer memory",
            "decmbytes",
            "DCGM free and used in MiB. Includes allocations outside PyTorch.",
            [
                ('DCGM_FI_DEV_FB_USED{job="dcgm"}', "{{gpu}} used"),
                ('DCGM_FI_DEV_FB_FREE{job="dcgm"}', "{{gpu}} free"),
            ],
        ),
        (
            "OOM retries/s and worker readiness",
            "short",
            "Split is bounded; sustained retries indicate an oversized batch or unfit device.",
            [
                ('sum(rate(flux_retries_total{reason="oom"}[5m]))', "OOM retries/s"),
                ("max(flux_worker_ready)", "worker ready"),
            ],
        ),
    ],
    [
        (
            "Dispatched batch size",
            "short",
            "Initial batches handed to the backend. Bounded OOM splits are tracked separately.",
            percentiles("flux_batch_size_bucket"),
        ),
        (
            "Estimated GPU USD / 1,000 images",
            "currencyUSD",
            "Optional one-GPU rate input. Suppressed without live DCGM and a positive rate/throughput. Not a bill; excludes idle before the window and all non-GPU charges.",
            [
                (
                    "((vector("
                    + "${gpu_hourly_usd:raw}"
                    + ") > 0) / 3.6 / ("
                    + RATE
                    + " > 0)) and on () "
                    '(max(up{job="dcgm"}) == 1)',
                    "GPU-only estimate",
                )
            ],
        ),
        (
            "Target reachability",
            "short",
            "A down exporter is not zero GPU utilization. Port-forward /metrics and diagnose missing scrape targets.",
            [('up{job=~"flux|dcgm"}', "{{job}}")],
        ),
    ],
]


def dashboard():
    panels = []
    for row, columns in enumerate(ROWS):
        for col, (title, unit, description, queries) in enumerate(columns):
            panels.append(
                {
                    "id": len(panels) + 1,
                    "type": "timeseries",
                    "title": title,
                    "description": description,
                    "gridPos": {"x": col * 8, "y": row * 7, "w": 8, "h": 7},
                    "datasource": DS,
                    "fieldConfig": {
                        "defaults": {"unit": unit, "min": 0, "noValue": "No data"},
                        "overrides": [],
                    },
                    "options": {
                        "tooltip": {"mode": "multi"},
                        "legend": {"displayMode": "list", "placement": "bottom"},
                    },
                    "targets": [
                        {
                            "refId": chr(ord("A") + i),
                            "expr": expr,
                            "legendFormat": legend,
                            "datasource": DS,
                        }
                        for i, (expr, legend) in enumerate(queries)
                    ],
                }
            )
    return {
        "uid": "flux-inference-lab",
        "title": "FLUX lab | GPU, queue and image cost",
        "schemaVersion": 41,
        "version": 1,
        "editable": False,
        "refresh": "15s",
        "time": {"from": "now-30m", "to": "now"},
        "tags": ["flux", "single-gpu"],
        "templating": {
            "list": [
                {
                    "name": "gpu_hourly_usd",
                    "label": "GPU USD/hr (0 disables estimate)",
                    "type": "textbox",
                    "query": "0",
                    "current": {"text": "0", "value": "0"},
                }
            ]
        },
        "panels": panels,
    }


if __name__ == "__main__":
    output = Path(__file__).with_name("flux-lab.json")
    output.write_text(json.dumps(dashboard(), indent=2) + "\n", encoding="utf-8")
