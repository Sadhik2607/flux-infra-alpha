"""Offline monitor validation. Requires the official Prometheus promtool binary."""

import json
import subprocess
import tempfile
from pathlib import Path

from dashboard import dashboard

HERE = Path(__file__).resolve().parent


def verify():
    checked = json.loads((HERE / "flux-lab.json").read_text(encoding="utf-8"))
    if checked != dashboard():
        raise SystemExit("Dashboard source drift: run python observability/dashboard.py")

    subprocess.run(
        [
            "promtool",
            "check",
            "config",
            str(HERE / "prometheus-local.yml"),
            str(HERE / "prometheus-k8s.yml"),
        ],
        check=True,
    )
    queries = [
        target["expr"].replace("${gpu_hourly_usd:raw}", "0.72")
        for panel in checked["panels"]
        for target in panel["targets"]
    ]
    with tempfile.TemporaryDirectory(prefix="flux-promql-") as temp:
        rules = Path(temp) / "syntax.yml"
        rules.write_text(
            json.dumps(
                {
                    "groups": [
                        {
                            "name": "syntax_only",
                            "rules": [
                                {"record": f"flux_offline_check_{i}", "expr": expr}
                                for i, expr in enumerate(queries)
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(["promtool", "check", "rules", str(rules)], check=True)


if __name__ == "__main__":
    verify()
