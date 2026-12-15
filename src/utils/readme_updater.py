import json
import re
from pathlib import Path

METRICS_PATH = Path("artifacts/metrics.json")
README_PATH = Path("README.md")

START_TAG = "<!-- METRICS_START -->"
END_TAG = "<!-- METRICS_END -->"


def log_metrics(week_key, title, status, key_metric, artifact_path):
    """Saves week metrics to JSON and dynamically updates README.md."""
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load existing metrics across all weeks (if file exists)
    if METRICS_PATH.exists():
        all_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    else:
        all_metrics = {}

    # 2. Update only the current week's entry
    all_metrics[week_key] = {
        "title": title,
        "status": status,
        "key_metric": key_metric,
        "artifact": artifact_path,
    }

    # Sort keys (week01, week02, week03...) so table order stays clean
    all_metrics = dict(sorted(all_metrics.items()))
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # 3. Rebuild the README section
    _refresh_readme(all_metrics)


def _refresh_readme(all_metrics):
    if not README_PATH.exists():
        return

    lines = [
        START_TAG,
        "| Week | Module | Status | Latest Result | Training Plot |",
        "|---|---|---|---|---|",
    ]

    for week_key, info in all_metrics.items():
        # Replace '|' with '•' so pipes inside metrics don't break Markdown table columns!
        safe_metric = info["key_metric"].replace(" | ", " • ")

        if info["artifact"]:
            # Render inline clickable PNG preview right inside the README table
            artifact_cell = (
                f'<a href="{info["artifact"]}">'
                f'<img src="{info["artifact"]}" alt="{week_key} plot" width="260">'
                f"</a>"
            )
        else:
            artifact_cell = "—"

        lines.append(
            f"| **{week_key.upper()}** | {info['title']} | {info['status']} "
            f"| `{safe_metric}` | {artifact_cell} |"
        )

    lines.append(END_TAG)
    new_block = "\n".join(lines)

    content = README_PATH.read_text(encoding="utf-8")
    pattern = rf"{re.escape(START_TAG)}.*?{re.escape(END_TAG)}"

    if re.search(pattern, content, flags=re.DOTALL):
        updated = re.sub(pattern, lambda _: new_block, content, flags=re.DOTALL)
    else:
        updated = content.rstrip() + f"\n\n## Live Experiment Results\n\n{new_block}\n"

    README_PATH.write_text(updated, encoding="utf-8")
    print("README.md updated dynamically!")
