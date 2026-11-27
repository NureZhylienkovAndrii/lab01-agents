import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "experiment"
MANUAL = ROOT / "manual-agent"

queries = json.loads(
    (EXPERIMENT / "queries.json").read_text(encoding="utf-8")
)

for mode, folder, repeats in [
    ("oneshot", "oneshot", 1),
    ("agent", "manual", 3),
]:
    output_dir = EXPERIMENT / folder
    output_dir.mkdir(exist_ok=True)

    for query_id, query in queries.items():
        for repeat in range(1, repeats + 1):
            prefix = f"{query_id}_{repeat}"
            before = set((MANUAL / "traces").glob("*.json"))

            print(f"\n[{folder}] {prefix}: {query}", flush=True)

            started = time.perf_counter()

            result = subprocess.run(
                ["uv", "run", "python", "main.py", query,
                 "--mode", mode],
                cwd=MANUAL,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )

            elapsed = time.perf_counter() - started

            (output_dir / f"{prefix}.log").write_text(
                result.stdout + "\n" + result.stderr,
                encoding="utf-8",
            )

            after = set((MANUAL / "traces").glob("*.json"))
            new_files = after - before

            if new_files:
                trace = max(
                    new_files,
                    key=lambda path: path.stat().st_mtime,
                )
                shutil.copy2(trace, output_dir / f"{prefix}.json")

            print(
                f"Exit code: {result.returncode}; "
                f"Elapsed: {elapsed:.3f} s; "
                f"Trace: {'OK' if new_files else 'MISSING'}",
                flush=True,
            )

            time.sleep(5)

print("\nExperiment completed.")
