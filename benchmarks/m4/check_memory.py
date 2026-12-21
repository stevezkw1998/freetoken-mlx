"""Sample system pressure and budget the full matrix without touching Metal."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from guard import snapshot
from protocol import MODELS, manifest
from run import output, preflight


def main(destination):
    ram = int(output("sysctl", "-n", "hw.memsize"))
    models = {group: manifest(group) for group in MODELS}
    with destination.open("x", encoding="utf-8") as out:
        for index in range(7):
            if index:
                time.sleep(5)
            state = snapshot()
            budgets = {}
            for group, model in models.items():
                for mode in ("stock", "offload", "resident"):
                    check = preflight(state, model, mode, ram)
                    del check["readings"]
                    budgets[f"{group}-{mode}"] = check
            sample = dict(utc=datetime.now(timezone.utc).isoformat(), readings=state,
                          budget_checks_only=budgets, memory_bytes=ram)
            print(json.dumps(sample, sort_keys=True), file=out, flush=True)
            print(state, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
