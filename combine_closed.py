"""Combine independently run closed-loop seed ranges without dropping columns."""
import csv
from pathlib import Path

rows = []
for name in ("results/closed/closed_loop.csv", "results/closed_extra/closed_loop.csv"):
    with open(name, newline="") as f:
        rows.extend(csv.DictReader(f))
fields = list(dict.fromkeys(key for row in rows for key in row))
with Path("results/closed_5seed.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
