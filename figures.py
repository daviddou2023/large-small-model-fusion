"""Generate figures from raw measured CSV files."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)
small = read("results/small_100/paired.csv")
large = read("results/large_100/paired.csv")
plt.figure(figsize=(6, 4))
for label, rows, color in (("1.5B", small, "#377eb8"), ("7B", large, "#e41a1c")):
    plt.scatter([float(r["infer_s"]) for r in rows], [float(r["coverage"]) for r in rows],
                alpha=0.35, label=label, color=color)
plt.xlabel("Inference wall time (s)")
plt.ylabel("4-step coverage")
plt.legend()
plt.tight_layout()
plt.savefig(out / "paired_latency_coverage.png", dpi=160)
plt.close()

rows = read("results/closed_5seed.csv")
groups = defaultdict(list)
for r in rows:
    groups[r["mode"]].append(r)
fig, ax = plt.subplots(figsize=(7, 4))
for name, vals in groups.items():
    ax.scatter(sum(float(r["large_calls"]) for r in vals)/len(vals),
               sum(float(r["coverage"]) for r in vals)/len(vals), s=80, label=name)
ax.set_xlabel("Mean 7B calls per episode")
ax.set_ylabel("Mean coverage")
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(out / "closed_quality_cost.png", dpi=160)
plt.close(fig)

rows = read("results/probes/information.csv")
fig, ax = plt.subplots(figsize=(6, 4))
for name in sorted(set(r["mode"] for r in rows)):
    vals = [r for r in rows if r["mode"] == name]
    ax.scatter(sum(float(r["message_bits"]) for r in vals)/len(vals),
               sum(float(r["completed"]) for r in vals)/len(vals), s=80, label=name)
ax.set_xlabel("Mean serialized uplink bits")
ax.set_ylabel("Mean 4-step completed tasks")
ax.legend()
fig.tight_layout()
fig.savefig(out / "information_bits_tasks.png", dpi=160)
plt.close(fig)
