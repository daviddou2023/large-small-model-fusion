"""Aggregate the five measured B3 scale conditions without recomputing episodes."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def main():
    root = Path("results/semantic")
    mapping = [(0.5, "stage_b3_v2_05b"), (1.5, "stage_b3_v2_15b"),
               (3.0, "stage_b3_v2_3b"), (4.0, "stage_b3_v2_4b"), (7.0, "stage_b3_v2_7b")]
    rows=[]
    for scale, dirname in mapping:
        file=root/dirname/"summary.json"
        if not file.exists():
            continue
        s=json.loads(file.read_text())
        rows.append({"scale_billion":scale,"model":s["model"],"result_dir":dirname,
                     "completion_mean":s["mean_ci95"]["slm_top2"][0],
                     "ci95_low":s["mean_ci95"]["slm_top2"][1],
                     "ci95_high":s["mean_ci95"]["slm_top2"][2],
                     "rule_top1_mean":s["means"]["rule_top1"],
                     "invalid_rate":s["invalid_rate"],"strict_seed_win_rate":s["strict_seed_win_rate"],
                     "regret":s["mean_regret_to_top2_oracle_gain"],
                     "calls":s["model_calls"],"input_tokens":s["input_tokens"],
                     "output_tokens":s["output_tokens"],"latency_p50_s":s["latency_p50_s"],
                     "latency_p95_s":s["latency_p95_s"],"gate_pass":s["gate_pass"]})
    out=root/"stage_b3_v2";out.mkdir(exist_ok=True)
    with (out/"scale.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lowest=next((r["scale_billion"] for r in rows if r["gate_pass"]),None)
    (out/"summary.json").write_text(json.dumps({"measured":len(rows),"lowest_passing_scale_billion":lowest,
                                                  "all_five_measured":len(rows)==5},indent=2)+"\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x=[r["scale_billion"] for r in rows]; y=[r["completion_mean"] for r in rows]
        low=[a-b for a,b in zip(y,[r["ci95_low"] for r in rows])]
        high=[b-a for a,b in zip(y,[r["ci95_high"] for r in rows])]
        fig,ax=plt.subplots(figsize=(7,4.5))
        ax.errorbar(x,y,yerr=[low,high],fmt="o-",capsize=4,label="Two-choice model")
        ax.axhline(rows[0]["rule_top1_mean"],color="gray",linestyle="--",label="Rule top1")
        ax.axhline(rows[0]["rule_top1_mean"]-.02,color="red",linestyle=":",label="Non-inferiority threshold")
        ax.set(xlabel="Model size (billion parameters)",ylabel="Weighted completion",ylim=(0,1.05))
        ax.set_xticks(x);ax.legend();fig.tight_layout();fig.savefig(out/"scale.png",dpi=180);plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"rows":len(rows),"lowest":lowest}))


if __name__ == "__main__": main()
