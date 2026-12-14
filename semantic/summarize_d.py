"""Pair by seed, bootstrap 1000 times, and audit communication costs."""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def ci(values):
    rng=random.Random(20261214)
    draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(1000))
    return [statistics.mean(values),draws[24],draws[974]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cell",default="results/semantic/stage_d_256")
    p.add_argument("--llm",default="results/semantic/stage_d_256_llm_only")
    p.add_argument("--without-llm",action="store_true")
    args=p.parse_args();cell=Path(args.cell)
    rows=list(csv.DictReader((cell/"episodes.csv").open()))
    llm=Path(args.llm)/"episodes.csv"
    if llm.exists() and not args.without_llm:
        rows+=list(csv.DictReader(llm.open()))
    seeds=sorted(set(int(r["seed"]) for r in rows))
    conditions=sorted(set(r["condition"] for r in rows))
    by={c:{int(r["seed"]):r for r in rows if r["condition"]==c} for c in conditions}
    assert all(len(by[c])==len(seeds) for c in conditions),"unpaired episode rows"
    summary={"seed_count":len(seeds),"conditions":{},"decomposition":{},
             "all_seven_conditions":len(conditions)==7}
    table=[]
    for c in conditions:
        x=[float(by[c][s]["weighted_completion"]) for s in seeds]
        cost={}
        for field in ("mode_bits","online_bits","task_delivery_rate","slm_calls","cloud_calls",
                      "slm_input_tokens","slm_output_tokens","cloud_input_tokens","cloud_output_tokens",
                      "stale_unsafe_proposals","actual_no_go_entries"):
            values=[float(by[c][s].get(field) or 0) for s in seeds]
            cost[field+"_mean"]=statistics.mean(values)
        summary["conditions"][c]={"weighted_completion_ci95":ci(x),**cost}
        table.append({"condition":c,"seed_count":len(seeds),"weighted_completion_mean":ci(x)[0],
                      "ci95_low":ci(x)[1],"ci95_high":ci(x)[2],**cost})
    pairs={"semantic_value":("rule_oracle_brief","rule_no_brief"),
           "parse_and_interface_loss":("rule_oracle_brief","contract"),
           "two_way_gain":("contract","one_way"),
           "net_gain":("contract","rule_no_brief"),
           "value_fallback_gain":("contract_value","contract")}
    for name,(a,b) in pairs.items():
        if a in by and b in by:
            summary["decomposition"][name]=ci([float(by[a][s]["weighted_completion"])-
                                                   float(by[b][s]["weighted_completion"]) for s in seeds])
    with (cell/"conditions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    (cell/"paired_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels=[r["condition"] for r in table]
        means=[r["weighted_completion_mean"] for r in table]
        lo=[a-r["ci95_low"] for a,r in zip(means,table)]
        hi=[r["ci95_high"]-a for a,r in zip(means,table)]
        fig,ax=plt.subplots(figsize=(9,4.7))
        ax.bar(labels,means,color="#3b6f91")
        ax.errorbar(labels,means,yerr=[lo,hi],fmt="none",ecolor="black",capsize=3)
        ax.set(ylabel="Weighted completion",ylim=(0,1.05))
        ax.tick_params(axis="x",rotation=30)
        fig.tight_layout();fig.savefig(cell/"conditions.png",dpi=180);plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"conditions":conditions,"decomposition":summary["decomposition"]},indent=2))


if __name__=="__main__": main()
