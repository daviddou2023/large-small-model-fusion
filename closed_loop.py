"""Real GPU calls in paced, asynchronous task-level closed loops."""
import argparse
import csv
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prototype import LocalModel, World, save_rows

STEP_SECONDS = 0.35  # simulation assumption: one grid move per 0.35 wall seconds


def changed(world, sent):
    now = world.view()
    a = {(t["id"], tuple(t["cell"]), t["priority"]) for t in now["known_targets"]}
    b = {(t["id"], tuple(t["cell"]), t["priority"]) for t in sent["known_targets"]}
    return a != b or now["known_blocked"] != sent["known_blocked"]


def run(args):
    small = LocalModel(args.small)
    large = LocalModel(args.large)
    small.infer(World.make(900).view())
    large.infer(World.make(900).view())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    modes = args.modes.split(",")
    with ThreadPoolExecutor(max_workers=1) as pool:
        for seed in range(args.seed, args.seed + args.seeds):
            for mode in modes:
                w = World.make(seed)
                pending = None
                held = None
                calls = 0
                small_calls = 0
                infer_s = 0.0
                sent_bits = 0
                applied_remote = 0
                rejected_remote = 0
                drops = 0
                invalid_raw = 0
                remote_latency = []
                for tick in range(args.steps):
                    tick_start = time.perf_counter()
                    view = w.view()
                    local = w.rule()
                    if mode != "rule":
                        if mode == "large":
                            pass
                        else:
                            sr = small.infer(view)
                            small_calls += 1
                            infer_s += sr["infer_s"]
                            local = sr["proposal"]
                            invalid_raw += int(local is None)
                    if mode in ("large", "fixed", "risk", "ttl", "state"):
                        trigger = mode == "large" or (mode in ("fixed", "ttl", "state") and tick % 4 == 0) or (mode == "risk" and bool(view["known_targets"]) and tick % 2 == 0)
                        if pending is None and held is None and trigger:
                            payload = json.dumps(view, separators=(",", ":"))
                            sent_bits += len(payload.encode("utf-8")) * 8
                            phase = (tick // 5) % 3
                            delay = [0.1, 0.5, 0.9][phase] * args.delay_scale
                            loss = [0.05, 0.2, 0.4][phase]
                            calls += 1
                            pending = (pool.submit(large.infer, view), tick, view, time.perf_counter() + delay,
                                       random.Random(seed * 10000 + tick).random() < loss)
                    if pending and pending[0].done() and time.perf_counter() >= pending[3]:
                        future, start_tick, sent, ready, lost = pending
                        reply = future.result()
                        infer_s += reply["infer_s"]
                        remote_latency.append(time.perf_counter() - (ready - [0.1, 0.5, 0.9][(start_tick // 5) % 3] * args.delay_scale))
                        invalid_raw += int(reply["proposal"] is None)
                        if lost:
                            drops += 1
                        else:
                            held = (reply["proposal"], start_tick, sent)
                        pending = None
                    chosen = local
                    if held:
                        proposal, sent_tick, sent = held
                        age = tick - sent_tick
                        accept = mode in ("large", "fixed", "risk") or (mode == "ttl" and age <= 2) or (mode == "state" and not changed(w, sent))
                        if accept:
                            chosen = proposal
                            applied_remote += 1
                        else:
                            rejected_remote += 1
                        held = None
                    w.apply(chosen)
                    # Independent task changes occur in the environment while remote work is pending.
                    if w.step % args.change_period == 0:
                        k = str(random.Random(seed * 100 + w.step).randrange(4))
                        w.targets[k]["priority"] = 3 if w.targets[k]["priority"] == 1 else 1
                    elapsed = time.perf_counter() - tick_start
                    if elapsed < STEP_SECONDS:
                        time.sleep(STEP_SECONDS - elapsed)
                if pending:
                    reply = pending[0].result()
                    infer_s += reply["infer_s"]
                    invalid_raw += int(reply["proposal"] is None)
                m = w.metrics()
                rows.append({"seed": seed, "mode": mode, **m, "large_calls": calls, "small_calls": small_calls,
                             "inference_seconds": round(infer_s, 4), "uplink_bits": sent_bits,
                             "remote_applied": applied_remote, "remote_rejected": rejected_remote,
                             "packet_drops": drops, "parse_failures": invalid_raw,
                             "mean_remote_wall_latency_s": round(sum(remote_latency)/len(remote_latency), 4) if remote_latency else ""})
                save_rows(output / "closed_loop.csv", rows)
                print(seed, mode, m, flush=True)
    (output / "metadata.json").write_text(json.dumps({"step_seconds": STEP_SECONDS, "seeds": args.seeds,
        "steps": args.steps, "delay_scale": args.delay_scale, "change_period": args.change_period,
        "modes": modes, "description": "Real model calls, real paced local steps, abstracted piecewise link; remote model runs in a worker thread. Grid energy is abstract movement units."}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--small", required=True)
    p.add_argument("--large", required=True)
    p.add_argument("--output", default="results/closed")
    p.add_argument("--seed", type=int, default=3000)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--modes", default="rule,small,large,fixed,risk,ttl,state")
    p.add_argument("--delay-scale", type=float, default=1)
    p.add_argument("--change-period", type=int, default=5)
    run(p.parse_args())
