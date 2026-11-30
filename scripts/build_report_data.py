"""Gather all experiment results into report/results.json (used by the report page)."""
from __future__ import annotations

import json
import os

IGT = 0.017


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def ge_curve(run):
    L = jl(f"runs/{run}/log.jsonl")
    pts = [(x["wall"], x["best_frames"]) for x in L if x.get("best_frames") and "cells" not in x]
    out, last = [], None
    for w, f in pts:
        if f != last:
            out.append([round(w, 1), f])
            last = f
    end = [x for x in L if "cells" in x]
    return dict(curve=out, steps=(end[-1]["steps"] if end else None), cells=(end[-1]["cells"] if end else None),
                minutes=(end[-1]["wall"] / 60 if end else None))


def rl_curve(run):
    L = jl(f"runs/{run}/log.jsonl")
    ev = [x for x in L if "eval_finished" in x]
    st = [x for x in L if "pass_rate" in x]
    return dict(
        evals=[dict(steps=x["steps"], room=x["eval_room"] + (1 if x["eval_finished"] else 0),
                    finished=x["eval_finished"], frames=(x["eval_frames"] if x["eval_finished"] else None),
                    deaths=x["eval_deaths"], sample_finish=x.get("sample_finish_rate"),
                    sample_best=x.get("sample_best_frames")) for x in ev],
        final_pass=(st[-1]["pass_rate"] if st else None), steps=(st[-1]["steps"] if st else 0),
        minutes=(st[-1]["wall"] / 60 if st else None))


def main():
    out = {}
    out["ge"] = ge_curve("ge")
    out["ge_s2"] = ge_curve("ge_s2")
    for r in ("ppo", "pqn", "ppo_count", "ppo_demo_bc", "ppo_demo"):
        out[r] = rl_curve(r)
    pol = json.load(open("runs/polish_ge/best.json"))
    out["polish"] = dict(frames=pol["best_frames"], history=pol["history"])
    out["splits_best"] = json.load(open("report/splits_best.json"))
    if os.path.exists("report/splits_policy.json"):
        out["splits_policy"] = json.load(open("report/splits_policy.json"))
    beam = json.load(open("report/beam_reference.json"))
    # beam "frames" is the chapter clock on entering the next room, so it includes the 40-frame transition
    # (the simulator charges it on the exit); the last room ends the chapter without one. in_room = time in the room.
    out["beam"] = [dict(r, in_room=r["frames"] - (40 if i < len(beam) - 1 else 0)) for i, r in enumerate(beam)]
    for k in ("ge", "ge_s2"):
        b = json.load(open(f"runs/{k}/best.json"))
        out[k]["best_frames"] = b["best_frames"]
    pe = "runs/ppo_demo_bc/final_eval.json"
    if os.path.exists(pe):
        out["policy_final"] = json.load(open(pe))
    os.makedirs("report", exist_ok=True)
    json.dump(out, open("report/results.json", "w"), indent=1)
    print("wrote report/results.json")


if __name__ == "__main__":
    main()
