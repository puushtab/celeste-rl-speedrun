"""Collect results from runs/ into report assets (plots + summary json).

usage: python scripts/report_assets.py --out report_assets
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IGT = 0.017
COLORS = {"ppo": "#2f6fdf", "pqn": "#d9822b", "ge": "#2a9d6f", "p2": "#8a4fd8", "polish": "#c0392b"}


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report_assets")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--kinds", nargs="*", default=[])
    ap.add_argument("--target", type=float, default=60.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for run, label, kind in zip(a.runs, a.labels, a.kinds):
        log = read_jsonl(os.path.join(run, "log.jsonl"))
        c = COLORS.get(kind, "k")
        if kind in ("ppo", "pqn", "p2"):
            ev = [r for r in log if "eval_finished" in r]
            st = [r for r in log if "pass_rate" in r]
            xs = [r["steps"] / 1e6 for r in ev]
            # greedy finish time (or nan if unfinished)
            ys = [r["eval_frames"] * IGT if r["eval_finished"] else float("nan") for r in ev]
            ax[0].plot(xs, ys, "-o", ms=3, color=c, label=f"{label} (greedy)")
            if any("sample_best_frames" in r for r in ev):
                ys2 = [r["sample_best_frames"] * IGT if r.get("sample_best_frames") and r.get("sample_best_deaths") == 0
                       else float("nan") for r in ev]
                ax[0].plot(xs, ys2, ":", color=c, alpha=0.7, label=f"{label} (best of samples)")
            rooms = [r["eval_room"] + (1 if r["eval_finished"] else 0) for r in ev]
            ax[1].plot(xs, rooms, "-", color=c, label=label)
            fin = [r for r in ev if r["eval_finished"] and r["eval_deaths"] == 0]
            summary[label] = dict(kind=kind, steps=(ev[-1]["steps"] if ev else 0),
                                  best_greedy_frames=(min(r["eval_frames"] for r in fin) if fin else None),
                                  last_eval=(ev[-1] if ev else None),
                                  final_pass_rate=(st[-1]["pass_rate"] if st else None))
        elif kind == "ge":
            b = [r for r in log if "best_frames" in r and r["best_frames"]]
            xs = [r["wall"] / 60 for r in b]
            ys = [r["best_frames"] * IGT for r in b]
            summary[label] = dict(kind=kind, best_frames=(ys[-1] / IGT if ys else None),
                                  minutes=(xs[-1] if xs else None), cells=(log[-1].get("cells") if log else None))
    ax[0].axhline(a.target, color="#999", ls="--", lw=1)
    ax[0].text(0, a.target + 0.3, " 60 s target", color="#777", fontsize=8)
    ax[0].set_xlabel("environment steps (M)")
    ax[0].set_ylabel("full-chapter in-game time (s)")
    ax[0].set_title("Chapter time of the learned policy")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("environment steps (M)")
    ax[1].set_ylabel("rooms completed (greedy eval)")
    ax[1].set_title("Progress through the chapter")
    ax[1].legend(fontsize=7)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "learning_curves.png"), dpi=130)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
