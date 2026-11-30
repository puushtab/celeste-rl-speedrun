"""Fill report_template.html with report/results.json -> report/index.html"""
import json

D = json.load(open("report/results.json"))
pf = D["policy_final"]
g, s = pf["greedy"], pf["sampled"]
best = D["polish"]["frames"]
gap = (g["frames"] - best) / best * 100
D["table"] = [
    dict(method="<b>Go-Explore + frame polish</b>", compute=f"{D['ge']['minutes']:.0f} min explore + 25 min polish, 1 core",
         outcome="clear, 0 deaths", frames=best),
    dict(method="<b>Go-Explore → PPO</b> (neural policy, greedy)",
         compute=f"demo + {D['ppo_demo_bc']['steps'] / 1e6:.0f}M PPO steps ({D['ppo_demo_bc']['minutes']:.0f} min)",
         outcome=f"clear, 0 deaths · {s['finished']}/{s['n']} sampled runs clear", frames=g["frames"]),
    dict(method="Go-Explore, seed 1", compute=f"{D['ge']['minutes']:.0f} min, {D['ge']['steps'] / 1e9:.1f}B sim steps",
         outcome="clear, 0 deaths", frames=D["ge"]["best_frames"]),
    dict(method="Go-Explore, seed 2", compute=f"{D['ge_s2']['minutes']:.0f} min, {D['ge_s2']['steps'] / 1e9:.1f}B sim steps",
         outcome="clear, 0 deaths", frames=D["ge_s2"]["best_frames"]),
    dict(method="Go-Explore, first clear", compute="8.6 s wall-clock, 3.4M sim steps", outcome="clear", frames=3390),
    dict(method="Beam-search planner (no learning)", compute="beam 1500 per room, from rest",
         outcome="clear", frames=sum(r["frames"] for r in D["beam"]) + 13 * 40),
    dict(method="PPO from scratch", compute=f"{D['ppo']['steps'] / 1e6:.0f}M steps ({D['ppo']['minutes']:.0f} min)",
         outcome="stuck in room 5 / 14", frames=None),
    dict(method="PPO + count bonus", compute=f"{D['ppo_count']['steps'] / 1e6:.0f}M steps ({D['ppo_count']['minutes']:.0f} min)",
         outcome="stuck in room 5 / 14", frames=None),
    dict(method="PQN from scratch", compute=f"{D['pqn']['steps'] / 1e6:.0f}M steps ({D['pqn']['minutes']:.0f} min)",
         outcome="stuck in room 3 / 14", frames=None),
]
D.pop("splits_best", None) if False else None
for k in ("ppo", "pqn", "ppo_count", "ppo_demo_bc", "ppo_demo"):
    for e in D[k]["evals"]:
        e.pop("sample_best", None)
D["policy_final"] = {"greedy": g, "sampled": s}

# learner bench (runs/sb3_bench/*.csv)
import glob, os
import pandas as pd
csvs = sorted(glob.glob("runs/sb3_bench/*.csv"))
if csvs:
    cur = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    names = {r["room"]: r["name"] for r in D["beam"]}
    beam = {r["room"]: r["frames"] for r in D["beam"]}
    ge_room = {}
    for r in sorted(cur["room"].unique()):
        p = f"runs/ge_room{r}/best.json"
        if os.path.exists(p):
            ge_room[int(r)] = json.load(open(p))["best_frames"] - 40
    order = {"time": 0, "shaped": 1, "time_restart": 2, "shaped_restart": 3, "shaped_backward": 4, "shaped_backward_1M": 5}
    rows = []
    for (room, mode), g in sorted(cur.groupby(["room", "mode"]), key=lambda kv: (kv[0][0], order.get(kv[0][1], 9))):
        row = dict(room=f"{int(room) + 1} {names[int(room)][4:].replace('_', ' ')}",
                   mode=mode.replace("_restart", " + restarts").replace("_backward_1M", " + backward curriculum, 1M steps").replace("_backward", " + backward curriculum"), steps=f"{int(g.steps.max()) // 1000}k",
                   ref=ge_room.get(int(room), beam[int(room)]))
        for algo, ga in g.groupby("algo"):
            per_seed = ga.groupby("seed").clear_frames.min()
            row[algo] = dict(seeds=int(per_seed.size), cleared=int(per_seed.notna().sum()),
                             best=(int(per_seed.min()) if per_seed.notna().any() else None))
        rows.append(row)
    D["bench"] = rows
html = open("scripts/report_template.html").read()
html = (html.replace("__POLICY_S__", f"{g['frames'] * 0.017:.3f}").replace("__POLICY_F__", str(g["frames"]))
        .replace("__POLICY_D__", str(g["deaths"])).replace("__POLICY_SAMPLE__", f"{s['finished']}/{s['n']} sampled runs clear")
        .replace("__POLICY_GAP__", f"{gap:.1f}% ({g['frames'] - best} frames)")
        .replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/")))
open("report/index.html", "w").write(html)
print("wrote report/index.html", len(html), "bytes")
