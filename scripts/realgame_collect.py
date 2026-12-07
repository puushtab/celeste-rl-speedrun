"""Summary of a parallel chapter search (realgame/linux/search_job.sh): one line per instance,
then the best verified run. Reads best.json and log.txt in <out>/coop_* and <out>/inst_*.

    python scripts/realgame_collect.py <out> [--copy_best DIR]
"""
import argparse
import glob
import json
import os
import re
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--copy_best", default=None, help="copy the best instance's best.json and best.tas here")
    a = ap.parse_args()

    rows = []
    dirs = glob.glob(os.path.join(a.out, "coop_*")) + glob.glob(os.path.join(a.out, "inst_*"))
    for d in sorted(dirs, key=lambda p: (os.path.basename(p).split("_")[0], int(p.rsplit("_", 1)[1]))):
        log = os.path.join(d, "log.txt")
        lines = open(log).read().splitlines() if os.path.exists(log) else []
        passes = sum(1 for l in lines if "=== pass" in l)
        rooms, frames = 0, 0
        for l in reversed(lines):      # progress in the current pass
            if "=== pass" in l:
                break
            m = re.search(r"\]\s+best: (\d+) frames", l)
            if m:
                rooms += 1
                frames += int(m.group(1))
        best = None
        if os.path.exists(os.path.join(d, "best.json")):
            best = json.load(open(os.path.join(d, "best.json")))
        rows.append((d, passes, rooms, best))
        if best:
            print(f"{os.path.basename(d):>8}: pass {passes}, {rooms:2d} rooms done in it ({frames} frames in them); "
                  f"best {best['frames']} frames, chapter timer {best['chapter_time']} s, deaths {best['deaths']}")
        else:
            print(f"{os.path.basename(d):>8}: pass {passes}, {rooms:2d} rooms done in it ({frames} frames in them); "
                  f"no verified full run yet")
    done = [r for r in rows if r[3]]
    if not done:
        print("no verified full run in", a.out)
        return
    # fastest by the chapter timer (what a chapter time is), then by frames played
    d, _, _, best = min(done, key=lambda r: (r[3].get("chapter_time") or 1e9, r[3]["frames"]))
    print(f"BEST: {best['frames']} frames, chapter timer {best['chapter_time']} s, in {d}")
    if a.copy_best:
        os.makedirs(a.copy_best, exist_ok=True)
        for f in ("best.json", "best.tas"):
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(a.copy_best, f))
        print("copied to", a.copy_best)


if __name__ == "__main__":
    main()
