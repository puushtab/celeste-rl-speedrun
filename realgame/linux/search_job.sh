#!/bin/bash
#SBATCH --job-name=celeste-search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#
# Parallel chapter search on ONE node: one Steam client, N headless Celeste instances (each with
# its own port and save folder), then the searches chosen by strategy.sh.
# One node only, because a Steam account can run the game on one machine at a time.
#
#   cd <repo> && sbatch -p PARTITION [-c CPUS --mem=MEM -t TIME] realgame/linux/search_job.sh
#
# The job can be preempted and requeued: it then starts again from the top and the searches resume
# from what they saved in the output folder.
#
# Settings, passed with --export=ALL,N=16,HOURS=10,...
#   N               game instances (default: half of the Slurm CPUs, i.e. one per physical core)
#   HOURS           search time (default 10). Searches only check the clock between passes, so keep
#                   the job's time limit about 1.5 h above this.
#   OUT             output folder (default $OUT_BASE/<job id>, with OUT_BASE = $CELESTE_ROOT/runs)
#   BASE_PORT       port of instance 0 (default 32290); instance i uses BASE_PORT + i
#   LOGIN_WAIT_MIN  how long to wait for the Steam sign-in (default 30)
#   CELESTE_ROOT, CELESTE_BIND, CELESTE_DISPLAY   see incontainer.sh
#   CELESTE_REPO    repo folder (default: the folder sbatch was called from)
#   PY              Python to use (default <repo>/.venv/bin/python)
#   plus the settings of strategy.sh (COOP, SEARCH_ARGS, COOP_ARGS, SEED0)
#
# While the job runs:
#   touch <out>/stop-job         ends it cleanly (summary, Steam shutdown)
#   a script saved as <out>/next.sh is picked up within 20 s and run on the node, once

repo="${CELESTE_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
lin="$repo/realgame/linux"
[ -f "$repo/scripts/realgame_chapter.py" ] || { echo "Run sbatch from the repo root (or set CELESTE_REPO)."; exit 1; }
root="${CELESTE_ROOT:-$HOME/celeste}"
out="${OUT:-${OUT_BASE:-$root/runs}/${SLURM_JOB_ID:-manual}}"
mkdir -p "$out/logs"
cpus="${SLURM_CPUS_PER_TASK:-4}"
N="${N:-$(( cpus / 2 ))}"
[ "$N" -ge 1 ] || N=1
export HOURS="${HOURS:-10}" BASE_PORT="${BASE_PORT:-32290}" PY="${PY:-$repo/.venv/bin/python}"
export CELESTE_REPO="$repo" CELESTE_OUT="$out"
say() { echo "[$(date +%T)] $*"; }
finish() { touch "$root/steamhome/stop-session"; sleep 15; }

say "node $(hostname), $cpus CPUs, $N instances, $HOURS h of search, output in $out (start ${SLURM_RESTART_COUNT:-0})"
cd "$repo" || exit 1
[ -f "$out/stop-job" ] && mv "$out/stop-job" "$out/stop-job.old"

# 1. virtual display + Steam client
loginlog="$root/steamhome/.local/share/Steam/logs/steamui_login.txt"
n0=$(wc -l < "$loginlog" 2>/dev/null || echo 0)
"$lin/incontainer.sh" "$lin/steam_session.sh" > "$out/logs/session.txt" 2>&1 &
ok=0
told=0
for t in $(seq 1 $(( ${LOGIN_WAIT_MIN:-30} * 6 ))); do
    sleep 10
    [ "$(wc -l < "$loginlog" 2>/dev/null || echo 0)" -lt "$n0" ] && n0=0      # Steam rotated its log
    new="$(tail -n +$((n0 + 1)) "$loginlog" 2>/dev/null)"
    if grep -q 'SetLoginState: Success' <<< "$new"; then ok=1; break; fi
    if [ "$told" = 0 ] && [ "$t" -ge 9 ] && grep -q 'WaitingForCredentials' <<< "$new"; then
        told=1
        say "Steam is waiting for a login. On the login node run:  $lin/steam_login.sh ${SLURM_JOB_ID:-}"
    fi
done
if [ "$ok" != 1 ]; then
    say "Steam did not sign in within ${LOGIN_WAIT_MIN:-30} minutes; stopping. See $out/logs/session.txt"
    finish
    exit 1
fi
say "Steam is signed in"
sleep 10

# 2. the game instances, started a few seconds apart
for i in $(seq 0 $((N - 1))); do
    CELESTE_RL_PORT=$((BASE_PORT + i)) CELESTE_DATA="$root/instances/$i" \
        "$lin/incontainer.sh" "$lin/game_instance.sh" > "$out/logs/game_$i.txt" 2>&1 &
    sleep "${STAGGER:-5}"
done
: > "$out/instances.txt"
for i in $(seq 0 $((N - 1))); do
    for t in $(seq 1 60); do
        if grep -q "Listening on 127.0.0.1:$((BASE_PORT + i))" "$out/logs/game_$i.txt" 2>/dev/null; then
            echo $((BASE_PORT + i)) >> "$out/instances.txt"
            break
        fi
        sleep 3
    done
done
nup=$(wc -l < "$out/instances.txt")
say "$nup of $N instances have the bridge listening"
[ "$nup" -ge 1 ] || { say "no instance started; see $out/logs/game_*.txt"; finish; exit 1; }
sleep 20

# 3. the searches
bash "$lin/strategy.sh" >> "$out/logs/strategy.txt" 2>&1 &
say "searches started by strategy.sh; follow them with:  $PY scripts/realgame_collect.py $out"

# 4. stay up until the searches are over (or <out>/stop-job appears); run <out>/next.sh when it shows up
idle=0
while [ ! -f "$out/stop-job" ]; do
    if [ -f "$out/next.sh" ]; then
        ran="$out/logs/ran_$(date +%H%M%S).sh"
        mv "$out/next.sh" "$ran"
        say "running $ran"
        bash "$ran" >> "$out/logs/next.txt" 2>&1 &
    fi
    if pgrep -u "$USER" -f 'scripts/realgame_(chapter|parallel|gowu)\.py' > /dev/null; then idle=0; else idle=$((idle + 1)); fi
    [ "$idle" -ge 9 ] && { say "no search has been running for 3 minutes"; break; }
    sleep 20
done
say "ending"
PYTHONPATH="$repo" "$PY" scripts/realgame_collect.py "$out" | tee "$out/summary.txt"
finish
