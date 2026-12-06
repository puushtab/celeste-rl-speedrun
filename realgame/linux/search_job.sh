#!/bin/bash
#SBATCH --job-name=celeste-search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#
# Parallel chapter search on ONE node: one Steam client, N headless Celeste instances (each with
# its own port and save folder) and N independent searches with different seeds.
# One node only, because a Steam account can run the game on one machine at a time.
#
#   cd <repo> && sbatch -p PARTITION [-c CORES --mem=MEM -t TIME] realgame/linux/search_job.sh
#
# Settings, passed with --export=ALL,N=16,HOURS=10,...
#   N               game instances (default: 2/3 of the cores; one instance uses about 1.3 cores)
#   HOURS           search time per instance (default 10). The search only checks the clock between
#                   passes, so keep the job's time limit about 1.5 h above this.
#   OUT             output folder (default $OUT_BASE/<job id>, with OUT_BASE = $CELESTE_ROOT/runs)
#   SEARCH_ARGS     arguments for scripts/realgame_chapter.py (default: fixed chapter 1 route,
#                   seeded from report/realgame/results/chapter1_best.json)
#   SEED0           seed of instance 0 (default 1000); instance i uses SEED0 + 1000 * i
#   BASE_PORT       port of instance 0 (default 32290); instance i uses BASE_PORT + i
#   LOGIN_WAIT_MIN  how long to wait for the Steam sign-in (default 30)
#   CELESTE_ROOT, CELESTE_BIND, CELESTE_DISPLAY   see incontainer.sh
#   CELESTE_REPO    repo folder (default: the folder sbatch was called from)
#   PY              Python to use (default <repo>/.venv/bin/python)

repo="${CELESTE_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
lin="$repo/realgame/linux"
[ -f "$repo/scripts/realgame_chapter.py" ] || { echo "Run sbatch from the repo root (or set CELESTE_REPO)."; exit 1; }
root="${CELESTE_ROOT:-$HOME/celeste}"
out="${OUT:-${OUT_BASE:-$root/runs}/${SLURM_JOB_ID:-manual}}"
mkdir -p "$out/logs"
cpus="${SLURM_CPUS_PER_TASK:-4}"
N="${N:-$(( cpus * 2 / 3 ))}"
[ "$N" -ge 1 ] || N=1
HOURS="${HOURS:-10}"
SEED0="${SEED0:-1000}"
BASE_PORT="${BASE_PORT:-32290}"
py="${PY:-$repo/.venv/bin/python}"
route="1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end"
SEARCH_ARGS="${SEARCH_ARGS:---route $route --seed_from report/realgame/results/chapter1_best.json}"
say() { echo "[$(date +%T)] $*"; }
finish() { touch "$root/steamhome/stop-session"; sleep 15; }

say "node $(hostname), $cpus cores, $N instances, $HOURS h of search each, output in $out"
cd "$repo" || exit 1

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
    sleep "${STAGGER:-6}"
done
up=""
for i in $(seq 0 $((N - 1))); do
    for t in $(seq 1 60); do
        grep -q "Listening on 127.0.0.1:$((BASE_PORT + i))" "$out/logs/game_$i.txt" 2>/dev/null && { up="$up $i"; break; }
        sleep 3
    done
done
say "instances with the bridge listening:${up:- none}"
[ -n "$up" ] || { say "no instance started; see $out/logs/game_*.txt"; finish; exit 1; }
sleep 20

# 3. one search per instance
pids=""
for i in $up; do
    CELESTE_RL_PORT=$((BASE_PORT + i)) PYTHONPATH="$repo" "$py" scripts/realgame_chapter.py --no_video \
        --hours "$HOURS" --seed $((SEED0 + 1000 * i)) --out "$out/inst_$i" $SEARCH_ARGS \
        > "$out/logs/search_$i.txt" 2>&1 &
    pids="$pids $!"
done
say "searches running; follow them with:  tail -n 3 $out/inst_*/log.txt"
wait $pids
say "all searches ended"
PYTHONPATH="$repo" "$py" scripts/realgame_collect.py "$out" | tee "$out/summary.txt"
finish
