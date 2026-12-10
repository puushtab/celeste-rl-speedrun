#!/bin/bash
# Starts the searches of a job on the instances listed in $CELESTE_OUT/instances.txt (one port per
# line). Called by search_job.sh; also at every restart of a requeued job, so everything resumes.
#
#   COOP         sizes of the cooperative groups, comma-separated, e.g. "20,20". Each group is one
#                scripts/realgame_parallel.py: its instances work on the same room and share every
#                improvement, and each pass starts from the best verified run of the whole job.
#                Default: one group with all the instances. 0 = none.
#                The remaining instances each run an independent scripts/realgame_chapter.py.
#   SEARCH_ARGS  arguments of the independent searches (default: fixed chapter 1 route, seeded from
#                report/realgame/results/chapter1_best.json)
#   COOP_ARGS    extra arguments of the cooperative searches; COOP_ARGS_0, COOP_ARGS_1, ... for one group
#   COOP_SCRIPT_0, COOP_SCRIPT_1, ...   script of one group (default scripts/realgame_parallel.py), e.g.
#                scripts/realgame_gowu.py for two-room windows; it must take the same arguments
#   SEED0        seed of the first independent search (default 1000); the next ones add 1000 each
# A file $CELESTE_OUT/plan.env, if present, is sourced first: it can set any of these for the
# next (re)start without resubmitting the job.

repo="${CELESTE_REPO:?}"
out="${CELESTE_OUT:?}"
[ -f "$out/plan.env" ] && source "$out/plan.env"
py="${PY:-$repo/.venv/bin/python}"
route="1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end"
best="report/realgame/results/chapter1_best.json"
SEARCH_ARGS="${SEARCH_ARGS:---route $route --seed_from $best}"
SEED0="${SEED0:-1000}"
HOURS="${HOURS:-10}"
BASE_PORT="${BASE_PORT:-32290}"
cd "$repo" || exit 1
export PYTHONPATH="$repo"
mapfile -t ports < "$out/instances.txt"
n="${#ports[@]}"
IFS=, read -r -a groups <<< "${COOP:-$n}"
[ -f scripts/realgame_parallel.py ] || groups=()

used=0
g=0
for size in "${groups[@]}"; do
    [ "$size" -gt $((n - used)) ] && size=$((n - used))
    [ "$size" -ge 1 ] || continue
    list="$(IFS=,; echo "${ports[*]:$used:$size}")"
    own="COOP_ARGS_$g"
    scr="COOP_SCRIPT_$g"
    scr="${!scr:-scripts/realgame_parallel.py}"
    echo "[$(date +%T)] cooperative group $g ($scr): $size instances (ports $list) ${!own:-}"
    "$py" -u "$scr" --ports "$list" --hours "$HOURS" --route "$route" --seed_from "$best" \
        --seed $((100 * g)) --share "$out" --out "$out/coop_$g" ${COOP_ARGS:-} ${!own:-} > "$out/logs/coop_$g.txt" 2>&1 &
    used=$((used + size))
    g=$((g + 1))
done
k=0
for p in "${ports[@]:$used}"; do
    i=$((p - BASE_PORT))
    CELESTE_RL_PORT=$p "$py" -u scripts/realgame_chapter.py --no_video --hours "$HOURS" --seed $((SEED0 + 1000 * k)) \
        --out "$out/inst_$i" $SEARCH_ARGS > "$out/logs/search_$i.txt" 2>&1 &
    k=$((k + 1))
done
echo "[$(date +%T)] $n instances: $used in $g cooperative group(s), $k independent"
wait
echo "[$(date +%T)] all searches of this start have ended"
