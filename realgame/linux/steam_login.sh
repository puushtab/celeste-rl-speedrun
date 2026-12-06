#!/bin/bash
# Run this yourself on the login node when a job says Steam is waiting for a login.
# It attaches to your running celeste job and asks for the account name, password and Steam Guard code.
#   realgame/linux/steam_login.sh [JOBID]
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
job="${1:-$(squeue -u "$USER" -h -t RUNNING -o '%i %j' | awk '$2 ~ /^celeste/ {print $1}' | tail -n 1)}"
[ -n "$job" ] || { echo "No running job named celeste-* (check: squeue -u $USER)."; exit 1; }
exec srun --jobid="$job" --overlap --pty bash -lc "'$here/incontainer.sh' '$here/steam_type_login.sh'"
