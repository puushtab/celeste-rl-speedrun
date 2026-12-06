#!/bin/bash
# Runs a command inside the Steam + game container (celeste-steam.def). Host side.
#   CELESTE_ROOT     folder holding game/, container/celeste-steam.sif and steamhome/ (default ~/celeste)
#   CELESTE_DISPLAY  X display of the session (default :77)
#   CELESTE_BIND     extra comma-separated folders to make visible inside (a scratch folder, ...)
# Inside, the home folder is $CELESTE_ROOT/steamhome, so the Steam client never sees the real home.
# The unshare wrapper makes mounts private. Without it Steam cannot build its own sandbox and stops
# with "bwrap: Can't bind mount /oldroot/ on /newroot/".
# Paths are deliberately not resolved: on some nodes /home/<user> is a symlink, and Steam stores
# absolute paths under its home, so the same path string must be used on every node.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
root="${CELESTE_ROOT:-$HOME/celeste}"
if ! command -v apptainer >/dev/null 2>&1; then
    type module >/dev/null 2>&1 || source /etc/profile
    module load apptainer
fi
mkdir -p "$root/steamhome"
binds="$root,$repo${CELESTE_BIND:+,$CELESTE_BIND}"
export APPTAINERENV_DISPLAY="${CELESTE_DISPLAY:-:77}"
export APPTAINERENV_XAUTHORITY="$root/steamhome/.Xauthority-celeste"
export APPTAINERENV_CELESTE_ROOT="$root" APPTAINERENV_CELESTE_REPO="$repo"
exec apptainer exec --home "$root/steamhome" --bind "$binds" "$root/container/celeste-steam.sif" \
    unshare -U -m --map-current-user --propagation private "$@"
