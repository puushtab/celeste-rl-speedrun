#!/bin/bash
# Builds CelesteRLBridge.dll with the dotnet SDK (8.0 or later) against the game's own DLLs
# and installs it into the game's Mods folder. Linux counterpart of build.ps1.
# Usage: realgame/mod/build.sh [GAME_DIR]     (default: $CELESTE_DIR, then ~/celeste/game)
# Set DOTNET to the dotnet binary if it is not on PATH. Close the game first.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
game="${1:-${CELESTE_DIR:-$HOME/celeste/game}}"
dotnet="${DOTNET:-dotnet}"
[ -f "$game/Celeste.dll" ] || { echo "No Celeste.dll in $game (is Everest installed?)" >&2; exit 1; }
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
"$dotnet" build "$here/CelesteRLBridge.csproj" -c Release -p:CelesteDir="$game" -v quiet
dst="$game/Mods/CelesteRLBridge"
mkdir -p "$dst"
cp "$here/bin/CelesteRLBridge.dll" "$here/CelesteRLBridge/everest.yaml" "$dst/"
echo "Installed to $dst"
