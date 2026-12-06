#!/bin/bash
# Inside the container, next to a signed-in Steam client: start one headless Celeste instance.
#   CELESTE_RL_PORT  port of the bridge mod (default 32290)
#   CELESTE_DATA     if set, used as XDG_DATA_HOME so this instance has its own save folder
game="$CELESTE_ROOT/game"
export CELESTE_RL_PORT="${CELESTE_RL_PORT:-32290}"
if [ -n "${CELESTE_DATA:-}" ]; then mkdir -p "$CELESTE_DATA"; export XDG_DATA_HOME="$CELESTE_DATA"; fi
export SDL_VIDEODRIVER=x11 SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe FNA3D_FORCE_DRIVER=OpenGL
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
[ -f "$game/steam_appid.txt" ] || echo 504230 > "$game/steam_appid.txt"
cd "$game" && exec ./Celeste "$@"
