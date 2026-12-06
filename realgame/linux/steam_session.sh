#!/bin/bash
# Inside the container: start the virtual display (Xvfb, software OpenGL) and the Steam client,
# then stay up until $HOME/stop-session appears. Steam's output goes to $HOME/steam_stdout.txt.
cd "$HOME"
export STEAM_ZENITY=zenity LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe SDL_AUDIODRIVER=dummy
rm -f "$HOME/stop-session"
touch "$XAUTHORITY"
xauth add "$DISPLAY" . "$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')" 2>/dev/null
Xvfb "$DISPLAY" -screen 0 1280x800x24 -nolisten tcp -auth "$XAUTHORITY" &
xpid=$!
sleep 2
kill -0 "$xpid" 2>/dev/null || { echo "Xvfb did not start on $DISPLAY (display already in use?)"; exit 1; }
steam -cef-disable-gpu > "$HOME/steam_stdout.txt" 2>&1 &
while [ ! -f "$HOME/stop-session" ]; do sleep 5; done
steam -shutdown > /dev/null 2>&1
sleep 8
kill "$xpid" 2>/dev/null
rm -f "$HOME/stop-session"
