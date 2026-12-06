#!/bin/bash
# Inside the container: save a PNG of the virtual display (to see what Steam or the game shows).
out="${1:-$HOME/now.png}"
xwd -root -silent > "$HOME/.shot.xwd" && convert "xwd:$HOME/.shot.xwd" "$out" && rm -f "$HOME/.shot.xwd" && echo "$out"
