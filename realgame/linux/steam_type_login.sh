#!/bin/bash
# Inside the container: type a Steam login into the headless sign-in window.
# The password is read without echo, sent to the window through a pipe and never written to disk.
if ! xwininfo -root -tree 2>/dev/null | grep -q "Sign in to Steam"; then
    echo "No Steam sign-in window on $DISPLAY (already signed in, or Steam is still starting)."
    exit 1
fi
read -r -p "Steam account name: " u
read -r -s -p "Password (not shown, not stored): " p; echo
xdotool mousemove 520 320 click 1; sleep 0.3; xdotool key ctrl+a
printf %s "$u" | xdotool type --delay 40 --file -
xdotool mousemove 520 394 click 1; sleep 0.3; xdotool key ctrl+a
printf %s "$p" | xdotool type --delay 40 --file -
unset p
xdotool key Return
echo "Submitted. If you use the Steam mobile app, approve the sign-in on your phone now."
read -r -p "If Steam asks for a code (email or authenticator), type it here; otherwise press Enter: " c
if [ -n "$c" ]; then printf %s "$c" | xdotool type --delay 80 --file -; fi
sleep 8
tail -n 3 "$HOME/.local/share/Steam/logs/steamui_login.txt" | cut -c1-160
