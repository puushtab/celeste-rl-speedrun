#!/usr/bin/env bash
# Rebuild the bridge mod and restart Celeste (Windows, Git Bash). Waits until the bridge answers.
cd "$(dirname "$0")/.."
powershell -NoProfile -Command '$p=Get-Process Celeste -ErrorAction SilentlyContinue; if($p){ $p.CloseMainWindow() | Out-Null; if(-not $p.WaitForExit(15000)){ $p.Kill() } }'
sleep 8
powershell -NoProfile -ExecutionPolicy Bypass -File realgame/mod/build.ps1 || exit 1
for t in 1 2 3 4; do
  powershell -NoProfile -Command 'if(-not (Get-Process Celeste -ErrorAction SilentlyContinue)){ Start-Process -FilePath "C:\Program Files (x86)\Steam\steamapps\common\Celeste\Celeste.exe" -WorkingDirectory "C:\Program Files (x86)\Steam\steamapps\common\Celeste" }'
  for i in $(seq 1 12); do
    sleep 2
    if .venv/Scripts/python.exe -c "import socket;socket.create_connection(('127.0.0.1',32290),1).close()" 2>/dev/null; then sleep 5; echo "bridge up"; exit 0; fi
  done
done
echo "bridge did not come up"; exit 1
