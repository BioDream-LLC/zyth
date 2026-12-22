#!/bin/bash
# run.sh's comparison on Windows, started from WSL (Windows programs run from the WSL shell):
# the Windows zyth.exe as the server pinned to cores 0-3 (or 0), the load client (load.cpp built
# for Windows, see its header) pinned to cores 8-15, both on the Windows side over 127.0.0.1.
# usage: WIN=/mnt/c/somewhere ZYTH_EXE=path/zyth.exe LOAD_EXE=path/load.exe run_windows.sh echo|fanout CONNS SECONDS CORES
# SERVERS: "zyth" (event loops, IOCP through mio) and/or "zyth-threads" (a thread per connection)
mode=$1 conns=$2 secs=$3 cores=${4:-4}
aff=$([ "$cores" = 1 ] && echo 0x1 || echo 0xF)
win=${WIN:?a folder under /mnt/c to copy the programs to}
here="$(cd "$(dirname "$0")" && pwd)"
cp "${ZYTH_EXE:?}" "$win/zyth.exe"; cp "${LOAD_EXE:?}" "$win/load.exe"; cp "$here/zyth_server.zyth" "$win/"
wdir=$(wslpath -w "$win")
ps() { powershell.exe -NoProfile -Command "$1" | tr -d '\r'; }
for s in ${SERVERS:-zyth zyth-threads}; do
  io=$([ $s = zyth-threads ] && echo threads || echo auto)
  pid=$(ps "\$env:ZT_PORT='9100'; \$env:ZYTH_NET_IO='$io'; \$env:ZYTH_THREADS='$cores'; \$env:ZYTH_TASK_THREADS='$cores'; \$env:ZYTH_NET_LOOPS='$cores'; \$p = Start-Process -FilePath '$wdir\\zyth.exe' -ArgumentList 'run','zyth_server.zyth' -WorkingDirectory '$wdir' -WindowStyle Hidden -PassThru; \$p.ProcessorAffinity = $aff; \$p.Id")
  sleep 3
  r=$(ps "\$p = Start-Process -FilePath '$wdir\\load.exe' -ArgumentList '$mode','127.0.0.1','9100','$conns','$secs','8' -WorkingDirectory '$wdir' -NoNewWindow -PassThru -RedirectStandardOutput '$wdir\\load.out'; \$p.ProcessorAffinity = 0xFF00; \$p.WaitForExit(); Get-Content '$wdir\\load.out'")
  printf "%-6s %-12s %6s conns %s cores  %s\n" $mode $s $conns $cores "$r"
  ps "Stop-Process -Id $pid -Force" >/dev/null 2>&1; sleep 1
done
