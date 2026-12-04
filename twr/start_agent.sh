#!/bin/sh
# Start twr/batch.py detached, as a launchd agent of this user, from the copy of the suite this script is in. The
# agent's script, plist and output are written in <launchd folder> and bootstrapped from there; nothing is written
# under the user's Library.
#
#   PYTHON=<interpreter> sh twr/start_agent.sh <label> <launchd folder> -- <batch.py arguments>
#
# Stop:     launchctl bootout gui/$(id -u)/<label>   (the batch and the runs it started end; a run cut short has no
#           card and is run again whole on the next start)
# Continue: run the same command again; every run already scored is skipped.
# With TWR_AGENT_DRY=1 the files are written and checked, and nothing is started.
set -eu
LABEL="$1"; LD="$2"; shift 2
[ "${1:-}" = "--" ] && shift
HERE=$(cd "$(dirname "$0")" && pwd)
PY="${PYTHON:-python3}"
mkdir -p "$LD"
W="$LD/$LABEL.sh"
{
  echo '#!/bin/sh'
  echo 'export PYTHONDONTWRITEBYTECODE=1'
  printf "exec '%s' -B '%s'" "$PY" "$HERE/batch.py"
  for x in "$@"; do printf " '%s'" "$x"; done
  echo
} > "$W"
PL="$LD/$LABEL.plist"
cat > "$PL" <<EOP
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$LABEL</string>
<key>ProgramArguments</key><array><string>/bin/sh</string><string>$W</string></array>
<key>ProcessType</key><string>Interactive</string>
<key>RunAtLoad</key><true/>
<key>StandardOutPath</key><string>$LD/$LABEL.out</string>
<key>StandardErrorPath</key><string>$LD/$LABEL.out</string>
</dict></plist>
EOP
plutil -lint "$PL" >/dev/null
if [ "${TWR_AGENT_DRY:-}" = "1" ]; then
  echo "written $LABEL (not started)"
  exit 0
fi
DOM="gui/$(id -u)"
launchctl bootout "$DOM/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOM" "$PL"
echo "started $LABEL"
