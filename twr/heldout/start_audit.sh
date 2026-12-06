#!/bin/sh
# Write (and, only when asked, start) the MIMO TWR audit batch as a launchd agent of this user, from a frozen copy of
# the suite. The same agent as twr/start_agent.sh writes, with one addition: TWR_HELD_BACK=1 in the agent's
# environment, which twr/make_cases.py needs to write a held-back structure's cases (batch.py --held-back passes the
# flag to the problem maker only).
#
#   PYTHON=<interpreter> sh twr/heldout/start_audit.sh <frozen suite folder> <label> <launchd folder> -- <batch args>
#
# Without TWR_AUDIT_GO=1 the agent's script and plist are written and checked, and nothing is started: the audit
# starts only on Kevin's word. Stop: launchctl bootout gui/$(id -u)/<label>. Continue: run the same command again.
# Nobody reads the audit batch's cards, or counts outcomes from them, before the claims file is written and the
# independent auditor has the runs; batch.log and progress.json give counts of runs, never an outcome.
set -eu
SUITE="$1"; LABEL="$2"; LD="$3"; shift 3
[ "${1:-}" = "--" ] && shift
PY="${PYTHON:-python3}"
B="$SUITE/twr/batch.py"
[ -f "$B" ] || { echo "no twr/batch.py under $SUITE" >&2; exit 2; }
case " $* " in *" --held-back "*) ;; *) echo "the audit batch needs --held-back" >&2; exit 2;; esac
mkdir -p "$LD"
W="$LD/$LABEL.sh"
{
  echo '#!/bin/sh'
  echo 'export PYTHONDONTWRITEBYTECODE=1'
  echo 'export TWR_HELD_BACK=1'
  printf "exec '%s' -B '%s'" "$PY" "$B"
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
if [ "${TWR_AUDIT_GO:-}" != "1" ]; then
  echo "written $LABEL (not started; TWR_AUDIT_GO=1 starts it)"
  exit 0
fi
DOM="gui/$(id -u)"
launchctl bootout "$DOM/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOM" "$PL"
echo "started $LABEL"
