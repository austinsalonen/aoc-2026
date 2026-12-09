#!/usr/bin/env bash
# Watch day06.py and re-run it whenever it changes.
# Usage: ./watch.sh            (Ctrl-C to stop)
set -u
cd "$(dirname "$0")"

FILE=day06.py

run() {
    clear
    printf '\033[1;34m[%s] running %s\033[0m\n' "$(date +%T)" "$FILE"
    python3 "$FILE"
    local rc=$?
    if [ $rc -eq 0 ]; then
        printf '\033[1;32m[ok]\033[0m\n'
    else
        printf '\033[1;31m[exit %d]\033[0m\n' "$rc"
    fi
}

run
# Watch the directory, not the file: editors that save via rename (vim, VS Code)
# replace the inode and a per-file watch would silently stop firing.
while inotifywait -q -q -e close_write,moved_to,create --include "$FILE" .; do
    sleep 0.1   # let the editor finish writing
    run
done
