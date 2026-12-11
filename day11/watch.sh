#!/usr/bin/env bash
# Re-run day10.py every time it is saved.
#   ./watch.sh            runs: python3 day10.py
#   ./watch.sh day10.test runs: python3 day10.py day10.test
# Extra arguments are passed straight through to day10.py.  Ctrl-C to stop.
set -u

cd "$(dirname "$0")" || exit 1
TARGET=day11.py

run() {
    clear
    printf '\e[1;34m== %s  python3 %s %s ==\e[0m\n' "$(date +%T)" "$TARGET" "$*"
    local start=$SECONDS
    python3 "$TARGET" "$@"
    local rc=$?
    if [ $rc -eq 0 ]; then
        printf '\e[1;32m== ok (%ds) ==\e[0m\n' $((SECONDS - start))
    else
        printf '\e[1;31m== exit %d (%ds) ==\e[0m\n' "$rc" $((SECONDS - start))
    fi
}

[ -f "$TARGET" ] && run "$@" || echo "waiting for $TARGET to appear..."

if command -v inotifywait >/dev/null; then
    # Watch the directory, not the file: vim and friends save by writing a temp
    # file and renaming it over the original, which would orphan a file watch.
    inotifywait -m -q -e close_write -e moved_to -e create --format '%f' . |
    while read -r name; do
        [ "$name" = "$TARGET" ] || continue
        # Swallow the burst of events one save can produce.
        while read -r -t 0.2 _; do :; done
        run "$@"
    done
else
    echo "inotifywait not found; polling mtime instead"
    last=$(stat -c %Y "$TARGET" 2>/dev/null || echo 0)
    while sleep 0.5; do
        now=$(stat -c %Y "$TARGET" 2>/dev/null || echo 0)
        if [ "$now" != "$last" ]; then
            last=$now
            run "$@"
        fi
    done
fi
