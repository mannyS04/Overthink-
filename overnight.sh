#!/bin/bash
# Finish night 1 (restarting it if it stops), build the table, then run the final
# test twice with different planner seeds. Safe to start again after a reboot.
cd "$(dirname "$0")" || exit 1
exec 9> results/overnight.lock
flock -n 9 || { echo "already running"; exit 1; }
[ -n "$1" ] && tail --pid="$1" -f /dev/null

stage() {                       # run a stage, and pick it up again if it stops
    for try in $(seq 10); do
        echo "$(date '+%H:%M') start: $*"
        python3 -u table_experiment.py "$@" >> "results/${1}${2}.log" 2>&1 9>&- && return 0
        echo "$(date '+%H:%M') stopped early: $* (try $try)"
        sleep 20
    done
    echo "gave up on: $*"; exit 1
}
stage collect
python3 table_experiment.py build > results/table.txt || { echo "table not built"; exit 1; }
cat results/table.txt
stage test 0
stage test 1
python3 table_experiment.py report | tee results/test_report.txt
echo "$(date '+%H:%M') all finished"
