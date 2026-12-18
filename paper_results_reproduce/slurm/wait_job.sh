#!/usr/bin/env bash
# ===========================================================================
# wait_job.sh -- wait until a Slurm job (or array) has left the queue for
# good.
#
#     bash wait_job.sh <job id> [expected file ...]
#
# "sbatch --wait" returns when a preempted job is requeued, and "squeue -j"
# fails with "Invalid job id" once the controller has purged a finished job;
# this script handles both and confirms the final state with sacct.  It polls
# once a minute.
#
# Exit status: 0 when every expected file exists, else 1.
# ===========================================================================
set -uo pipefail

JOB_ID="$1"
shift
echo "waiting for job $JOB_ID"
while true; do
    queue="$(squeue -j "$JOB_ID" -h -o %T 2>&1)"
    queue_status=$?
    if { [ "$queue_status" -eq 0 ] && [ -z "$queue" ]; } \
            || printf '%s' "$queue" | grep -q "Invalid job id"; then
        states="$(sacct -j "$JOB_ID" -X -n -o State 2>/dev/null | awk '{print $1}' \
            | sort | uniq -c | tr '\n' ' ')"
        case "$states" in
            "" | *PENDING* | *REQUEUED* | *RUNNING* | *RESIZING* | *SUSPENDED* | *REQUEUE*) ;;
            *)
                echo "job $JOB_ID left the queue; sacct states: $states"
                break
                ;;
        esac
    fi
    sleep 60
done

STATUS=0
for file in "$@"; do
    if [ -e "$file" ]; then
        echo "found $file"
    else
        echo "missing $file"
        STATUS=1
    fi
done
exit "$STATUS"
