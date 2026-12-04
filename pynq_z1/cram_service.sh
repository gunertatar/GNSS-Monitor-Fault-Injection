#!/bin/bash
# started by cram.service at boot (and once by hand): runs / resumes the CRAM campaign, then the rest of
# the parameter-fault board jobs (the board does one thing at a time)
cd /root/sem || exit 0
[ -f ACTIVE ] || exit 0
echo "start $(date)" >> boots.log
. /etc/profile.d/pynq_venv.sh
. /etc/profile.d/xrt_setup.sh
if [ ! -f out/DONE ] && [ ! -f out/ERROR ]; then
    PYTHONUNBUFFERED=1 python3 pynq_cram.py targets.txt out $(cat thresholds.txt) >> cram.log 2>&1 || exit 1
fi
[ -f out/DONE ] || exit 0
cd /root/fi
if [ ! -f pf/REST_DONE ]; then
    awk 'NR==FNR {done[$1]=1; next} !($1 in done)' pf.log pf/jobs.txt > pf/jobs_rest.txt
    FI_SEM_DIR=/root/sem PYTHONUNBUFFERED=1 python3 pynq_fi.py pf/jobs_rest.txt pf/out 600 >> pf.log 2>&1 && touch pf/REST_DONE
fi
