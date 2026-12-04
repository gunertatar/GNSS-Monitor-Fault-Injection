#!/bin/bash
# PC-side guard for the KV260 CRAM campaign (scripts/kv_cram.py on the board).
# Loop: load the overlay and hand the ICAP to the SEM controller (bringup.sh), run the campaign until it
# exits. Exit 3 = the design must be reloaded (normal); any other exit or a lost connection: if the board
# does not answer, reset it over JTAG (no power cycle) and go on. The board script resumes from its CSV and
# records the injection in pending.txt as system_reset.
# usage: kv_guard.sh <targets on board> <out dir on board>
E=$(cd "$(dirname "$0")" && pwd); IP=${KV260_IP:-192.168.1.10}; B=root@$IP; X=/tools/Xilinx/Vitis/2022.1/bin/xsct
TG=${1:-targets.txt}; OUT=${2:-out}; LOG=$E/guard_${OUT}.log; fails=0
up() { for i in $(seq 1 60); do ping -c1 -W2 $IP >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
jreset() {   # system reset over JTAG; if the PSU debug target is gone (hard PS hang), power-on reset from the PS TAP
  echo "$(date '+%F %T') JTAG reset" >> $LOG
  o=$(timeout 150 $X $E/jtag_reset.tcl 2>&1); echo "$o" >> $LOG
  if echo "$o" | grep -q "no targets found"; then
    pkill -f "[h]w_server"; sleep 2; echo "$(date '+%F %T') JTAG power-on reset from PS TAP" >> $LOG
    timeout 150 $X $E/jtag_srst.tcl >> $LOG 2>&1
  fi
  pkill -f "[h]w_server"; sleep 25; up; sleep 20; }
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 $B "test -f /root/semu/$OUT/DONE" 2>/dev/null; then echo "$(date '+%F %T') DONE" >> $LOG; break; fi
  if ! up; then jreset; fi
  $E/bringup.sh >> $LOG 2>&1
  ok=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $B 'cd /root/semu && python3 -c "import semu;print((semu.status()>>2)&1)"' 2>/dev/null)
  if [ "$ok" != "1" ]; then echo "$(date '+%F %T') SEM not observing after bring-up ($ok)" >> $LOG; jreset; fails=$((fails+1)); [ $fails -gt 20 ] && break; continue; fi
  n0=$(ssh -o BatchMode=yes $B "wc -l < /root/semu/$OUT/cram.csv 2>/dev/null || echo 0")
  ssh -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 $B \
     "cd /root/semu && PYTHONUNBUFFERED=1 python3 kv_cram.py $TG $OUT \$(cat thresholds.txt) >> $OUT.run.log 2>&1"
  rc=$?
  n1=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $B "wc -l < /root/semu/$OUT/cram.csv 2>/dev/null || echo 0" 2>/dev/null)
  echo "$(date '+%F %T') rc=$rc rows $n0 -> $n1" >> $LOG
  rsync -a -e "ssh -o BatchMode=yes" $B:/root/semu/$OUT/ $E/$OUT/ 2>/dev/null
  if [ "$rc" = "3" ] && ssh -o BatchMode=yes $B "tail -1 /root/semu/$OUT/reload.txt" 2>/dev/null | grep -qE "fault-free run differs|no answer at start"; then
    # an overlay reload did not restore the kernel (wrong fault-free logits or no answer): a hang left PS-side state stale
    echo "$(date '+%F %T') kernel not restored by reload -> JTAG reset" >> $LOG; jreset
    [ "${n1:-0}" = "${n0:-0}" ] && fails=$((fails+1)); [ $fails -gt 20 ] && break; continue
  fi
  if [ "$rc" = "3" ] || [ "$rc" = "0" ]; then fails=0; continue; fi
  if ! ping -c1 -W2 $IP >/dev/null 2>&1; then jreset; fi
  if [ "${n1:-0}" = "${n0:-0}" ]; then fails=$((fails+1)); else fails=0; fi
  [ $fails -gt 20 ] && { echo "$(date '+%F %T') too many failures, stop" >> $LOG; break; }
done
