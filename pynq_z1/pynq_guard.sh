#!/bin/bash
# PC-side guard of the PYNQ-Z1 campaign: if the board does not answer ping for 4 min, or the campaign CSV does
# not grow for 15 min while the service should be running, reset the board through USB-JTAG (SRST).
# At most 3 resets in a row without progress; log: experiments/board_pynq/jtag_resets.log
R=$(cd "$(dirname "$0")" && pwd)
LOG=$R/jtag_resets.log
IP=${PYNQ_IP:-192.168.2.99}; B=root@$IP
lastn=-1; lastchg=$(date +%s); lastping=$(date +%s); fails=0
reset_board() {
  echo "$(date '+%F %T') JTAG SRST ($1), last rows $lastn" >> $LOG
  (source /tools/Xilinx/Vivado/2022.1/settings64.sh; timeout 120 xsct $R/jtag_srst.tcl >> $LOG 2>&1)
  pkill -f "[h]w_server"
  fails=$((fails+1)); now=$(date +%s); lastchg=$now; lastping=$now
  sleep 240
}
while true; do
  st=$(timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=6 $B 'cd /root/sem/out; if [ -f DONE ]; then echo DONE; elif [ -f ERROR ]; then echo ERROR; else wc -l < cram.csv; fi' 2>/dev/null)
  now=$(date +%s)
  if [ "$st" = DONE ] || [ "$st" = ERROR ]; then echo "$(date '+%F %T') campaign $st, guard stops" >> $LOG; exit 0; fi
  if ping -c1 -W3 $IP >/dev/null 2>&1; then lastping=$now; fi
  if [ -n "$st" ] && [ "$st" != "$lastn" ]; then lastn=$st; lastchg=$now; fails=0; fi
  if [ $fails -ge 3 ]; then echo "$(date '+%F %T') 3 resets without progress, guard stops" >> $LOG; exit 1; fi
  if [ $((now-lastping)) -gt 240 ]; then reset_board "no ping for $((now-lastping)) s"; continue; fi
  if [ $((now-lastchg)) -gt 900 ]; then reset_board "no new row for $((now-lastchg)) s"; continue; fi
  sleep 30
done
