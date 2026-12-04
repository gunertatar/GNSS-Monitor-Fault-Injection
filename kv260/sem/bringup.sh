#!/bin/bash
# Load the gnss_semu overlay on the KV260, hand ICAP to the SEM controller and wait for observation.
IP=${KV260_IP:-192.168.1.10}; B=root@$IP; X=/tools/Xilinx/Vitis/2022.1/bin/xsct; H=$(dirname "$0")
ssh -o BatchMode=yes $B 'xmutil unloadapp >/dev/null 2>&1; sleep 1; xmutil loadapp gnss_semu | tail -1; cd /root/semu && python3 -c "import semu; semu.W(semu.G,8,0x2000)"'
timeout 120 $X $H/jtag_icap_clk.tcl 2>&1 | grep -E "PCAP|rror"; pkill -f "[h]w_server"
ssh -o BatchMode=yes $B 'cd /root/semu && python3 -c "
import semu,time
t=time.time()
while time.time()-t<30 and not (semu.status()>>2)&1: time.sleep(0.2)
print(\"status\",hex(semu.status()),\"after %.1fs\"%(time.time()-t))"; grep -E "pl0_ref |pl1_ref " /sys/kernel/debug/clk/clk_summary | awk "{print \$1,\$5}"'
