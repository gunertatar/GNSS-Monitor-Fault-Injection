# KV260: give the configuration port to the PL ICAP (CSU pcap_ctrl.pcap_pr = 0) and set PL0 to 250 MHz
# (CRL_APB PL0_REF_CTRL: IOPLL 1500 MHz / 6). Both registers are secure-only from Linux, so this runs over JTAG.
connect
targets -set -filter {name == "PSU"}
mwr -force 0xFF5E00C0 0x01010600
mwr -force 0xFFCA3008 0
puts "PL0_REF_CTRL=[format %08X [mrd -force -value 0xFF5E00C0]] PCAP_CTRL=[mrd -force -value 0xFFCA3008]"
disconnect
