# Hard PS hang on the KV260: the PSU debug target is gone (DAP: AXI AP transaction error), so `rst -system` cannot
# be used. A system reset (rst -srst) restarts Linux but leaves the DAP in error, and then the CSU pcap_ctrl register
# cannot be written for the SEM controller. A power-on reset from the PS TAP restores both, without an operator.
connect
after 1000
targets -set -filter {name =~ "PS TAP"}
rst -por
after 4000
puts [targets]
disconnect
