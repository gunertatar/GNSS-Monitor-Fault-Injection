# PYNQ-Z1 system reset through the on-board USB-JTAG (works when the processor and its debug port are stalled
# by a locked AXI transaction). SRST, then release both cores from the reset vector catch.
connect
targets -set -filter {name =~ "APU*" || name =~ "DAP*"}
rst -srst
after 2000
foreach c {"*#0*" "*#1*"} { catch {targets -set -filter [list name =~ $c]; con} }
after 1000
catch {puts [targets]}
disconnect
puts JTAG_SRST_DONE
