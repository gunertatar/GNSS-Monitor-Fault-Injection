# KV260 recovery without a power cycle: full system reset over JTAG (PS and PL), then release core 0.
connect
targets -set -filter {name == "PSU"}
rst -system
after 2000
catch {targets -set -filter {name == "Cortex-A53 #0"}; con}
disconnect
