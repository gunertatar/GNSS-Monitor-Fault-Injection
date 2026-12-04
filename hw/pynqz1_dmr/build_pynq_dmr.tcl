# PYNQ-Z1 overlay with the selective-duplication kernel (v6dmr); copy of the GNSS-monitor overlay build, -jobs 2.
# usage: vivado -mode batch -source build_pynq.tcl -tclargs <unzipped_ip_dir>
# outputs: gnss.bit, gnss.hwh (PYNQ overlay), reports/ (post-route utilisation and timing)
set ipdir [lindex $argv 0]
set here [file normalize [file dirname [info script]]]
cd $here
create_project gnss_pynq_dmr ./prj -part xc7z020clg400-1 -force
set_property BOARD_PART www.digilentinc.com:pynq-z1:part0:1.0 [current_project]
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog
create_bd_design "gnss"
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100}] $ps
set k [create_bd_cell -type ip -vlnv xilinx.com:hls:gnss_monitor:1.0 gnss_monitor_0]
# control registers on GP0, both AXI masters of the kernel on HP0 (64-bit), one 100-MHz clock domain
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps7/M_AXI_GP0} Slave {/gnss_monitor_0/s_axi_control} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins gnss_monitor_0/s_axi_control]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem0} Slave {/ps7/S_AXI_HP0} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem1} Slave {/ps7/S_AXI_HP0} ddr_seg {Auto} intc_ip {/axi_mem_intercon} master_apm {0}} \
    [get_bd_intf_pins gnss_monitor_0/m_axi_gmem1]
assign_bd_address
validate_bd_design
save_bd_design
make_wrapper -files [get_files gnss.bd] -top
add_files -norecurse [glob ./prj/gnss_pynq_dmr.gen/sources_1/bd/gnss/hdl/gnss_wrapper.v]
set_property top gnss_wrapper [current_fileset]
update_compile_order -fileset sources_1
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
open_run impl_1
file mkdir reports
report_utilization -file reports/utilization_routed.rpt
report_utilization -hierarchical -file reports/utilization_routed_hier.rpt
report_timing_summary -file reports/timing_summary_routed.rpt
file copy -force ./prj/gnss_pynq_dmr.runs/impl_1/gnss_wrapper.bit ./gnss.bit
file copy -force ./prj/gnss_pynq_dmr.gen/sources_1/bd/gnss/hw_handoff/gnss.hwh ./gnss.hwh
puts "PYNQ DMR BUILD DONE"
