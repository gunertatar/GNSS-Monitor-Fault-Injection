# Kria KV260 overlay for configuration-memory fault injection: the GNSS monitor kernel (HLS IP built for
# the XCK26, 300 MHz) plus the Soft Error Mitigation controller for UltraScale+ (sem_ultra v3.1, PG187)
# on a 100 MHz clock, its command port driven from the processor through AXI GPIO, its status read
# through AXI GPIO and its monitor port connected to an AXI UART Lite.
# usage: vivado -mode batch -source build_kv260_sem.tcl -tclargs <hls_ip_dir> <rtl_dir> <out_dir>
# outputs in <out_dir>: gnss_semu.bit, gnss_semu.hwh, gnss_semu.ebd/.ebc (essential bits), gnss_semu.ll,
#                       reports/
set ipdir [lindex $argv 0]
set rtl [lindex $argv 1]
set out [file normalize [lindex $argv 2]]
file mkdir $out/reports
set_param board.repoPaths [list /tools/Xilinx/Vivado/2022.1/data/xhub/boards/XilinxBoardStore/boards/Xilinx]
create_project gnss_semu ./prj -part xck26-sfvc784-2LV-c -force
set_property BOARD_PART xilinx.com:kv260_som:part0:1.3 [current_project]
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog
create_ip -name sem_ultra -vendor xilinx.com -library ip -version 3.1 -module_name semu_0
set_property -dict [list CONFIG.CLOCK_PERIOD {10000} CONFIG.MODE {mitigation_and_testing}] [get_ips semu_0]
generate_target all [get_ips semu_0]
add_files -norecurse [glob $rtl/*.v]
update_compile_order -fileset sources_1

create_bd_design "gnss_semu"
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.4 ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {250} \
    CONFIG.PSU__FPGA_PL1_ENABLE {1} CONFIG.PSU__CRL_APB__PL1_REF_CTRL__FREQMHZ {100}] $ps
set k [create_bd_cell -type ip -vlnv xilinx.com:hls:gnss_monitor:1.0 gnss_monitor_0]
set ginj [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 gpio_cmd]
set_property -dict [list CONFIG.C_ALL_OUTPUTS {1} CONFIG.C_GPIO_WIDTH {32} CONFIG.C_IS_DUAL {1} \
    CONFIG.C_ALL_OUTPUTS_2 {1} CONFIG.C_GPIO2_WIDTH {15}] $ginj
set gst [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 gpio_status]
set_property -dict [list CONFIG.C_ALL_INPUTS {1} CONFIG.C_GPIO_WIDTH {32}] $gst
set uart [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 sem_uart]
set_property -dict [list CONFIG.C_BAUDRATE {115200}] $uart
set sem [create_bd_cell -type module -reference semu_top semu_top_0]

# clocks: kernel and its memory path on pl_clk0 (300 MHz); control bus, I/O blocks and SEM on pl_clk1 (100 MHz)
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins gnss_monitor_0/ap_clk] [get_bd_pins ps/saxihp0_fpd_aclk]
connect_bd_net [get_bd_pins ps/pl_clk1] [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins gpio_cmd/s_axi_aclk] \
    [get_bd_pins gpio_status/s_axi_aclk] [get_bd_pins sem_uart/s_axi_aclk] [get_bd_pins semu_top_0/clk]
foreach s {gnss_monitor_0/s_axi_control gpio_cmd/S_AXI gpio_status/S_AXI sem_uart/S_AXI} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps/M_AXI_HPM0_FPD} Slave /$s ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}] \
        [get_bd_intf_pins $s]
}
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem0} Slave {/ps/S_AXI_HP0_FPD} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins ps/S_AXI_HP0_FPD]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem1} Slave {/ps/S_AXI_HP0_FPD} ddr_seg {Auto} intc_ip {/axi_mem_intercon} master_apm {0}} \
    [get_bd_intf_pins gnss_monitor_0/m_axi_gmem1]
connect_bd_net [get_bd_pins gpio_cmd/gpio_io_o] [get_bd_pins semu_top_0/cmd_lo]
connect_bd_net [get_bd_pins gpio_cmd/gpio2_io_o] [get_bd_pins semu_top_0/cmd_hi]
connect_bd_net [get_bd_pins semu_top_0/status] [get_bd_pins gpio_status/gpio_io_i]
connect_bd_net [get_bd_pins semu_top_0/monitor_tx] [get_bd_pins sem_uart/rx]
connect_bd_net [get_bd_pins sem_uart/tx] [get_bd_pins semu_top_0/monitor_rx]
assign_bd_address
validate_bd_design
save_bd_design
write_bd_tcl -force $out/gnss_semu_bd.tcl
make_wrapper -files [get_files gnss_semu.bd] -top
add_files -norecurse [glob ./prj/gnss_semu.gen/sources_1/bd/gnss_semu/hdl/gnss_semu_wrapper.v]
set_property top gnss_semu_wrapper [current_fileset]
update_compile_order -fileset sources_1

# constraints of the IP example design: asynchronous ICAP status inputs of the controller
set xdc $out/semu_constraints.xdc
set fh [open $xdc w]
foreach s {prerror prdone avail} {
    puts $fh "set_false_path -from \[get_pins -hierarchical -filter {NAME =~ */cfg_icape3/CLK}\] -to \[get_pins -hierarchical -filter {NAME =~ */controller_synchro_icap_$s/sync_a/D}\]"
}
close $fh
add_files -fileset constrs_1 -norecurse $xdc
set_property used_in_synthesis false [get_files $xdc]

set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step route_design -jobs 2
wait_on_run impl_1
open_run impl_1 -name impl_1
report_utilization -file $out/reports/utilization_routed.rpt
report_utilization -hierarchical -file $out/reports/utilization_routed_hier.rpt
report_timing_summary -file $out/reports/timing_summary_routed.rpt
report_power -file $out/reports/power_routed.rpt
set_property BITSTREAM.SEU.ESSENTIALBITS YES [current_design]
write_bitstream -force -logic_location_file $out/gnss_semu.bit
file copy -force ./prj/gnss_semu.gen/sources_1/bd/gnss_semu/hw_handoff/gnss_semu.hwh $out/gnss_semu.hwh
puts "SEMU BUILD DONE"
