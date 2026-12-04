# PYNQ-Z1 overlay for configuration-memory fault injection: the GNSS monitor kernel of build_pynq.tcl
# (unchanged HLS IP, same AXI connections, 100 MHz FCLK0) plus the Soft Error Mitigation controller
# (sem v4.1, PG036) with its error-injection port driven from the processor through AXI GPIO, its status
# read through AXI GPIO and its monitor port connected to an AXI UART Lite.
# usage: vivado -mode batch -source build_sem.tcl -tclargs <hls_ip_dir> <rtl_dir> <out_dir>
# outputs in <out_dir>: gnss_sem.bit, gnss_sem.hwh, gnss_sem.ebd/.ebc (essential bits), gnss_sem.ll
#                       (logic location), reports/
set ipdir [lindex $argv 0]
set rtl [lindex $argv 1]
set out [file normalize [lindex $argv 2]]
file mkdir $out/reports
create_project gnss_sem ./prj -part xc7z020clg400-1 -force
set_property BOARD_PART www.digilentinc.com:pynq-z1:part0:1.0 [current_project]
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog
create_ip -name sem -vendor xilinx.com -library ip -version 4.1 -module_name sem_0
set_property -dict [list CONFIG.CLOCK_FREQ {100} CONFIG.ENABLE_INJECTION {true} CONFIG.INJECTION_SHIM {pins} \
    CONFIG.ENABLE_CORRECTION {true} CONFIG.CORRECTION_METHOD {repair} CONFIG.ENABLE_CLASSIFICATION {false}] [get_ips sem_0]
generate_target all [get_ips sem_0]
add_files -norecurse [glob $rtl/*.v]
update_compile_order -fileset sources_1

create_bd_design "gnss_sem"
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100}] $ps
set k [create_bd_cell -type ip -vlnv xilinx.com:hls:gnss_monitor:1.0 gnss_monitor_0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps7/M_AXI_GP0} Slave {/gnss_monitor_0/s_axi_control} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins gnss_monitor_0/s_axi_control]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem0} Slave {/ps7/S_AXI_HP0} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/gnss_monitor_0/m_axi_gmem1} Slave {/ps7/S_AXI_HP0} ddr_seg {Auto} intc_ip {/axi_mem_intercon} master_apm {0}} \
    [get_bd_intf_pins gnss_monitor_0/m_axi_gmem1]

# SEM controller and its processor interface
set sem [create_bd_cell -type module -reference sem_top sem_top_0]
set ginj [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 gpio_inj]
set_property -dict [list CONFIG.C_ALL_OUTPUTS {1} CONFIG.C_GPIO_WIDTH {32} CONFIG.C_IS_DUAL {1} \
    CONFIG.C_ALL_OUTPUTS_2 {1} CONFIG.C_GPIO2_WIDTH {9}] $ginj
set gst [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 gpio_status]
set_property -dict [list CONFIG.C_ALL_INPUTS {1} CONFIG.C_GPIO_WIDTH {32}] $gst
set uart [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 sem_uart]
set_property -dict [list CONFIG.C_BAUDRATE {9600} CONFIG.C_S_AXI_ACLK_FREQ_HZ {100000000}] $uart
foreach s {gpio_inj/S_AXI gpio_status/S_AXI sem_uart/S_AXI} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/ps7/M_AXI_GP0} Slave /$s ddr_seg {Auto} intc_ip {Auto} master_apm {0}] \
        [get_bd_intf_pins $s]
}
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins sem_top_0/clk]
connect_bd_net [get_bd_pins gpio_inj/gpio_io_o] [get_bd_pins sem_top_0/inj_lo]
connect_bd_net [get_bd_pins gpio_inj/gpio2_io_o] [get_bd_pins sem_top_0/inj_hi]
connect_bd_net [get_bd_pins sem_top_0/status] [get_bd_pins gpio_status/gpio_io_i]
connect_bd_net [get_bd_pins sem_top_0/monitor_tx] [get_bd_pins sem_uart/rx]
connect_bd_net [get_bd_pins sem_uart/tx] [get_bd_pins sem_top_0/monitor_rx]
assign_bd_address
validate_bd_design
save_bd_design
make_wrapper -files [get_files gnss_sem.bd] -top
add_files -norecurse [glob ./prj/gnss_sem.gen/sources_1/bd/gnss_sem/hdl/gnss_sem_wrapper.v]
set_property top gnss_sem_wrapper [current_fileset]
update_compile_order -fileset sources_1

# placement constraints of the IP example design (ICAP and FRAME_ECC sites, FRAME_ECC output paths)
set xdc $out/sem_constraints.xdc
set fh [open $xdc w]
puts $fh {set_property LOC FRAME_ECC_X0Y0 [get_cells -hierarchical -filter {REF_NAME == FRAME_ECCE2}]}
puts $fh {set_property LOC ICAP_X0Y1 [get_cells -hierarchical -filter {REF_NAME == ICAPE2}]}
puts $fh {set_max_delay 9.0 -from [get_pins -of_objects [get_cells -hierarchical -filter {REF_NAME == FRAME_ECCE2}]] -quiet -datapath_only}
close $fh
add_files -fileset constrs_1 -norecurse $xdc

launch_runs impl_1 -to_step route_design -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization -file $out/reports/utilization_routed.rpt
report_utilization -hierarchical -file $out/reports/utilization_routed_hier.rpt
report_timing_summary -file $out/reports/timing_summary_routed.rpt
set_property BITSTREAM.SEU.ESSENTIALBITS YES [current_design]
write_bitstream -force -logic_location_file $out/gnss_sem.bit
file copy -force ./prj/gnss_sem.gen/sources_1/bd/gnss_sem/hw_handoff/gnss_sem.hwh $out/gnss_sem.hwh
puts "SEM BUILD DONE"
