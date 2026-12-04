# opens the routed KV260 design, tries post-route physical optimisation, writes reports and, only if
# timing is met, the bitstream with essential bits and the logic-location file
# usage: vivado -mode batch -source finish_routed.tcl -tclargs <routed.dcp> <out_dir> <hwh>
set dcp [lindex $argv 0]
set out [file normalize [lindex $argv 1]]
file mkdir $out/reports
open_checkpoint $dcp
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
puts "WNS_BEFORE $wns"
if {$wns < 0} {
    phys_opt_design -directive AggressiveExplore
    route_design -directive Explore -tns_cleanup
    phys_opt_design -directive AggressiveExplore
}
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
puts "WNS_AFTER $wns WHS $whs"
report_utilization -file $out/reports/utilization_routed.rpt
report_utilization -hierarchical -file $out/reports/utilization_routed_hier.rpt
report_timing_summary -file $out/reports/timing_summary_routed.rpt
report_power -file $out/reports/power_routed.rpt
if {$wns < 0 || $whs < 0} { puts "TIMING_FAIL"; exit 2 }
set_property BITSTREAM.SEU.ESSENTIALBITS YES [current_design]
write_bitstream -force -logic_location_file $out/gnss_semu.bit
file copy -force [lindex $argv 2] $out/gnss_semu.hwh
puts "SEMU BUILD DONE"
