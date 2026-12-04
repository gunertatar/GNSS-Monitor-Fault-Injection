# Vitis HLS 2022.1 flow for the GNSS spoofing monitor.
# usage: HLS_TARGET=kv260|pynqz1 HLS_VEC=<vectors_dir> HLS_STEPS=csim,csynth,cosim,export vitis_hls -f run_hls.tcl
# arguments come from the environment (vitis_hls rewrites argv): HLS_TARGET, HLS_VEC, HLS_STEPS
set target $::env(HLS_TARGET)
set vec    $::env(HLS_VEC)
set steps  [split $::env(HLS_STEPS) ","]
# optional: kernel source, compile flags (parallelism) and project name
set src    [expr {[info exists ::env(HLS_SRC)] ? $::env(HLS_SRC) : "gnss_monitor.cpp"}]
set cflags [expr {[info exists ::env(HLS_CFLAGS)] ? $::env(HLS_CFLAGS) : ""}]
set prj    [expr {[info exists ::env(HLS_PRJ)] ? $::env(HLS_PRJ) : "prj_$target"}]

open_project -reset $prj
set_top gnss_monitor
add_files $src -cflags $cflags
add_files -tb tb_gnss_monitor.cpp -cflags $cflags

if {$target eq "kv260"} {
    open_solution -reset sol -flow_target vitis
    set_part xck26-sfvc784-2LV-c
    create_clock -period 3.333 -name default
    # the ZynqMP HP ports are 128 bit: never let HLS widen the AXI masters beyond that (a 512->128
    # width converter was the root cause of the timing failures in our earlier KV260 overlay)
    config_interface -m_axi_max_widen_bitwidth 128
} elseif {$target eq "kv260_100"} {
    # same device and AXI limits as kv260, but synthesised for the 100-MHz platform clock (as for the PYNQ-Z1),
    # so that the PYNQ-Z1 kernel configuration can be run on both SoCs at the same clock
    open_solution -reset sol -flow_target vitis
    set_part xck26-sfvc784-2LV-c
    create_clock -period 10 -name default
    config_interface -m_axi_max_widen_bitwidth 128
} elseif {$target eq "kv260_ooc"} {
    # KV260 at the 250-MHz clock of the configuration-memory overlay, Vivado flow, so that export -flow impl
    # gives out-of-context post-route utilisation (used to compare kernel variants on the same footing)
    open_solution -reset sol -flow_target vivado
    set_part xck26-sfvc784-2LV-c
    create_clock -period 4 -name default
    config_interface -m_axi_max_widen_bitwidth 128
} elseif {$target eq "pynqz1"} {
    open_solution -reset sol -flow_target vivado
    set_part xc7z020clg400-1
    create_clock -period 10 -name default
} else {
    error "unknown target $target"
}
config_compile -pipeline_loops 64

if {[lsearch $steps csim] >= 0} {
    csim_design -argv "$vec"
}
if {[lsearch $steps csynth] >= 0} {
    csynth_design
}
if {[lsearch $steps cosim] >= 0} {
    cosim_design -argv "$vec 600" -trace_level none
}
if {[lsearch $steps export] >= 0} {
    if {$target eq "kv260" || $target eq "kv260_100"} {
        export_design -format xo -output ${prj}.xo
    } else {
        # -flow impl: Vivado out-of-context synthesis + place & route, i.e. real post-route utilisation and timing
        export_design -format ip_catalog -flow impl -output ${prj}.zip
    }
}
exit
