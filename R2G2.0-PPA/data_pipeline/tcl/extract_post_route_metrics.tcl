# R2G2.0-PPA Post-Route Unified Signoff Extraction Script (OpenROAD v2.0 + OpenSTA 2.6)
# Enforces Iso-Frequency Signoff (T_base / T_stress):
#   PnR uses alpha * T_base (SDC_FILE) to drive varying physical optimization pressure;
#   Final signoff loads SIGNOFF_SDC_FILE (fixed T_base) so wns, tns, total_power, and
#   cell_power are evaluated fairly at one identical clock frequency across all configs.
# Required environment variables:
#   LIB_FILES, ODB_FILE, SDC_FILE, RCX_RULES, OUT_SUMMARY_JSON, OUT_INST_TSV, SPEF_OUT
# Optional environment variables:
#   SIGNOFF_SDC_FILE, PNR_CLOCK_PERIOD_NS, SIGNOFF_CLOCK_PERIOD_NS,
#   POWER_INPUT_ACTIVITY (default 0.1), VCD_FILE, VCD_SCOPE

set odb_file $::env(ODB_FILE)
set sdc_file $::env(SDC_FILE)
set signoff_sdc $sdc_file
if {[info exists ::env(SIGNOFF_SDC_FILE)] && $::env(SIGNOFF_SDC_FILE) ne "" && [file exists $::env(SIGNOFF_SDC_FILE)]} {
  set signoff_sdc $::env(SIGNOFF_SDC_FILE)
}
set rcx_rules $::env(RCX_RULES)
set out_json $::env(OUT_SUMMARY_JSON)
set out_tsv $::env(OUT_INST_TSV)
set spef_out $::env(SPEF_OUT)

set input_act 0.1
if {[info exists ::env(POWER_INPUT_ACTIVITY)] && $::env(POWER_INPUT_ACTIVITY) ne ""} {
  set input_act $::env(POWER_INPUT_ACTIVITY)
}

# 1. Read Liberty, post-route ODB, and unified iso-frequency signoff SDC
foreach lib_file $::env(LIB_FILES) {
  read_liberty $lib_file
}
read_db $odb_file
read_sdc $signoff_sdc

set_propagated_clock [all_clocks]
global_connect

# 2. Extract post-route parasitics via OpenRCX and back-annotate SPEF
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $rcx_rules
write_spef $spef_out
read_spef $spef_out

# 3. Configure power switching activity (vectorless 0.1 default, or real VCD annotation)
if {[info exists ::env(VCD_FILE)] && $::env(VCD_FILE) ne "" && [file exists $::env(VCD_FILE)]} {
  set vcd_scope ""
  if {[info exists ::env(VCD_SCOPE)]} {
    set vcd_scope $::env(VCD_SCOPE)
  }
  if {$vcd_scope ne ""} {
    read_vcd -scope $vcd_scope $::env(VCD_FILE)
  } else {
    read_vcd $::env(VCD_FILE)
  }
} else {
  set_power_activity -input -activity $input_act
}

# 4. Extract signed setup/hold timing metrics (ns under NanGate45 time_unit=1ns)
set wns_setup [worst_slack -max]
set tns_setup [total_negative_slack -max]
set wns_hold  [worst_slack -min]
set tns_hold  [total_negative_slack -min]

# 5. Extract full-chip total power decomposition (Watts: internal, switching, leakage, total)
set corner [sta::cmd_corner]
set dp [sta::design_power $corner]
set p_int [lindex $dp 0]
set p_sw  [lindex $dp 1]
set p_lkg [lindex $dp 2]
set p_tot [lindex $dp 3]

# 6. Extract die/core area and per-instance standard-cell area & power (excluding fillers/tapcells)
set db [ord::get_db]
set block [[$db getChip] getBlock]
set dbu [expr {double([$block getDbUnitsPerMicron])}]

set die_box [$block getDieArea]
set die_area_um2 [expr {(double([$die_box dx]) / $dbu) * (double([$die_box dy]) / $dbu)}]

set core_box [$block getCoreArea]
set core_area_um2 [expr {(double([$core_box dx]) / $dbu) * (double([$core_box dy]) / $dbu)}]

set stdcell_area_um2 0.0
set num_total_insts 0
set num_stdcell_insts 0

set f_tsv [open $out_tsv "w"]
puts $f_tsv "inst_name\tmaster_name\tmaster_type\tarea_um2\tx_dbu\ty_dbu\tplaced\tpower_internal_w\tpower_switching_w\tpower_leakage_w\tpower_total_w"

foreach inst [$block getInsts] {
  incr num_total_insts
  set master [$inst getMaster]
  set mtype [$master getType]
  if {$mtype eq "CORE_SPACER" || $mtype eq "ENDCAP" || $mtype eq "CORE_WELLTAP" || $mtype eq "CORE_FEEDTHRU"} {
    continue
  }
  set mname [$master getName]
  if {[string match "FILLCELL*" $mname] || [string match "TAPCELL*" $mname]} {
    continue
  }

  incr num_stdcell_insts
  set w_um [expr {double([$master getWidth]) / $dbu}]
  set h_um [expr {double([$master getHeight]) / $dbu}]
  set area_um2 [expr {$w_um * $h_um}]
  set stdcell_area_um2 [expr {$stdcell_area_um2 + $area_um2}]

  set iname [$inst getName]
  set loc [$inst getLocation]
  set x_dbu [lindex $loc 0]
  set y_dbu [lindex $loc 1]
  set pstatus [$inst getPlacementStatus]
  set placed [expr {$pstatus eq "PLACED" || $pstatus eq "LOCKED" || $pstatus eq "FIRM" ? 1 : 0}]

  set ip_int "NaN"
  set ip_sw  "NaN"
  set ip_lkg "NaN"
  set ip_tot "NaN"
  set sta_inst [sta::find_instance $iname]
  if {$sta_inst ne "NULL" && $sta_inst ne ""} {
    set ip [sta::instance_power $sta_inst $corner]
    if {[llength $ip] >= 4} {
      set ip_int [lindex $ip 0]
      set ip_sw  [lindex $ip 1]
      set ip_lkg [lindex $ip 2]
      set ip_tot [lindex $ip 3]
    }
  }
  puts $f_tsv "$iname\t$mname\t$mtype\t[format %.6f $area_um2]\t$x_dbu\t$y_dbu\t$placed\t$ip_int\t$ip_sw\t$ip_lkg\t$ip_tot"
}
close $f_tsv

# 7. Write graph-level signoff summary JSON
proc fmt_num {v} {
  if {[catch {expr {double($v)}} num]} {
    return "null"
  }
  if {$num != $num || abs($num) > 1e20} {
    return "null"
  }
  return [format "%.10g" $num]
}

set pnr_clk_ns "null"
if {[info exists ::env(PNR_CLOCK_PERIOD_NS)] && $::env(PNR_CLOCK_PERIOD_NS) ne ""} {
  set pnr_clk_ns [fmt_num $::env(PNR_CLOCK_PERIOD_NS)]
}
set signoff_clk_ns "null"
if {[info exists ::env(SIGNOFF_CLOCK_PERIOD_NS)] && $::env(SIGNOFF_CLOCK_PERIOD_NS) ne ""} {
  set signoff_clk_ns [fmt_num $::env(SIGNOFF_CLOCK_PERIOD_NS)]
}

set f_json [open $out_json "w"]
puts $f_json "\{"
puts $f_json "  \"iso_frequency_signoff\": [expr {$signoff_sdc ne $sdc_file ? "true" : "false"}],"
puts $f_json "  \"pnr_clock_period_ns\": $pnr_clk_ns,"
puts $f_json "  \"signoff_clock_period_ns\": $signoff_clk_ns,"
puts $f_json "  \"dbu_per_um\": [fmt_num $dbu],"
puts $f_json "  \"die_area_um2\": [fmt_num $die_area_um2],"
puts $f_json "  \"core_area_um2\": [fmt_num $core_area_um2],"
puts $f_json "  \"stdcell_area_um2\": [fmt_num $stdcell_area_um2],"
puts $f_json "  \"num_total_insts\": $num_total_insts,"
puts $f_json "  \"num_stdcell_insts\": $num_stdcell_insts,"
puts $f_json "  \"total_power_w\": [fmt_num $p_tot],"
puts $f_json "  \"internal_power_w\": [fmt_num $p_int],"
puts $f_json "  \"switching_power_w\": [fmt_num $p_sw],"
puts $f_json "  \"leakage_power_w\": [fmt_num $p_lkg],"
puts $f_json "  \"wns_setup_ns\": [fmt_num $wns_setup],"
puts $f_json "  \"tns_setup_ns\": [fmt_num $tns_setup],"
puts $f_json "  \"wns_hold_ns\": [fmt_num $wns_hold],"
puts $f_json "  \"tns_hold_ns\": [fmt_num $tns_hold],"
puts $f_json "  \"power_input_activity\": [fmt_num $input_act]"
puts $f_json "\}"
close $f_json

puts "POSTROUTE_METRICS_EXTRACTED_OK"
