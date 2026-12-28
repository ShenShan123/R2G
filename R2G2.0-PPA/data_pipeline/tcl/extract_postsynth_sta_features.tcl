# R2G2.0-PPA Post-Synthesis Zero-Wireload OpenSTA Feature Extraction Script (OpenSTA 2.6)
# Required environment variables:
#   LIB_FILE, SYNTH_V, TOP_MODULE, SDC_FILE, OUT_PIN_TSV, OUT_PORT_TSV

set lib_file     $::env(LIB_FILE)
set synth_v      $::env(SYNTH_V)
set top_module   $::env(TOP_MODULE)
set sdc_file     $::env(SDC_FILE)
set out_pin_tsv  $::env(OUT_PIN_TSV)
set out_port_tsv $::env(OUT_PORT_TSV)

read_liberty $lib_file
read_verilog $synth_v
link_design $top_module
read_sdc $sdc_file

# Trigger full static timing analysis under zero-wireload model
set ws [worst_slack -max]
puts "POSTSYNTH_STA_WS=$ws"

proc safe_time_ns {v} {
  if {[catch {expr {double($v)}} num]} {
    return "NaN"
  }
  if {$num != $num || abs($num) > 1e15} {
    return "NaN"
  }
  # Convert OpenSTA internal SI seconds to nanoseconds via sta::time_sta_ui
  if {[catch {set ui [sta::time_sta_ui $num]}]} {
    set ui [expr {$num * 1e9}]
  }
  if {$ui != $ui || abs($ui) > 1e12} {
    return "NaN"
  }
  return [format "%.6g" $ui]
}

proc vertex_timing_tuple {vtx} {
  set is_clk 0
  set lvl 0
  set slk "NaN"
  set arr "NaN"
  set req "NaN"
  set slw "NaN"

  if {$vtx eq "" || $vtx eq "NULL"} {
    return [list $is_clk $lvl $arr $req $slk $slw]
  }
  catch {set is_clk [expr {[$vtx is_clock] ? 1 : 0}]}
  catch {set lvl [$vtx level]}
  catch {set slk [safe_time_ns [$vtx slack max]]}
  catch {set slw [safe_time_ns [$vtx slew max]]}
  catch {
    set pref [sta::vertex_worst_arrival_path $vtx max]
    if {$pref ne "" && $pref ne "NULL"} {
      set arr [safe_time_ns [$pref arrival]]
      set req [safe_time_ns [$pref required]]
    }
  }
  return [list $is_clk $lvl $arr $req $slk $slw]
}

# 1. Export zero-wireload timing features for all internal cell pins
set fp [open $out_pin_tsv "w"]
puts $fp "full_name\tis_clock\tsta_level\tarrival_ns\trequired_ns\tslack_ns\tslew_ns"
foreach p [get_pins -hierarchical *] {
  set fname [get_full_name $p]
  set vtxs [$p vertices]
  set vtx [lindex $vtxs 0]
  set tup [vertex_timing_tuple $vtx]
  puts $fp "$fname\t[join $tup \t]"
}
close $fp

# 2. Export zero-wireload timing features for all top-level IO ports
set fo [open $out_port_tsv "w"]
puts $fo "port_name\tis_clock\tsta_level\tarrival_ns\trequired_ns\tslack_ns\tslew_ns"
foreach port [get_ports *] {
  set pname [get_full_name $port]
  set pin ""
  catch {set pin [sta::find_pin $pname]}
  set vtx ""
  if {$pin ne "" && $pin ne "NULL"} {
    set vtxs [$pin vertices]
    set vtx [lindex $vtxs 0]
  }
  set tup [vertex_timing_tuple $vtx]
  puts $fo "$pname\t[join $tup \t]"
}
close $fo

puts "POSTSYNTH_STA_FEATURES_OK"
exit
