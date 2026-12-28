# R2G2.0-PPA Post-Global-Placement (3_3_place_gp.odb) Lightweight Coordinate Extractor
# Extracts standard-cell bounding boxes and top-level IO coordinates strictly after global
# placement (before 3_4_place_resized and 3_5_place_dp). Zero OpenRCX, zero OpenSTA,
# and zero future-stage leakage (<0.3s per run).
# Required environment variables: ODB_FILE, OUT_META_JSON, OUT_INST_TSV, OUT_IO_TSV

set odb_file $::env(ODB_FILE)
set out_meta $::env(OUT_META_JSON)
set out_inst $::env(OUT_INST_TSV)
set out_io   $::env(OUT_IO_TSV)

read_db $odb_file

set db [ord::get_db]
set block [[$db getChip] getBlock]
set dbu [expr {double([$block getDbUnitsPerMicron])}]

set die_box [$block getDieArea]
set die_x0 [$die_box xMin]
set die_y0 [$die_box yMin]
set die_x1 [$die_box xMax]
set die_y1 [$die_box yMax]

set core_box [$block getCoreArea]
set core_x0 [$core_box xMin]
set core_y0 [$core_box yMin]
set core_x1 [$core_box xMax]
set core_y1 [$core_box yMax]

# 1. Export post-GP coordinates for all non-filler standard cell instances
set num_total_insts 0
set num_stdcell_insts 0
set num_placed_insts 0

set f_inst [open $out_inst "w"]
puts $f_inst "inst_name\tx0_dbu\ty0_dbu\tx1_dbu\ty1_dbu\tplaced"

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
  set iname [$inst getName]
  set pstatus [$inst getPlacementStatus]
  set placed [expr {$pstatus eq "PLACED" || $pstatus eq "LOCKED" || $pstatus eq "FIRM" || $pstatus eq "COVER" ? 1 : 0}]
  if {$placed} {
    incr num_placed_insts
  }
  set bb [$inst getBBox]
  puts $f_inst "$iname\t[$bb xMin]\t[$bb yMin]\t[$bb xMax]\t[$bb yMax]\t$placed"
}
close $f_inst

# 2. Export placed IO pin (BTerm) coordinates from 3_2_place_iop
set num_io_total 0
set num_io_placed 0
set f_io [open $out_io "w"]
puts $f_io "io_name\tx_dbu\ty_dbu\tplaced"

foreach bt [$block getBTerms] {
  incr num_io_total
  set bname [$bt getName]
  set found 0
  set cx 0
  set cy 0
  foreach bp [$bt getBPins] {
    set st [$bp getPlacementStatus]
    if {$st eq "NONE" || $st eq "UNPLACED"} {
      continue
    }
    foreach box [$bp getBoxes] {
      set cx [expr {([$box xMin] + [$box xMax]) / 2}]
      set cy [expr {([$box yMin] + [$box yMax]) / 2}]
      set found 1
      break
    }
    if {$found} {
      break
    }
  }
  if {$found} {
    incr num_io_placed
  }
  puts $f_io "$bname\t$cx\t$cy\t$found"
}
close $f_io

# 3. Write die/core geometric metadata JSON
set f_meta [open $out_meta "w"]
puts $f_meta "\{"
puts $f_meta "  \"dbu_per_um\": $dbu,"
puts $f_meta "  \"die_box_dbu\": \[$die_x0, $die_y0, $die_x1, $die_y1\],"
puts $f_meta "  \"core_box_dbu\": \[$core_x0, $core_y0, $core_x1, $core_y1\],"
puts $f_meta "  \"num_total_insts\": $num_total_insts,"
puts $f_meta "  \"num_stdcell_insts\": $num_stdcell_insts,"
puts $f_meta "  \"num_placed_insts\": $num_placed_insts,"
puts $f_meta "  \"num_io_total\": $num_io_total,"
puts $f_meta "  \"num_io_placed\": $num_io_placed"
puts $f_meta "\}"
close $f_meta

puts "POSTGP_COORDS_EXTRACTED_OK"
