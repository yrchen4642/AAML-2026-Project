if {$argc < 4} {
    puts "Usage: synth_standalone.tcl <rtl_file> \[rtl_file ...\] <top> <output_dir> <clock_period_ns>"
    exit 1
}

set rtl_file_args [lrange $argv 0 end-3]
set top_name [lindex $argv end-2]
set output_dir [file normalize [lindex $argv end-1]]
set clock_period [lindex $argv end]

file mkdir $output_dir

foreach rtl_file_arg $rtl_file_args {
    set rtl_file [file normalize $rtl_file_arg]
    if {![file isfile $rtl_file]} {
        puts stderr "RTL file not found: $rtl_file"
        exit 1
    }
    read_verilog $rtl_file
}

synth_design -top $top_name -part xc7a100tcsg324-1

create_clock -name clk -period $clock_period [get_ports clk]

report_utilization -hierarchical -file "$output_dir/utilization.rpt"
report_timing_summary -delay_type max -max_paths 10 \
    -file "$output_dir/timing_summary.rpt"
check_timing -verbose -file "$output_dir/check_timing.rpt"
report_drc -file "$output_dir/drc.rpt"
write_checkpoint -force "$output_dir/${top_name}_synth.dcp"

puts "STANDALONE_SYNTH_OK top=$top_name output=$output_dir"
exit
