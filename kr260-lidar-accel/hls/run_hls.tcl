# vitis_hls -f run_hls.tcl      (pin the Vitis HLS version in manifest/run_manifest.yaml first;
#                                 it must match the platform/overlay flow chosen for the board)
# csim alone cannot prove the II=1 read-modify-write forwarding in the accumulate loop:
# cosim on the dense vectors (many repeated cells) is the check that matters.
open_project -reset bev_raster_prj
set_top bev_raster
add_files bev_raster.cpp
add_files bev_raster.h
add_files -tb tb_bev_raster.cpp
add_files -tb vectors
open_solution -reset sol_k26 -flow_target vitis
set_part xck26-sfvc784-2LV-c
create_clock -period 3.333 -name default
csim_design -argv vectors
csynth_design
cosim_design -argv vectors
export_design -format xo
exit
