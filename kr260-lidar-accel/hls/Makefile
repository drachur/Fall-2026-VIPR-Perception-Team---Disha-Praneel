# C simulation with plain g++ (no Vitis HLS needed). HLS pragmas are ignored by g++.
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++14 -Wall -Wextra -Wno-unknown-pragmas

csim: tb_bev_raster
	./tb_bev_raster vectors

# Same test with FMA contraction forced on: the edge-correction step must make results identical.
# x86 needs -mfma to have FMA instructions at all; aarch64 (KR260 A53) has them natively.
FMA_ARCH := $(if $(filter x86_64,$(shell uname -m)),-mfma,)
csim-fma: bev_raster.cpp tb_bev_raster.cpp bev_raster.h
	$(CXX) $(CXXFLAGS) $(FMA_ARCH) -ffp-contract=fast -o tb_bev_raster_fma bev_raster.cpp tb_bev_raster.cpp
	./tb_bev_raster_fma vectors

tb_bev_raster: bev_raster.cpp tb_bev_raster.cpp bev_raster.h
	$(CXX) $(CXXFLAGS) -o $@ bev_raster.cpp tb_bev_raster.cpp

# Same kernel source as a CPU shared library (ctypes): software baseline + host fallback.
lib: libbev_raster.so
libbev_raster.so: bev_raster.cpp bev_raster.h
	$(CXX) $(CXXFLAGS) -fPIC -shared -o $@ bev_raster.cpp

vectors:
	python3 -W ignore ../tests/gen_hls_vectors.py vectors

clean:
	rm -f tb_bev_raster tb_bev_raster_fma libbev_raster.so
.PHONY: csim csim-fma lib vectors clean
