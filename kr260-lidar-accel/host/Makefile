# Host glue library. Native build for tests; cross-build for the KR260 with
#   make CXX=aarch64-linux-gnu-g++      (or build natively on the board)
# -ffp-contract=off: no FMA, keeps results bit-identical to the reference glue.
# -fno-trapping-math: lets the fused glue loops vectorize; it does not change any results.
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++14 -Wall -Wextra -ffp-contract=off -fno-trapping-math

lib: libhostglue.so
libhostglue.so: glue.cpp glue.h
	$(CXX) $(CXXFLAGS) -fPIC -shared -o $@ glue.cpp

clean:
	rm -f libhostglue.so
.PHONY: lib clean
