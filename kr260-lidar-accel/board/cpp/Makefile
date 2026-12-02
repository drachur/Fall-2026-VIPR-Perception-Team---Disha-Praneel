# C++ xmodel graph runner (VART 2.5 RunnerExt). Build ON THE BOARD: make -C board/cpp
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -fPIC
LDLIBS = -lvart-runner -lxir -lglog -lpthread

lib: libxgraph.so
libxgraph.so: xgraph_runner.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $< $(LDLIBS)

clean:
	rm -f libxgraph.so
.PHONY: lib clean
