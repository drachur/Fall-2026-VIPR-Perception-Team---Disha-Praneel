// C testbench: runs every case in vectors/cases.txt and compares byte-for-byte with the
// expected output produced by the UPSTREAM model code (tests/gen_hls_vectors.py).
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bev_raster.h"

template <class T>
static std::vector<T> load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(2); }
    const auto n = size_t(f.tellg());
    std::vector<T> v(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n));
    return v;
}

// Buffers are padded to the m_axi depth pragmas in bev_raster.cpp: RTL co-simulation copies `depth`
// elements through every pointer, so smaller buffers would be read past their end.
constexpr size_t PTS_DEPTH = 280000, OUT_DEPTH = 262144;

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "vectors";
    std::ifstream cases(dir + "/cases.txt");
    std::string line;
    int n_cases = 0, n_fail = 0;
    while (std::getline(cases, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string cfg_name, stem, exp_suffix;
        size_t n_pts, C, H, W;
        ss >> cfg_name >> stem >> n_pts >> C >> H >> W;
        if (!(ss >> exp_suffix)) exp_suffix = "exp.u8";   // optional: e.g. exp.i8fp6 (int8 NHWC)
        const auto cfg = load<uint32_t>(dir + "/" + cfg_name);
        auto pts = load<float>(dir + "/" + stem + ".pts.f32");
        const auto exp = load<uint8_t>(dir + "/" + stem + "." + exp_suffix);
        if (cfg.size() != size_t(bev::CFG_WORDS) || exp.size() != C * H * W || pts.size() != n_pts * 4) {
            std::cerr << stem << ": size mismatch in vectors\n";
            return 2;
        }
        if (pts.size() > PTS_DEPTH || C * H * W > OUT_DEPTH) {
            std::cerr << stem << ": case larger than the m_axi depth pragmas\n";
            return 2;
        }
        pts.resize(PTS_DEPTH, 0.f);           // padding is never read: the kernel stops at n_points
        std::vector<uint8_t> got(OUT_DEPTH, 0xAB);
        const uint32_t st = bev_raster(pts.data(), uint32_t(n_pts), cfg.data(), got.data());
        size_t diff = 0, first = 0;
        for (size_t i = 0; i < exp.size(); ++i)
            if (got[i] != exp[i] && diff++ == 0) first = i;
        for (size_t i = exp.size(); i < got.size(); ++i)   // nothing may be written past the tensor
            if (got[i] != 0xAB && diff++ == 0) first = i;
        ++n_cases;
        const bool ok = st == bev::ST_OK && diff == 0;
        n_fail += !ok;
        std::printf("%-4s %-30s %-10s pts=%-7zu out=%zux%zux%zu status=%u diff=%zu", ok ? "PASS" : "FAIL",
                    stem.c_str(), exp_suffix.c_str() + 4, n_pts, C, H, W, st, diff);
        if (diff) std::printf(" first@%zu got=%d exp=%d", first, int(int8_t(got[first])), int(int8_t(exp[first])));
        std::printf("\n");
    }
    std::printf("%d/%d cases passed\n", n_cases - n_fail, n_cases);
    return (n_fail == 0 && n_cases > 0) ? 0 : 1;
}
