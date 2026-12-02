// C++ version of board/xgraph.py: run one compiled xmodel (several DPU subgraphs + CPU sigmoid
// subgraphs) per call, with a plain C ABI for ctypes. Build ON THE BOARD: make -C board/cpp
//
// - DPU subgraphs: vart::RunnerExt (runner-owned buffers, zero-copy), executed in topological order.
// - CPU subgraphs: only fix2float / sigmoid / float2fix (8-bit signed, DPU_ROUND); anything else is
//   rejected at load time. The 3-op chain fix2float -> sigmoid -> float2fix becomes a 256-entry table.
// - Tensors flow between subgraphs by XIR tensor name, in the DPU's NHWC int8 layout.
#include <glog/logging.h>
#include <vart/runner_ext.hpp>
#include <xir/graph/graph.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_err;

int8_t float2fix(float x, int fp) {                       // DPU_ROUND, int8 saturation
    double v = std::floor(static_cast<double>(x) * std::ldexp(1.0, fp) + 0.5);
    return static_cast<int8_t>(std::min(127.0, std::max(-128.0, v)));
}

struct CpuOp {
    std::string type, src, dst;
    int fp = 0;
};

struct Step {
    enum Kind { DPU, LUT, OPS } kind;
    std::string name;
    // DPU
    std::unique_ptr<vart::RunnerExt> runner;
    std::vector<std::string> in_names, out_names;
    std::vector<size_t> in_sizes, out_sizes;
    // LUT
    std::string src, dst;
    int8_t lut[256];
    // OPS
    std::vector<CpuOp> ops;
};

struct Graph {
    std::unique_ptr<xir::Graph> graph;
    std::unique_ptr<xir::Attrs> attrs;
    std::vector<Step> steps;
    std::string input_name, output_name;
    std::vector<int32_t> in_dims, out_dims;
    int in_fp = 0, out_fp = 0, n_dpu = 0, n_cpu = 0, n_lut = 0;
    std::map<std::string, std::vector<int8_t>> i8;      // tensor store (int8, CPU-produced)
    std::map<std::string, std::pair<const int8_t*, size_t>> view;  // DPU outputs, zero-copy
    int n_dropped = 0;
    std::map<std::string, std::vector<float>> f32;      // tensor store (float, OPS path only)
};

int attr_int(const xir::Op* op, const char* k) { return op->get_attr<int>(k); }

void build_lut(int fp_in, int fp_out, int8_t* lut) {
    for (int b = 0; b < 256; ++b) {
        const int8_t q = static_cast<int8_t>(static_cast<uint8_t>(b));
        const float x = static_cast<float>(q) * std::ldexp(1.0f, -fp_in);
        const float s = 1.0f / (1.0f + std::exp(-x));
        lut[b] = float2fix(s, fp_out);
    }
}

size_t numel(const xir::Tensor* t) { return static_cast<size_t>(t->get_element_num()); }

Graph* open_graph(const std::string& path, bool use_lut) {
    auto g = std::make_unique<Graph>();
    g->graph = xir::Graph::deserialize(path);
    g->attrs = xir::Attrs::create();
    std::set<std::string> produced;
    for (auto* s : g->graph->get_root_subgraph()->children_topological_sort()) {
        const std::string dev = s->has_attr("device") ? s->get_attr<std::string>("device") : "?";
        if (dev == "USER") continue;
        Step st;
        st.name = s->get_name();
        if (dev == "DPU") {
            st.kind = Step::DPU;
            st.runner = vart::RunnerExt::create_runner(s, g->attrs.get());
            auto ins = st.runner->get_input_tensors(), outs = st.runner->get_output_tensors();
            auto ib = st.runner->get_inputs(), ob = st.runner->get_outputs();
            if (ins.size() != ib.size() || outs.size() != ob.size())
                throw std::runtime_error("tensor/buffer count mismatch in " + st.name);
            for (size_t k = 0; k < ins.size(); ++k) {
                st.in_names.push_back(ins[k]->get_name());
                st.in_sizes.push_back(numel(ins[k]));
                if (ib[k]->get_tensor()->get_name() != ins[k]->get_name())
                    throw std::runtime_error("input buffer order differs from tensor order in " + st.name);
            }
            for (size_t k = 0; k < outs.size(); ++k) {
                st.out_names.push_back(outs[k]->get_name());
                st.out_sizes.push_back(numel(outs[k]));
                produced.insert(outs[k]->get_name());
                if (ob[k]->get_tensor()->get_name() != outs[k]->get_name())
                    throw std::runtime_error("output buffer order differs from tensor order in " + st.name);
            }
            g->n_dpu++;
        } else if (dev == "CPU") {
            for (auto* op : s->topological_sort()) {
                CpuOp c;
                c.type = op->get_type();
                if (c.type != "fix2float" && c.type != "float2fix" && c.type != "sigmoid")
                    throw std::runtime_error("unsupported CPU op " + c.type + " in " + st.name);
                if (c.type != "sigmoid") {
                    if (attr_int(op, "bit_width") != 8 || !op->get_attr<bool>("if_signed"))
                        throw std::runtime_error("only signed 8-bit fix supported");
                    if (c.type == "float2fix" && op->has_attr("round_mode") &&
                        op->get_attr<std::string>("round_mode") != "DPU_ROUND")
                        throw std::runtime_error("float2fix round_mode is not DPU_ROUND");
                    c.fp = attr_int(op, "fix_point");
                }
                c.src = op->get_input_op("input")->get_output_tensor()->get_name();
                c.dst = op->get_output_tensor()->get_name();
                produced.insert(c.dst);
                st.ops.push_back(c);
            }
            const auto& o = st.ops;
            if (use_lut && o.size() == 3 && o[0].type == "fix2float" && o[1].type == "sigmoid" &&
                o[2].type == "float2fix" && o[1].src == o[0].dst && o[2].src == o[1].dst) {
                st.kind = Step::LUT;
                st.src = o[0].src;
                st.dst = o[2].dst;
                build_lut(o[0].fp, o[2].fp, st.lut);
                g->n_lut++;
            } else {
                st.kind = Step::OPS;
            }
            g->n_cpu++;
        } else {
            throw std::runtime_error("unsupported subgraph device " + dev);
        }
        g->steps.push_back(std::move(st));
    }
    // external input = DPU input not produced inside; output = last DPU subgraph's single output
    for (auto& st : g->steps)
        if (st.kind == Step::DPU)
            for (auto& n : st.in_names)
                if (!produced.count(n)) {
                    if (!g->input_name.empty() && g->input_name != n)
                        throw std::runtime_error("more than one external input");
                    g->input_name = n;
                }
    const Step* last = nullptr;
    for (auto& st : g->steps)
        if (st.kind == Step::DPU) last = &st;
    if (!last || last->out_names.size() != 1) throw std::runtime_error("last DPU subgraph needs one output");
    g->output_name = last->out_names[0];
    // Dead-step elimination (see board/xgraph.py): drop CPU steps whose outputs feed nothing.
    {
        std::set<std::string> needed{g->output_name};
        std::vector<Step> kept;
        for (auto it = g->steps.rbegin(); it != g->steps.rend(); ++it) {
            bool keep = it->kind == Step::DPU;
            if (it->kind == Step::LUT) keep = needed.count(it->dst) > 0;
            if (it->kind == Step::OPS)
                for (auto& c : it->ops) keep = keep || needed.count(c.dst) > 0;
            if (!keep) { g->n_dropped++; continue; }
            if (it->kind == Step::DPU) needed.insert(it->in_names.begin(), it->in_names.end());
            else if (it->kind == Step::LUT) needed.insert(it->src);
            else for (auto& c : it->ops) needed.insert(c.src);
            kept.push_back(std::move(*it));
        }
        std::reverse(kept.begin(), kept.end());
        g->steps = std::move(kept);
    }
    for (auto& st : g->steps) {
        if (st.kind != Step::DPU) continue;
        auto ins = st.runner->get_input_tensors(), outs = st.runner->get_output_tensors();
        for (auto* t : ins)
            if (t->get_name() == g->input_name) {
                g->in_dims = t->get_shape();
                g->in_fp = t->get_attr<int>("fix_point");
            }
        for (auto* t : outs)
            if (t->get_name() == g->output_name) {
                g->out_dims = t->get_shape();
                g->out_fp = t->get_attr<int>("fix_point");
            }
    }
    return g.release();
}

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

void run_graph(Graph* g, const int8_t* in, int8_t* out, int64_t* dpu_ns, int64_t* cpu_ns) {
    size_t in_n = 1, out_n = 1;
    for (auto d : g->in_dims) in_n *= d;
    for (auto d : g->out_dims) out_n *= d;
    g->view.clear();
    g->view[g->input_name] = {in, in_n};
    auto get = [&](const std::string& n) -> std::pair<const int8_t*, size_t> {
        auto v = g->view.find(n);
        if (v != g->view.end()) return v->second;
        const auto& s = g->i8.at(n);
        return {s.data(), s.size()};
    };
    int64_t td = 0, tc = 0;
    for (auto& st : g->steps) {
        const int64_t t0 = now_ns();
        if (st.kind == Step::DPU) {
            auto ib = st.runner->get_inputs(), ob = st.runner->get_outputs();
            for (size_t k = 0; k < ib.size(); ++k) {
                auto src = get(st.in_names[k]);
                if (src.second != st.in_sizes[k]) throw std::runtime_error("input size mismatch " + st.in_names[k]);
                auto d = ib[k]->data({0, 0, 0, 0});
                if (d.second < src.second) throw std::runtime_error("DPU input buffer too small");
                std::memcpy(reinterpret_cast<void*>(d.first), src.first, src.second);
                ib[k]->sync_for_write(0, src.second);
            }
            auto job = st.runner->execute_async(ib, ob);
            st.runner->wait(static_cast<int>(job.first), -1);
            for (size_t k = 0; k < ob.size(); ++k) {
                ob[k]->sync_for_read(0, st.out_sizes[k]);
                auto d = ob[k]->data({0, 0, 0, 0});
                g->view[st.out_names[k]] = {reinterpret_cast<const int8_t*>(d.first), st.out_sizes[k]};
            }
            td += now_ns() - t0;
        } else if (st.kind == Step::LUT) {
            auto src = get(st.src);
            auto& dst = g->i8[st.dst];
            dst.resize(src.second);
            for (size_t i = 0; i < src.second; ++i) dst[i] = st.lut[static_cast<uint8_t>(src.first[i])];
            tc += now_ns() - t0;
        } else {
            for (auto& c : st.ops) {
                if (c.type == "fix2float") {
                    auto s = get(c.src);
                    auto& d = g->f32[c.dst];
                    d.resize(s.second);
                    const float sc = std::ldexp(1.0f, -c.fp);
                    for (size_t i = 0; i < s.second; ++i) d[i] = static_cast<float>(s.first[i]) * sc;
                } else if (c.type == "sigmoid") {
                    const auto& s = g->f32.at(c.src);
                    auto& d = g->f32[c.dst];
                    d.resize(s.size());
                    for (size_t i = 0; i < s.size(); ++i) d[i] = 1.0f / (1.0f + std::exp(-s[i]));
                } else {
                    const auto& s = g->f32.at(c.src);
                    auto& d = g->i8[c.dst];
                    d.resize(s.size());
                    for (size_t i = 0; i < s.size(); ++i) d[i] = float2fix(s[i], c.fp);
                }
            }
            tc += now_ns() - t0;
        }
    }
    auto o = get(g->output_name);
    if (o.second != out_n) throw std::runtime_error("output size mismatch");
    std::memcpy(out, o.first, out_n);
    if (dpu_ns) *dpu_ns += td;
    if (cpu_ns) *cpu_ns += tc;
}

}  // namespace

extern "C" {

const char* xg_last_error() { return g_err.c_str(); }

void* xg_open(const char* xmodel_path, int use_lut) {
    try {
        return open_graph(xmodel_path, use_lut != 0);
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

// dims are 4-D (N, H, W, C); counts: [n_dpu, n_cpu, n_lut, n_dropped_dead_cpu_steps]
void xg_info(void* h, int* in_dims, int* in_fp, int* out_dims, int* out_fp, int* counts) {
    auto* g = static_cast<Graph*>(h);
    for (int k = 0; k < 4; ++k) {
        in_dims[k] = k < static_cast<int>(g->in_dims.size()) ? g->in_dims[k] : 1;
        out_dims[k] = k < static_cast<int>(g->out_dims.size()) ? g->out_dims[k] : 1;
    }
    *in_fp = g->in_fp;
    *out_fp = g->out_fp;
    counts[0] = g->n_dpu;
    counts[1] = g->n_cpu;
    counts[2] = g->n_lut;
    counts[3] = g->n_dropped;
}

// Returns 0 on success, -1 on error (see xg_last_error). dpu_ns/cpu_ns are accumulated (may be NULL).
int xg_run(void* h, const int8_t* in, int8_t* out, int64_t* dpu_ns, int64_t* cpu_ns) {
    try {
        run_graph(static_cast<Graph*>(h), in, out, dpu_ns, cpu_ns);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

void xg_sigmoid_lut(int fp_in, int fp_out, int8_t* lut256) { build_lut(fp_in, fp_out, lut256); }

void xg_close(void* h) { delete static_cast<Graph*>(h); }

}  // extern "C"
