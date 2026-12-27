#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1 || llama_weight_scales::is_block(s)) {
                            GGML_ASSERT(llama_weight_scales::is_block(s) || (s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        if (llama_weight_scales::is_block(scale)) {
                            bound[k] = ggml_view_3d(ctx, scale_bank, scale->ne[0], scale->ne[1], g.n_slots + n_zero,
                                    scale->nb[1], rows*sizeof(float), 0);
                        } else {
                            bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                                ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        }
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        auto * mm = llama_weight_scales::is_block(g.get_weight_scale(w)) ?
            ggml_mul_mat_fp8_block(ctx0, experts, b, w_s, selected_experts) :
            ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

static size_t moe_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) {
        throw std::runtime_error("MoE cache size overflow");
    }
    return a + b;
}

static size_t moe_mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a) {
        throw std::runtime_error("MoE cache size overflow");
    }
    return a * b;
}

static size_t moe_mib(int64_t value) {
    if (value < 0 || uint64_t(value) > SIZE_MAX / (1024 * 1024)) {
        throw std::runtime_error("MoE cache budget is too large");
    }
    return size_t(value) * 1024 * 1024;
}

llama_moe_cache_config::llama_moe_cache_config(const llama_model_kv_override * overrides) {
    const std::string prefix = "llama.cpp.moe_cache.";
    for (auto * p = overrides; p && p->key[0]; ++p) {
        const std::string key(p->key);
        if (key.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        if (p->tag != LLAMA_KV_OVERRIDE_TYPE_INT || p->val_i64 < 0) {
            throw std::runtime_error("MoE cache overrides must be non-negative integers");
        }
        const auto name = key.substr(prefix.size());
        if (name == "pin_mib") {
            pin_bytes = moe_mib(p->val_i64);
        } else if (name == "prefill_double" || name == "trace" || name == "reuse") {
            if (p->val_i64 > 1) {
                throw std::runtime_error("MoE cache switches must be 0 or 1");
            }
            (name == "trace" ? trace : name == "reuse" ? reuse : prefill_double) = p->val_i64 != 0;
        } else {
            if (name.compare(0, 4, "CUDA") != 0 || name.size() == 4 || name.find_first_not_of("0123456789", 4) != std::string::npos) {
                throw std::runtime_error("MoE cache devices must use CUDA device names");
            }
            if (p->val_i64) {
                device_bytes[name] = moe_mib(p->val_i64);
            } else {
                device_bytes.erase(name);
            }
        }
    }
}

size_t llama_moe_cache_config::budget(ggml_backend_dev_t device) const {
    if (!device) {
        return 0;
    }
    const auto it = device_bytes.find(ggml_backend_dev_name(device));
    return it == device_bytes.end() ? 0 : it->second;
}

struct llama_moe_cache_t10::impl {
    struct layer;

    struct device_state {
        ggml_backend_t compute = nullptr;
        ggml_backend_ptr copy;
        ggml_backend_buffer_ptr staging;
        ggml_backend_event_ptr staging_done;
        llama_moe_cache_stats stats;
        void (*unregister_host)(void *) = nullptr;
        std::vector<void *> registrations;
    };

    struct slot {
        int layer = -1;
        int expert = -1;
        uint64_t age = 0;
    };

    struct group {
        device_state * device = nullptr;
        std::vector<int> layers;
        std::vector<ggml_tensor *> banks;
        std::vector<size_t> expert_bytes;
        size_t bytes = 0;
        size_t total_experts = 0;
        size_t max_experts = 0;
        size_t n_slots = 0;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        std::vector<slot> slots;
        uint64_t clock = 0;
        std::array<int, 2> prefetched = {{-1, -1}};
        std::array<ggml_backend_event_ptr, 2> ready;
    };

    struct layer {
        int id = -1;
        int index = 0;
        group * pool = nullptr;
        std::vector<ggml_tensor *> sources;
        std::vector<bool> pinned;
        std::vector<int32_t> mapping;
    };

    const llama_model & model;
    bool no_alloc;
    std::map<ggml_backend_dev_t, device_state> devices;
    std::vector<std::unique_ptr<group>> groups;
    std::map<int, layer> layers;
    std::map<const ggml_tensor *, std::pair<int, size_t>> weights;
    std::vector<int32_t> ids;
    std::vector<uint8_t> active;

    explicit impl(const llama_model & model) : model(model), no_alloc(model.no_alloc()) {}

    ~impl() {
        for (auto & d : devices) {
            if (d.second.compute) {
                ggml_backend_synchronize(d.second.compute);
            }
            if (d.second.copy) {
                ggml_backend_synchronize(d.second.copy.get());
            }
            for (auto * ptr : d.second.registrations) {
                d.second.unregister_host(ptr);
            }
        }
    }

    void evict(group & g, size_t s) {
        auto & old = g.slots[s];
        if (old.layer >= 0) {
            layers.at(old.layer).mapping.at(old.expert) = -1;
        }
        old = {};
    }

    void copy_expert(layer & l, int expert, size_t s) {
        auto & g = *l.pool;
        auto & d = *g.device;
        for (size_t b = 0; b < l.sources.size(); ++b) {
            const auto * source = l.sources[b];
            const size_t bytes = g.expert_bytes[b];
            const auto * src = (const uint8_t *) source->data + size_t(expert) * bytes;
            if (l.pinned[b]) {
                ggml_backend_tensor_set_async(d.copy.get(), g.banks[b], src, s * bytes, bytes);
                d.stats.h2d_bytes += bytes;
                continue;
            }
            const size_t staging_size = ggml_backend_buffer_get_size(d.staging.get());
            for (size_t offset = 0; offset < bytes; ) {
                const size_t n = std::min(bytes - offset, staging_size);
                ggml_backend_event_synchronize(d.staging_done.get());
                void * host = ggml_backend_buffer_get_base(d.staging.get());
                memcpy(host, src + offset, n);
                ggml_backend_tensor_set_async(d.copy.get(), g.banks[b], host, s * bytes + offset, n);
                ggml_backend_event_record(d.staging_done.get(), d.copy.get());
                offset += n;
            }
            d.stats.h2d_bytes += bytes;
        }
    }

    void prefetch(layer & l) {
        auto & g = *l.pool;
        const int half = l.index % 2;
        if (g.prefetched[half] == l.id) {
            return;
        }
        const size_t start = half * g.max_experts;
        for (size_t e = 0; e < g.max_experts; ++e) {
            evict(g, start + e);
        }
        for (size_t e = 0; e < l.mapping.size(); ++e) {
            copy_expert(l, int(e), start + e);
        }
        g.device->stats.prefill_h2d_bytes += l.mapping.size() * g.bytes;
        ggml_backend_event_record(g.ready[half].get(), g.device->copy.get());
        g.prefetched[half] = l.id;
    }

    void ensure(layer & l, ggml_tensor * tensor) {
        auto & g = *l.pool;
        auto & d = *g.device;
        if (tensor->type != GGML_TYPE_I32 || !ggml_is_contiguous(tensor) || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            throw std::runtime_error("invalid MoE cache routing tensor");
        }
        ids.resize(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, ids.data(), 0, ggml_nbytes(tensor));
        active.assign(l.mapping.size(), 0);
        for (auto id : ids) {
            if (id < 0 || size_t(id) >= active.size()) {
                throw std::runtime_error("MoE cache expert index out of range");
            }
            active[id] = 1;
        }
        const auto start = ggml_time_us();
        if (model.moe_cache_config.prefill_double && tensor->ne[1] >= 32) {
            const bool hit = g.prefetched[l.index % 2] == l.id;
            prefetch(l);
            const int half = l.index % 2;
            ggml_backend_event_wait(d.compute, g.ready[half].get());
            for (auto & id : ids) {
                id += half * int(g.max_experts);
            }
            for (auto used : active) {
                d.stats.requests += used;
                d.stats.hits += hit ? used : 0;
                d.stats.misses += hit ? 0 : used;
                d.stats.miss_bytes += hit ? 0 : used * g.bytes;
            }
            if (size_t(l.index + 1) < g.layers.size()) {
                prefetch(layers.at(g.layers[l.index + 1]));
            }
        } else {
            if (g.prefetched[0] >= 0 || g.prefetched[1] >= 0) {
                ggml_backend_synchronize(d.copy.get());
                for (size_t s = 0; s < std::min(g.slots.size(), 2 * g.max_experts); ++s) {
                    evict(g, s);
                }
                g.prefetched = {{-1, -1}};
            }
            if (!model.moe_cache_config.reuse) {
                for (size_t s = 0; s < g.slots.size(); ++s) {
                    evict(g, s);
                }
            }
            ++g.clock;
            for (size_t e = 0; e < active.size(); ++e) {
                if (!active[e]) {
                    continue;
                }
                ++d.stats.requests;
                if (l.mapping[e] >= 0) {
                    ++d.stats.hits;
                    g.slots[l.mapping[e]].age = g.clock;
                }
            }
            for (size_t e = 0; e < active.size(); ++e) {
                if (!active[e] || l.mapping[e] >= 0) {
                    continue;
                }
                size_t victim = g.slots.size();
                for (size_t s = 0; s < g.slots.size(); ++s) {
                    if (g.slots[s].age == g.clock) {
                        continue;
                    }
                    if (victim == g.slots.size() || g.slots[s].layer < 0 || g.slots[s].age < g.slots[victim].age) {
                        victim = s;
                        if (g.slots[s].layer < 0) {
                            break;
                        }
                    }
                }
                if (victim == g.slots.size()) {
                    throw std::runtime_error("MoE cache cannot hold this batch's experts");
                }
                evict(g, victim);
                copy_expert(l, int(e), victim);
                l.mapping[e] = int32_t(victim);
                g.slots[victim] = {l.id, int(e), g.clock};
                ++d.stats.misses;
                d.stats.miss_bytes += g.bytes;
                if (tensor->ne[1] == 1) {
                    d.stats.decode_miss_bytes += g.bytes;
                }
            }
            ggml_backend_event_record(g.ready[0].get(), d.copy.get());
            ggml_backend_event_wait(d.compute, g.ready[0].get());
            for (auto & id : ids) {
                id = l.mapping[id];
            }
        }
        ggml_backend_tensor_set_async(d.compute, tensor, ids.data(), 0, ggml_nbytes(tensor));
        ggml_backend_synchronize(d.compute);
        d.stats.copy_wait_us += ggml_time_us() - start;
    }
};

llama_moe_cache_t10::llama_moe_cache_t10(const llama_model & model, const std::vector<ggml_backend_ptr> & backends) : pimpl(new impl(model)) {
    auto & p = *pimpl;
    for (const auto & entry : model.moe_cache_config.device_bytes) {
        const bool selected = std::any_of(model.devices.begin(), model.devices.end(), [&](const llama_device & d) {
            return entry.first == ggml_backend_dev_name(d.dev);
        });
        if (!selected) {
            throw std::runtime_error("MoE cache device is not selected: " + entry.first);
        }
    }
    if (!model.moe_cache_config.reuse && model.moe_cache_config.prefill_double) {
        throw std::runtime_error("MoE cache policy none requires demand prefill");
    }
    std::map<std::string, impl::group *> by_layout;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        auto dev = model.dev_layer(int(il));
        if (!p.no_alloc && !model.moe_cache_config.device_bytes.empty() &&
                (model.layers[il].ffn_up_exps || model.layers[il].ffn_gate_up_exps) &&
                std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) != "CUDA") {
            throw std::runtime_error("MoE cache requires every expert layer on CUDA; use -ngl all");
        }
        if (!model.moe_cache_config.budget(dev)) {
            continue;
        }
        const auto & ml = model.layers[il];
        const std::array<ggml_tensor *, 4> candidates = {{ml.ffn_gate_exps, ml.ffn_up_exps, ml.ffn_gate_up_exps, ml.ffn_down_exps}};
        std::vector<ggml_tensor *> sources;
        std::ostringstream key;
        key << ggml_backend_dev_name(dev);
        size_t bytes = 0;
        int64_t experts = 0;
        for (size_t role = 0; role < candidates.size(); ++role) {
            auto * w = candidates[role];
            if (!w) {
                continue;
            }
            if (!ggml_backend_buffer_is_host(w->buffer) || !ggml_is_contiguous(w) || w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1 || w->ne[2] > INT32_MAX || w->nb[2] == 0) {
                throw std::runtime_error("MoE cache needs contiguous expert weights in host memory");
            }
            if (ggml_nbytes(w) != moe_mul(w->nb[2], size_t(w->ne[2]))) {
                throw std::runtime_error("MoE cache expert stride does not match its tensor size");
            }
            if (experts && experts != w->ne[2]) {
                throw std::runtime_error("MoE cache expert counts do not match");
            }
            experts = w->ne[2];
            bytes = moe_add(bytes, w->nb[2]);
            key << ':' << role << ':' << int(w->type) << ':' << w->ne[0] << ':' << w->ne[1];
            sources.push_back(w);
            auto * scale = model.w_scales.get(w);
            if (llama_weight_scales::is_block(scale)) {
                if (!ggml_backend_buffer_is_host(scale->buffer) || !ggml_is_contiguous(scale)) {
                    throw std::runtime_error(format("MoE block scales must be contiguous host weights: %s", scale->name));
                }
                bytes = moe_add(bytes, scale->nb[2]);
                key << ":block_scale:" << scale->ne[0] << ':' << scale->ne[1];
                sources.push_back(scale);
            } else if (w->type == GGML_TYPE_NVFP4) {
                for (auto * s : {scale, model.w_scales.get_input(w)}) {
                    if (!s || ggml_is_scalar(s)) {
                        continue;
                    }
                    if (s->type != GGML_TYPE_F32 || !ggml_is_vector(s) || s->ne[0] != experts ||
                            !ggml_is_contiguous(s) || !ggml_backend_buffer_is_host(s->buffer)) {
                        throw std::runtime_error(format("Invalid NVFP4 expert scale: %s", s->name));
                    }
                    bytes = moe_add(bytes, sizeof(float));
                    key << (s == scale ? ":scale" : ":input_scale");
                    sources.push_back(s);
                }
            }
        }
        if (sources.empty()) {
            continue;
        }
        auto & d = p.devices[dev];
        if (!d.compute) {
            for (const auto & b : backends) {
                if (ggml_backend_get_device(b.get()) == dev) {
                    d.compute = b.get();
                }
            }
            if (!d.compute || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) != "CUDA") {
                throw std::runtime_error("MoE cache requires the layer's CUDA backend");
            }
            d.stats.device = ggml_backend_dev_name(dev);
        }
        auto & found = by_layout[key.str()];
        if (!found) {
            p.groups.emplace_back(new impl::group);
            found = p.groups.back().get();
            found->device = &d;
            found->bytes = bytes;
            for (auto * w : sources) {
                found->expert_bytes.push_back(ggml_nbytes(w) / size_t(experts));
            }
        }
        auto & g = *found;
        auto & l = p.layers[int(il)];
        l.id = int(il);
        l.index = int(g.layers.size());
        l.pool = &g;
        l.sources = std::move(sources);
        l.pinned.assign(l.sources.size(), false);
        l.mapping.assign(size_t(experts), -1);
        g.layers.push_back(l.id);
        g.total_experts = moe_add(g.total_experts, size_t(experts));
        g.max_experts = std::max(g.max_experts, size_t(experts));
        d.stats.host_bytes = moe_add(d.stats.host_bytes, moe_mul(size_t(experts), bytes));
        for (size_t i = 0; i < l.sources.size(); ++i) {
            p.weights[l.sources[i]] = {l.id, i};
        }
    }
    for (auto & item : p.devices) {
        auto dev = item.first;
        auto & d = item.second;
        size_t minimum = 0;
        size_t full = 0;
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));
        for (auto & gp : p.groups) {
            auto & g = *gp;
            if (g.device != &d) {
                continue;
            }
            g.n_slots = moe_mul(g.max_experts, model.moe_cache_config.prefill_double ? 2 : 1);
            if (g.n_slots > INT32_MAX || g.total_experts > INT32_MAX) {
                throw std::runtime_error("MoE cache has too many slots");
            }
            minimum = moe_add(minimum, moe_mul(g.n_slots, g.bytes));
            minimum = moe_add(minimum, moe_mul(g.expert_bytes.size(), alignment + 1024));
            full = moe_add(full, moe_mul(std::max(g.n_slots, g.total_experts), g.bytes));
        }
        const size_t budget = model.moe_cache_config.budget(dev);
        if (budget < minimum) {
            throw std::runtime_error(d.stats.device + " MoE cache needs at least " + std::to_string(minimum / 1048576 + (minimum % 1048576 != 0)) + " MiB for its expert layouts");
        }
        size_t remaining = budget - minimum;
        for (auto & gp : p.groups) {
            auto & g = *gp;
            if (g.device != &d) {
                continue;
            }
            const size_t need = moe_mul(std::max(g.n_slots, g.total_experts), g.bytes);
            const size_t share = size_t((long double)(budget - minimum) * need / full);
            const size_t extra = std::min({remaining / g.bytes, share / g.bytes, std::max(g.n_slots, g.total_experts) - g.n_slots});
            g.n_slots += extra;
            remaining -= extra * g.bytes;
            g.ctx.reset(ggml_init({moe_mul(g.expert_bytes.size(), ggml_tensor_overhead()), nullptr, true}));
            if (!g.ctx) {
                throw std::runtime_error("failed to allocate MoE cache metadata");
            }
            const auto & l = p.layers.at(g.layers.front());
            for (size_t i = 0; i < l.sources.size(); ++i) {
                const auto * w = l.sources[i];
                // MUL_MAT_ID indexes the two NVFP4 scale vectors by the same slots as the weights.
                auto * bank = ggml_is_vector(w) && l.mapping.size() > 1
                    ? ggml_new_tensor_1d(g.ctx.get(), w->type, int64_t(g.n_slots))
                    : ggml_new_tensor_3d(g.ctx.get(), w->type, w->ne[0], w->ne[1], int64_t(g.n_slots));
                ggml_format_name(bank, "moe_cache_%d_%zu", l.id, i);
                g.banks.push_back(bank);
            }
            auto buft = ggml_backend_dev_buffer_type(dev);
            const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(g.ctx.get(), buft);
            d.stats.cache_bytes = moe_add(d.stats.cache_bytes, size);
            if (model.moe_cache_config.prefill_double) {
                d.stats.prefill_bytes = moe_add(d.stats.prefill_bytes, moe_mul(2 * g.max_experts, g.bytes));
            }
            if (d.stats.cache_bytes > budget) {
                throw std::runtime_error("MoE cache padding exceeds its device budget");
            }
            if (p.no_alloc) {
                g.buffer.reset(ggml_backend_buft_alloc_buffer(buft, 0));
                for (auto * w : g.banks) {
                    w->buffer = g.buffer.get();
                }
            } else {
                g.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(g.ctx.get(), buft));
            }
            if (!g.buffer) {
                throw std::runtime_error("failed to allocate GPU expert cache");
            }
            ggml_backend_buffer_set_usage(g.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (!p.no_alloc) {
                ggml_backend_buffer_clear(g.buffer.get(), 0);
                g.slots.resize(g.n_slots);
                for (auto & ready : g.ready) {
                    ready.reset(ggml_backend_event_new(dev));
                    if (!ready) {
                        throw std::runtime_error("MoE cache requires CUDA events");
                    }
                }
            }
        }
        d.stats.staging_bytes = 4 * 1024 * 1024;
        if (!p.no_alloc) {
            d.copy.reset(ggml_backend_dev_init(dev, nullptr));
            auto host = ggml_backend_dev_host_buffer_type(dev);
            d.staging.reset(host ? ggml_backend_buft_alloc_buffer(host, d.stats.staging_bytes) : nullptr);
            d.staging_done.reset(ggml_backend_event_new(dev));
            if (!d.copy || !d.staging || !d.staging_done || ggml_backend_buffer_get_type(d.staging.get()) != host) {
                throw std::runtime_error("failed to allocate MoE pinned staging buffer");
            }
            ggml_backend_event_record(d.staging_done.get(), d.copy.get());
            auto reg = ggml_backend_dev_backend_reg(dev);
            auto register_host = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer_explicit");
            d.unregister_host = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer_explicit");
            if (register_host && d.unregister_host) {
                for (auto & item_layer : p.layers) {
                    auto & l = item_layer.second;
                    if (l.pool->device != &d) {
                        continue;
                    }
                    for (size_t b = 0; b < l.sources.size(); ++b) {
                        auto * w = l.sources[b];
                        const size_t bytes = ggml_nbytes(w);
                        if (bytes <= model.moe_cache_config.pin_bytes - d.stats.pinned_bytes) {
                            d.registrations.push_back(w->data);
                            if (register_host(w->data, bytes)) {
                                l.pinned[b] = true;
                                d.stats.pinned_bytes += bytes;
                            } else {
                                d.registrations.pop_back();
                            }
                        }
                    }
                }
            }
        }
    }
    if (!p.no_alloc && !model.moe_cache_config.device_bytes.empty() && p.layers.empty()) {
        throw std::runtime_error("MoE cache devices have no supported expert layers");
    }
}

llama_moe_cache_t10::~llama_moe_cache_t10() = default;

int llama_moe_cache_t10::layer_for(const ggml_tensor * weight) const {
    const auto it = pimpl->weights.find(weight);
    return it == pimpl->weights.end() ? -1 : it->second.first;
}

ggml_tensor * llama_moe_cache_t10::weight_for(const ggml_tensor * weight) const {
    const auto & entry = pimpl->weights.at(weight);
    return pimpl->layers.at(entry.first).pool->banks.at(entry.second);
}

ggml_backend_t llama_moe_cache_t10::backend_for(int layer) const {
    return pimpl->layers.at(layer).pool->device->compute;
}

bool llama_moe_cache_t10::owns(const ggml_tensor * tensor) const {
    return strncmp(tensor->name, "moe_cache_ids-", 14) == 0 || (pimpl->model.moe_cache_config.trace && strncmp(tensor->name, "ffn_moe_topk-", 13) == 0);
}

bool llama_moe_cache_t10::evaluate(ggml_tensor * tensor, bool ask) {
    if (ask) {
        return owns(tensor);
    }
    if (strncmp(tensor->name, "ffn_moe_topk-", 13) == 0) {
        if (tensor->type != GGML_TYPE_I32 || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            throw std::runtime_error("invalid MoE trace tensor");
        }
        std::vector<uint8_t> raw(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
        std::ostringstream row;
        row << "LLAMA_MOE_ROUTE {\"layer\":" << std::stoi(tensor->name + 13) << ",\"tokens\":" << tensor->ne[1] << ",\"ids\":[";
        for (int64_t t = 0; t < tensor->ne[1]; ++t) {
            for (int64_t k = 0; k < tensor->ne[0]; ++k) {
                int32_t id;
                memcpy(&id, raw.data() + t * tensor->nb[1] + k * tensor->nb[0], sizeof(id));
                row << (t || k ? "," : "") << id;
            }
        }
        row << "]}\n";
        LLAMA_LOG_INFO("%s", row.str().c_str());
        return true;
    }
    const int layer = std::stoi(tensor->name + 14);
    pimpl->ensure(pimpl->layers.at(layer), tensor);
    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache_t10::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    for (const auto & d : pimpl->devices) {
        result[ggml_backend_dev_buffer_type(d.first)] += d.second.stats.cache_bytes;
        result[ggml_backend_cpu_buffer_type()] += d.second.stats.staging_bytes;
    }
    return result;
}

std::vector<llama_moe_cache_stats> llama_moe_cache_t10::stats() const {
    std::vector<llama_moe_cache_stats> result;
    for (const auto & d : pimpl->devices) {
        result.push_back(d.second.stats);
    }
    return result;
}

void llama_moe_cache_t10::print_stats() const {
    for (const auto & s : stats()) {
        LLAMA_LOG_INFO("LLAMA_MOE_CACHE {\"device\":\"%s\",\"cache_bytes\":%" PRIu64 ",\"prefill_bytes\":%" PRIu64 ",\"host_bytes\":%" PRIu64 ",\"pinned_bytes\":%" PRIu64 ",\"staging_bytes\":%" PRIu64 ",\"requests\":%" PRIu64 ",\"hits\":%" PRIu64 ",\"misses\":%" PRIu64 ",\"miss_bytes\":%" PRIu64 ",\"h2d_bytes\":%" PRIu64 ",\"copy_wait_us\":%" PRIu64 ",\"decode_miss_bytes\":%" PRIu64 ",\"prefill_h2d_bytes\":%" PRIu64 "}\n", s.device.c_str(), s.cache_bytes, s.prefill_bytes, s.host_bytes, s.pinned_bytes, s.staging_bytes, s.requests, s.hits, s.misses, s.miss_bytes, s.h2d_bytes, s.copy_wait_us, s.decode_miss_bytes, s.prefill_h2d_bytes);
    }
}

bool llama_moe_cache_t10::empty() const {
    return pimpl->layers.empty();
}

void llama_moe_cache_t10::validate_graph(ggml_cgraph * graph, ggml_backend_sched_t sched) const {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        for (auto * src : node->src) {
            if (src && layer_for(src->view_src ? src->view_src : src) >= 0) {
                throw std::runtime_error("expert graph bypassed the MoE cache: " + std::string(src->name));
            }
        }
        if (node->op != GGML_OP_MUL_MAT_ID && !(node->op == GGML_OP_MUL_MAT_FP8_BLOCK && node->src[3])) {
            continue;
        }
        if (!sched) {
            continue;
        }
        auto backend = ggml_backend_sched_get_tensor_backend(sched, node);
        if (!pimpl->no_alloc && (!backend || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)))) != "CUDA")) {
            throw std::runtime_error("expert matrix multiplication was not assigned to CUDA: " + std::string(node->name));
        }
        for (const auto & gp : pimpl->groups) {
            if (std::find(gp->banks.begin(), gp->banks.end(), node->src[0]) != gp->banks.end() && backend != gp->device->compute) {
                throw std::runtime_error("cached expert matrix multiplication moved to another backend");
            }
        }
    }
}

void llama_moe_cache_t10::invalidate() {
    for (auto & d : pimpl->devices) {
        ggml_backend_synchronize(d.second.compute);
        ggml_backend_synchronize(d.second.copy.get());
    }
    for (auto & gp : pimpl->groups) {
        for (size_t s = 0; s < gp->slots.size(); ++s) {
            pimpl->evict(*gp, s);
        }
        gp->prefetched = {{-1, -1}};
    }
}
