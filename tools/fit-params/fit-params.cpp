#include "llama.h"

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "build-info.h"
#include "speculative.h"
#include "mtmd.h"
#include "ggml-cpp.h"
#include <nlohmann/json.hpp>

#include <cinttypes>
#include <numeric>
#include <set>
#include <cmath>
#include <iomanip>
#include <limits>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

// satisfies -Wmissing-declarations
int llama_fit_params(int argc, char ** argv);

using json = nlohmann::ordered_json;

static void fit_reserve_mmproj(common_params & params) {
    if (params.mmproj.path.empty() || params.no_mmproj) {
        return;
    }
    auto mp = mtmd_context_params_default();
    mp.use_gpu = params.mmproj_use_gpu;
    mp.device = params.mmproj_device;
    mp.n_threads = params.cpuparams.n_threads;
    mp.flash_attn_type = params.flash_attn_type;
    mp.image_min_tokens = params.image_min_tokens;
    mp.image_max_tokens = params.image_max_tokens;
    mp.batch_max_tokens = params.mtmd_batch_max_tokens;
    mp.warmup = true;
    params.fit_params_reserve = mtmd_get_memory_usage(params.mmproj.path.c_str(), mp).backend_mem_usage;
    if (params.fit_params_reserve.empty()) {
        throw std::runtime_error("failed to measure mmproj memory");
    }
}

static json fit_host_transfers(const std::vector<ggml_backend_dev_t> & devices) {
    const size_t bytes = 16 * 1024 * 1024;
    struct transfer {
        ggml_backend_ptr backend;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr host;
        ggml_backend_buffer_ptr gpu;
        ggml_tensor * tensor;
    };
    std::vector<transfer> transfers;
    for (auto dev : devices) {
        transfer t;
        t.backend.reset(ggml_backend_dev_init(dev, nullptr));
        t.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!t.backend || !t.ctx) {
            throw std::runtime_error("failed to initialize H2D measurement");
        }
        t.tensor = ggml_new_tensor_1d(t.ctx.get(), GGML_TYPE_F32, bytes / sizeof(float));
        auto host = ggml_backend_dev_host_buffer_type(dev);
        t.host.reset(host ? ggml_backend_buft_alloc_buffer(host, bytes) : nullptr);
        t.gpu.reset(ggml_backend_alloc_ctx_tensors(t.ctx.get(), t.backend.get()));
        if (!t.host || ggml_backend_buffer_get_type(t.host.get()) != host || !t.gpu) {
            throw std::runtime_error("failed to allocate pinned H2D measurement buffers");
        }
        std::fill_n(static_cast<float *>(ggml_backend_buffer_get_base(t.host.get())), bytes / sizeof(float), 1.25f);
        transfers.push_back(std::move(t));
    }
    json rows = json::array();
    for (size_t mode = 0; mode <= devices.size(); ++mode) {
        const bool concurrent = mode == devices.size();
        std::vector<double> times;
        for (int repeat = 0; repeat < 10; ++repeat) {
            const auto start = ggml_time_us();
            for (size_t i = 0; i < transfers.size(); ++i) {
                if (concurrent || i == mode) {
                    auto & t = transfers[i];
                    ggml_backend_tensor_set_async(t.backend.get(), t.tensor, ggml_backend_buffer_get_base(t.host.get()), 0, bytes);
                }
            }
            for (size_t i = 0; i < transfers.size(); ++i) {
                if (concurrent || i == mode) {
                    ggml_backend_synchronize(transfers[i].backend.get());
                }
            }
            if (repeat) {
                times.push_back(std::max<int64_t>(1, ggml_time_us() - start));
            }
        }
        std::sort(times.begin(), times.end());
        const double us = times[times.size() / 2];
        rows.push_back({{"source", "host_pinned"}, {"destination", concurrent ? "all_selected_devices" : ggml_backend_dev_name(devices[mode])},
            {"bytes_per_device", bytes}, {"concurrent", concurrent}, {"median_us", us},
            {"aggregate_bytes_per_second", bytes * (concurrent ? devices.size() : 1) * 1e6 / us}});
    }
    std::vector<float> data(bytes / sizeof(float));
    for (auto & t : transfers) {
        ggml_backend_tensor_get(t.tensor, data.data(), 0, bytes);
        if (!std::all_of(data.begin(), data.end(), [](float x) { return x == 1.25f; })) {
            throw std::runtime_error("H2D verification failed");
        }
    }
    return rows;
}

static json fit_transfers(const std::vector<ggml_backend_dev_t> & devices) {
    json result = json::array();
    for (auto src : devices) {
        for (auto dst : devices) {
            if (src == dst) {
                continue;
            }
            ggml_backend_ptr bs(ggml_backend_dev_init(src, nullptr));
            ggml_backend_ptr bd(ggml_backend_dev_init(dst, nullptr));
            if (!bs || !bd) {
                throw std::runtime_error("failed to initialize copy backends");
            }
            for (size_t bytes : {size_t(16 * 1024), size_t(16 * 1024 * 1024)}) {
                ggml_context_ptr cs(ggml_init({ggml_tensor_overhead(), nullptr, true}));
                ggml_context_ptr cd(ggml_init({ggml_tensor_overhead(), nullptr, true}));
                auto * ts = ggml_new_tensor_1d(cs.get(), GGML_TYPE_F32, bytes / sizeof(float));
                auto * td = ggml_new_tensor_1d(cd.get(), GGML_TYPE_F32, bytes / sizeof(float));
                ggml_backend_buffer_ptr as(ggml_backend_alloc_ctx_tensors(cs.get(), bs.get()));
                ggml_backend_buffer_ptr ad(ggml_backend_alloc_ctx_tensors(cd.get(), bd.get()));
                if (!as || !ad) {
                    throw std::runtime_error("failed to allocate copy buffers");
                }
                std::vector<float> data(bytes / sizeof(float), 1.25f);
                ggml_backend_tensor_set(ts, data.data(), 0, bytes);
                std::vector<double> times;
                for (int i = 0; i < 10; ++i) {
                    const auto start = ggml_time_us();
                    ggml_backend_tensor_copy_async(bs.get(), bd.get(), ts, td);
                    ggml_backend_synchronize(bs.get());
                    ggml_backend_synchronize(bd.get());
                    if (i > 0) {
                        times.push_back(std::max<int64_t>(1, ggml_time_us() - start));
                    }
                }
                ggml_backend_tensor_get(td, data.data(), 0, bytes);
                if (!std::all_of(data.begin(), data.end(), [](float x) { return x == 1.25f; })) {
                    throw std::runtime_error("device copy verification failed");
                }
                std::sort(times.begin(), times.end());
                const auto us = times[times.size() / 2];
                result.push_back({{"source", ggml_backend_dev_name(src)}, {"destination", ggml_backend_dev_name(dst)},
                    {"bytes", bytes}, {"median_us", us}, {"bytes_per_second", bytes * 1e6 / us},
                    {"path", "ggml_backend_tensor_copy_async"}});
            }
        }
    }
    return result;
}

static json fit_candidate(common_params params, const std::string & name, bool fit) {
    json result = {{"name", name}, {"feasible", false}};
    const int32_t requested_context = params.n_ctx;
    common_fit_report report;
    if (fit && common_fit_params(params, &report) != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        result["error"] = report.error;
        return result;
    }
    auto s = common_fit_measure(params);
    const size_t nd = s.devices.size();
    if (std::all_of(params.tensor_split, params.tensor_split + nd, [](float x) { return x == 0; })) {
        for (size_t i = 0; i < nd; ++i) { params.tensor_split[i] = float(s.memory[i].free); }
        s = common_fit_measure(params);
    }
    const uint32_t total_layers = s.n_layer + 1;
    result["layers"] = json::array();
    for (size_t i = 0; i < report.layers.size(); ++i) {
        const auto & m = report.layers[i];
        const char * kind = i == s.n_layer ? "output" : i >= s.n_layer - s.n_layer_nextn ? "mtp" : "decoder";
        result["layers"].push_back({{"index", i}, {"kind", kind}, {"model_bytes", m.model}, {"context_bytes", m.context}, {"extra_context_bytes", m.extra_context}});
    }
    result["n_layer_nextn"] = s.n_layer_nextn;
    const uint32_t ngl = params.n_gpu_layers < 0 ? total_layers : std::min<uint32_t>(params.n_gpu_layers, total_layers);
    std::vector<float> splits(nd);
    std::vector<uint32_t> counts(nd, 0);
    for (size_t i = 0; i < nd; ++i) {
        splits[i] = params.tensor_split[i];
        if (i > 0) {
            splits[i] += splits[i - 1];
        }
    }
    if (splits.empty() || splits.back() <= 0) {
        throw std::runtime_error("no device split available");
    }
    const float sum = splits.back();
    for (auto & x : splits) { x /= sum; }
    for (uint32_t il = 0; il < ngl; ++il) {
        const auto id = std::upper_bound(splits.begin(), splits.end(), float(il) / ngl) - splits.begin();
        counts.at(id)++;
    }
    std::vector<std::string> argv = {"--fit", "off", "--fit-policy", "legacy", "--ctx-size", std::to_string(params.n_ctx),
        "--parallel", "1", "--gpu-layers", std::to_string(ngl), "--split-mode", "layer", "--device"};
    std::string order, split, targets;
    json devices = json::array();
    bool feasible = ngl == total_layers && params.split_mode == LLAMA_SPLIT_MODE_LAYER && params.n_ctx == requested_context;
    double max_ratio = 0;
    std::string error;
    for (size_t i = 0; i < nd; ++i) {
        auto dev = s.devices[i];
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        const auto & m = s.memory[i];
        const auto & e = s.extra[i];
        const size_t reserved = params.fit_params_reserve[dev];
        const size_t used = m.model + m.context + m.compute + e.model + e.context + e.compute + reserved;
        const int64_t remaining = m.free - int64_t(used);
        const double ratio = m.total > 0 ? double(m.total - remaining) / m.total : 1.0;
        max_ratio = std::max(max_ratio, ratio);
        if (remaining < int64_t(params.fit_params_target[i])) {
            feasible = false;
            error += std::string(props.name) + " deficit=" + std::to_string(int64_t(params.fit_params_target[i]) - remaining) + " bytes; ";
        }
        devices.push_back({{"name", props.name}, {"id", props.device_id ? props.device_id : ""}, {"description", props.description},
            {"order", i}, {"layers_including_output", counts[i]}, {"total_bytes", m.total}, {"free_before_bytes", m.free},
            {"model_bytes", m.model}, {"context_bytes", m.context}, {"compute_bytes", m.compute},
            {"extra_model_bytes", e.model}, {"extra_context_bytes", e.context}, {"extra_compute_bytes", e.compute},
            {"component_reserve_bytes", reserved}, {"safety_bytes", params.fit_params_target[i]},
            {"projected_free_bytes", remaining}, {"projected_utilization", ratio}});
        order += (i ? "," : "") + std::string(props.name);
        std::ostringstream weight;
        weight << std::setprecision(std::numeric_limits<float>::max_digits10) << params.tensor_split[i];
        split += (i ? "," : "") + weight.str();
        targets += (i ? "," : "") + std::to_string(params.fit_params_target[i] / (1024 * 1024));
    }
    for (const auto & override : params.tensor_buft_overrides) {
        if (override.pattern) {
            feasible = false;
            error += "tensor buffer override requires CPU fallback or unsupported layout; ";
            break;
        }
    }
    if (ngl != total_layers) { error += "not all computation layers fit on GPU; "; }
    if (params.n_ctx != requested_context) { error += "fitting changed the requested context; "; }
    argv.push_back(order);
    argv.insert(argv.end(), {"--tensor-split", split, "--fit-target", targets});
    if (params.mmproj_device) {
        argv.insert(argv.end(), {"--mmproj-device", ggml_backend_dev_name(params.mmproj_device)});
    }
    if (!params.speculative.draft.devices.empty()) {
        std::string draft_devices;
        for (auto dev : params.speculative.draft.devices) {
            if (dev) { draft_devices += (draft_devices.empty() ? "" : ",") + std::string(ggml_backend_dev_name(dev)); }
        }
        argv.insert(argv.end(), {"--device-draft", draft_devices});
    }
    result["feasible"] = feasible;
    result["error"] = error;
    result["devices"] = devices;
    result["argv"] = argv;
    result["context"] = params.n_ctx;
    result["cache_type_k"] = ggml_type_name(params.cache_type_k);
    result["cache_type_v"] = ggml_type_name(params.cache_type_v);
    result["max_projected_utilization"] = max_ratio;
    result["host_model_bytes"] = s.memory.back().model;
    result["host_context_bytes"] = s.memory.back().context;
    result["moe_cache"] = json::array();
    for (const auto & c : s.moe_cache) {
        result["moe_cache"].push_back({{"device", c.device}, {"cache_bytes", c.cache_bytes},
            {"prefill_bytes", c.prefill_bytes}, {"host_bytes", c.host_bytes}, {"staging_bytes", c.staging_bytes}});
    }
    return result;
}

static int fit_json(common_params params, const std::vector<std::string> & base_argv) {
    // Match the paired target and draft contexts used by llama-server.
    params.speculative.draft.ctx_paired = true;
    if (params.fit_params_candidates && !params.fit_params) {
        throw std::runtime_error("--fit-candidates conflicts with --fit off");
    }
    for (size_t i = 0; i < llama_max_devices(); ++i) {
        if (!std::isfinite(params.tensor_split[i]) || params.tensor_split[i] < 0) {
            throw std::runtime_error("invalid tensor split");
        }
    }
    if (params.n_parallel < 0) { params.n_parallel = 1; }
    if (params.n_parallel != 1 || params.n_ctx <= 0 || params.split_mode != LLAMA_SPLIT_MODE_LAYER || params.no_kv_offload || params.no_op_offload) {
        throw std::runtime_error("candidate output requires -np 1, explicit -c, layer split and GPU cache/operation offload");
    }
    const auto limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = limits.total;
    params.n_outputs_max_per_seq = limits.per_seq;
    const auto original = common_fit_measure(params);
    const size_t nd = original.devices.size();
    if (nd != 2 && nd != 3) { throw std::runtime_error("candidate output requires two or three devices"); }
    for (size_t i = nd; i < llama_max_devices(); ++i) {
        if (params.tensor_split[i] != 0) { throw std::runtime_error("tensor split exceeds the selected device count"); }
    }
    for (auto dev : original.devices) {
        if (std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) != "CUDA") {
            throw std::runtime_error("candidate output requires CUDA devices");
        }
    }
    const bool manual_order = !params.devices.empty();
    const bool manual_split = std::any_of(params.tensor_split, params.tensor_split + llama_max_devices(), [](float x) { return x != 0; });
    std::map<ggml_backend_dev_t, size_t> margins;
    for (size_t i = 0; i < original.devices.size(); ++i) { margins[original.devices[i]] = params.fit_params_target[i]; }
    if (!params.mmproj.path.empty() && params.mmproj_use_gpu && !params.mmproj_device) { params.mmproj_device = original.devices.front(); }
    fit_reserve_mmproj(params);
    json output = {{"schema_version", 1}, {"build", llama_build_info()}, {"model", params.model.path}, {"base_argv", base_argv},
        {"device_count", nd}, {"n_ctx_train", original.n_ctx_train},
        {"layer_profile", "no_alloc suffix differences; includes cache type and recurrent state"},
        {"graph_search", "all cuts ranked; best eight verified, extended until one fits"}, {"candidates", json::array()}};
    if (!original.moe_cache.empty()) {
        output["layer_profile"] = "resident no_alloc suffix differences for ranking; candidate totals include expert caches";
    }
    if (params.fit_params_transfer) {
        output["transfers"] = fit_transfers(original.devices);
        output["host_transfers"] = fit_host_transfers(original.devices);
    }
    std::vector<int> permutation(nd);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::map<std::string, size_t> seen;
    auto append = [&](common_params candidate, const std::string & name, bool fit) {
        try {
            auto result = fit_candidate(candidate, name, fit);
            json layout = json::array();
            if (result.contains("devices")) {
                for (const auto & dev : result["devices"]) {
                    layout.push_back({dev["id"], dev["layers_including_output"], dev["model_bytes"], dev["context_bytes"],
                        dev["compute_bytes"], dev["extra_model_bytes"], dev["extra_context_bytes"], dev["extra_compute_bytes"]});
                }
            }
            const std::string key = layout.empty() ? name : layout.dump();
            const auto it = seen.find(key);
            if (it == seen.end()) {
                seen[key] = output["candidates"].size();
                result["strategies"] = {name};
                output["candidates"].push_back(result);
            } else {
                output["candidates"][it->second]["strategies"].push_back(name);
            }
        } catch (const std::exception & e) {
            output["candidates"].push_back({{"name", name}, {"feasible", false}, {"error", e.what()}});
        }
    };
    if (params.fit_params_candidates) {
        do {
            common_params p = params;
            p.devices.clear();
            std::string name = "balanced";
            for (size_t i = 0; i < nd; ++i) {
                auto dev = original.devices[permutation[i]];
                p.devices.push_back(dev);
                p.fit_params_target[i] = margins.at(dev);
                name += "-" + std::string(ggml_backend_dev_name(dev));
            }
            p.devices.push_back(nullptr);
            p.fit_policy = "balanced";
            append(p, name, true);
            if (params.speculative.has_dft() && params.speculative.draft.devices.empty() && !manual_split) {
                p.speculative.draft.devices = {original.devices[permutation.back()], nullptr};
                append(p, name + "-draft-output", true);
            }
        } while (!manual_order && !manual_split && std::next_permutation(permutation.begin(), permutation.end()));
        common_params legacy = params;
        legacy.fit_policy = "legacy";
        append(legacy, "legacy-fit", true);
        if (!manual_split) {
            common_params equal = params;
            std::fill_n(equal.tensor_split, nd, 1.0f);
            append(equal, "equal", false);
        }
    } else {
        append(params, params.fit_policy, params.fit_params);
    }
    printf("%s\n", output.dump(2).c_str());
    return std::any_of(output["candidates"].begin(), output["candidates"].end(), [](const json & c) { return c.value("feasible", false); }) ? 0 : 1;
}

int llama_fit_params(int argc, char ** argv) {
    common_params params;

    common_init();

    const bool json_mode = std::any_of(argv + 1, argv + argc, [](const char * s) {
        return std::string(s) == "--fit-json" || std::string(s) == "--fit-candidates" || std::string(s) == "--fit-transfer";
    });
    if (!common_params_parse(argc, argv, params, json_mode ? LLAMA_EXAMPLE_SERVER : LLAMA_EXAMPLE_FIT_PARAMS)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    if (params.fit_params_json) {
        try {
            std::vector<std::string> base_argv;
            for (int i = 1; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg != "--fit-json" && arg != "--fit-candidates" && arg != "--fit-transfer") {
                    base_argv.push_back(arg);
                }
            }
            return fit_json(params, base_argv);
        } catch (const std::exception & e) {
            printf("%s\n", json({{"schema_version", 1}, {"error", e.what()}, {"candidates", json::array()}}).dump(2).c_str());
            return 1;
        }
    }

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (!params.fit_params_print) {
        const common_params_fit_status status = common_fit_params(params);
        mparams = common_model_params_to_llama(params);
        cparams = common_context_params_to_llama(params);
        if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            LOG_ERR("%s: failed to fit CLI arguments to free memory, exiting...\n", __func__);
            exit(1);
        }

        LOG_INF("%s: printing fitted CLI arguments to stdout...\n", __func__);
        common_log_flush(common_log_main());
        printf("-c %" PRIu32 " -ngl %" PRIi32, cparams.n_ctx, mparams.n_gpu_layers);

        size_t nd = llama_max_devices();
        while (nd > 1 && mparams.tensor_split[nd - 1] == 0.0f) {
            nd--;
        }
        if (nd > 1) {
            for (size_t id = 0; id < nd; id++) {
                if (id == 0) {
                    printf(" -ts ");
                }
                printf("%s%" PRIu32, id > 0 ? "," : "", uint32_t(mparams.tensor_split[id]));
            }
        }

        const size_t ntbo = llama_max_tensor_buft_overrides();
        bool any_tbo = false;
        for (size_t itbo = 0; itbo < ntbo && mparams.tensor_buft_overrides[itbo].pattern != nullptr; itbo++) {
            if (itbo == 0) {
                printf(" -ot \"");
            }
            printf("%s%s=%s", itbo > 0 ? "," : "", mparams.tensor_buft_overrides[itbo].pattern, ggml_backend_buft_name(mparams.tensor_buft_overrides[itbo].buft));
            any_tbo = true;
        }
        printf("%s\n", any_tbo ? "\"" : "");
    } else {
        LOG_INF("%s: printing estimated memory in MiB to stdout (device, model, context, compute) ...\n", __func__);
        common_log_flush(common_log_main());

        common_fit_print(params.model.get_paths(), &mparams, &cparams);
    }

    return 0;
}
