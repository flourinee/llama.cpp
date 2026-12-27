"""Make a small Qwen4 multimodal checkpoint with routed experts and an MTP layer."""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf


def quantize_matrix(state, key, weight, expert, quant, reference):
    if quant == "fp8":
        scale = torch.tensor([[1.,2.],[3.,4.]]) * (expert+1)/8192
        state[key] = (weight.float() / scale.repeat_interleave(128,0).repeat_interleave(128,1)).clamp(-448,448).to(torch.float8_e4m3fn)
        state[key+"_scale_inv"] = scale
        return

    if quant == "nvfp4":
        x = weight.float().reshape(weight.shape[0], -1, 16)
        levels = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
        scale2 = torch.tensor([(expert + 1) / 16384])
        scale = (x.abs().amax(-1) / (6 * scale2)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
        d = scale.float().unsqueeze(-1) * scale2
        codes = torch.bucketize(x.abs() / d, (levels[1:] + levels[:-1]) / 2)
        if reference:
            state[key] = (levels[codes] * x.sign() * d).reshape_as(weight).half()
            return
        codes = (codes + 8 * (x < 0)).reshape_as(weight).byte()
        state[key] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        state[key + "_scale"] = scale
        state[key + "_scale_2"] = scale2
        state[key.removesuffix("weight") + "input_scale"] = torch.tensor([(expert + 1) / 128])
        return

    size = 32 if key.startswith("mtp.") else 128
    x = weight.float().reshape(weight.shape[0], -1, size)
    scale = (x.abs().amax(-1) / 7).clamp_min(2**-14).half()
    signed = torch.round(x / scale.unsqueeze(-1)).clamp(-8, 7)
    if reference:
        state[key] = (signed * scale.unsqueeze(-1)).reshape_as(weight).half()
        return
    codes = (signed.int() + 8).reshape(weight.shape[0], -1, 8)
    state[key + "_packed"] = (codes << (4 * torch.arange(8, dtype=torch.int32))).sum(-1, dtype=torch.int32)
    state[key + "_shape"] = torch.tensor(weight.shape)
    state[key + "_scale"] = scale


def make_draft(directory, vocab_size, hidden):
    directory.mkdir(parents=True, exist_ok=True)
    config = {"architectures": ["DFlash2DraftModel"], "model_type": "dflash2",
              "vocab_size": vocab_size, "hidden_size": hidden, "intermediate_size": hidden,
              "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
              "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
              "dflash_config": {"block_size": 8, "target_layer_ids": [1, 3], "mask_token_id": 1,
                                "conv_kernel_size": 3, "conv_group_size": 32, "selector_rank": 16,
                                "selector_top_k": 4, "causal": True}}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    def matrix(*shape):
        return (torch.randn(*shape) * 0.01).half()
    def norm(n):
        return torch.ones(n, dtype=torch.float16)
    tensors = {
        "fc.weight": matrix(hidden, 2 * hidden), "hidden_norm.weight": norm(hidden), "norm.weight": norm(hidden),
        "candidate_selector.predecessor_codebook": matrix(vocab_size, 16),
        "candidate_selector.successor_codebook": matrix(vocab_size, 16),
        "candidate_selector.hidden_projection.weight": matrix(16, hidden),
        "layers.0.input_layernorm.weight": norm(hidden), "layers.0.post_attention_layernorm.weight": norm(hidden),
    }
    for proj, size in (("q", hidden), ("k", 128), ("v", 128), ("o", hidden)):
        tensors[f"layers.0.self_attn.{proj}_proj.weight"] = matrix(size, hidden)
    for proj in ("q", "k"):
        tensors[f"layers.0.self_attn.{proj}_norm.weight"] = norm(128)
    for proj in ("gate", "up", "down"):
        tensors[f"layers.0.mlp.{proj}_proj.weight"] = matrix(hidden, hidden)
    for branch in ("attention", "mlp"):
        tensors[f"layers.0.{branch}_conv.base_kernel"] = matrix(2, 3, hidden)
        tensors[f"layers.0.{branch}_conv.kernel_projection.weight"] = matrix(6 * (hidden // 32), hidden)
    save_file(tensors, directory / "model.safetensors")


def main(directory, ple, quant, reference, draft):
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(143)
    torch.set_num_threads(1)
    vocab = gguf.GGUFReader(ROOT / "models/ggml-vocab-gpt-2.gguf").fields
    tokens = vocab["tokenizer.ggml.tokens"].contents()
    merges = [tuple(pair.split(" ")) for pair in vocab["tokenizer.ggml.merges"].contents()]
    tokenizer = Tokenizer(models.BPE({word: i for i, word in enumerate(tokens)}, merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|endoftext|>", bos_token="<|endoftext|>")
    special = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|im_start|>", "<|im_end|>"]
    tok.add_special_tokens({"additional_special_tokens": special})
    tok.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}assistant: "
    tok.save_pretrained(directory)
    h = 256
    layers = ["linear_attention"]*3 + ["full_attention"]
    text = Qwen4ExpTextConfig(hidden_size=h, vocab_size=len(tok), num_hidden_layers=8, layer_types=layers*2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, hc_count=4, hc_lowrank=32,
        moe_intermediate_size=h, shared_expert_intermediate_size=h, num_experts=8, num_experts_per_tok=2,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=128, linear_value_head_dim=128,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=32, indexer_compress_ratio=4,
        max_position_embeddings=1024, ple_layer_ids=[2] if ple else [], ple_embed_dim=h,
        ngram_size=3, heads_per_ngram=1, ngram_vocab_size_base=127, split_ngram_parts=2, eos_token_id=tok.eos_token_id,
        rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5,
                         "mrope_section":[12,10,10],"mrope_interleaved":True})
    vision = Qwen4ExpVisionConfig(depth=2, hidden_size=128, intermediate_size=256, num_heads=4,
        patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=h, num_position_embeddings=64)
    cfg = Qwen4ExpConfig(text_config=text, vision_config=vision, image_token_id=tok.convert_tokens_to_ids(special[2]),
        video_token_id=tok.convert_tokens_to_ids(special[3]), vision_start_token_id=tok.convert_tokens_to_ids(special[0]),
        vision_end_token_id=tok.convert_tokens_to_ids(special[1]), tie_word_embeddings=True)
    model = Qwen4ExpForConditionalGeneration(cfg)
    state = {name: (tensor.half() if tensor.is_floating_point() else tensor).contiguous()
             for name,tensor in model.state_dict().items()}
    for name in list(state):
        if name.endswith(".ngram_embedding.weight"):
            prefix = name.removesuffix(".weight")
            scale = torch.tensor([1/256], dtype=torch.float32)
            for i, part in enumerate(state.pop(name).chunk(2, dim=0)):
                state[f"{prefix}.shard_{i}.weight"] = (part.float()/scale).clamp(-448,448).to(torch.float8_e4m3fn)
            state[prefix+".weight_scale"] = scale
    for name in list(state):
        if name.startswith("model.language_model.layers.7."):
            state[name.replace("model.language_model.layers.7.", "mtp.layers.0.")] = state[name].clone()
        if name.startswith("model.language_model.hyper_connection_mixer."):
            state[name.replace("model.language_model.", "mtp.")] = state[name].clone()
    state["mtp.pre_fc_norm_embedding.weight"] = torch.zeros(h, dtype=torch.float16)
    state["mtp.pre_fc_norm_hidden.weight"] = torch.zeros(4*h, dtype=torch.float16)
    state["mtp.fc_embedding.weight"] = torch.eye(h, dtype=torch.float16)
    state["mtp.fc_hidden.weight"] = torch.eye(h, dtype=torch.float16)
    for name in list(state):
        if not name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            continue
        packed = state.pop(name)
        for expert, matrix in enumerate(packed):
            parts = zip(("gate","up"),matrix.chunk(2,dim=0)) if name.endswith("gate_up_proj") else [("down",matrix)]
            for proj, weight in parts:
                key = name.rsplit(".",1)[0]+f".{expert}.{proj}_proj.weight"
                quantize_matrix(state, key, weight, expert, quant, reference)
    if quant == "int4":
        for name in list(state):
            if name.startswith("model.language_model.") and name.endswith((".self_attn.o_proj.weight", ".linear_attn.in_proj_qkv.weight", ".linear_attn.out_proj.weight")):
                quantize_matrix(state, name, state.pop(name), 0, quant, reference)
    cfg.architectures = ["Qwen4ExpForConditionalGeneration"]
    conf = cfg.to_dict()
    conf["text_config"]["mtp_num_hidden_layers"] = 1
    if quant == "fp8":
        conf["quantization_config"] = {"quant_method":"fp8","weight_block_size":[128,128],"activation_scheme":"dynamic"}
    elif not reference:
        conf["architectures"] = ["Qwen4MoeForConditionalGeneration"]
        if quant == "nvfp4":
            modules = {key.split(".experts.")[0] + ".experts" for key in state if ".experts." in key}
            conf["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {k: {"quant_algo": "NVFP4", "group_size": 16} for k in sorted(modules)}}
        else:
            def group(size, target):
                return {"format": "pack-quantized", "targets": [target], "weights": {
                    "num_bits": 4, "type": "int", "strategy": "group", "group_size": size, "symmetric": True}}
            conf["quantization_config"] = {"quant_method": "compressed-tensors", "format": "pack-quantized",
                "config_groups": {"group_0": group(128, "Linear"), "group_1": group(32, r"re:^mtp\..*\.experts\..*")}}
    (directory/"config.json").write_text(json.dumps(conf),encoding="utf8")
    (directory/"preprocessor_config.json").write_text(json.dumps({"image_mean":[0.5]*3,"image_std":[0.5]*3,
        "size":{"shortest_edge":1024,"longest_edge":16384},"patch_size":16,"merge_size":2,"temporal_patch_size":2}),encoding="utf8")
    # Put each expert and its scale on opposite shards so conversion exercises the weight index.
    shards = [{}, {}]
    weight_map = {}
    for i, (key, value) in enumerate(state.items()):
        shard = i % 2
        if ".experts." in key:
            expert = int(key.split(".experts.")[1].split(".")[0])
            shard = (expert + int(key.endswith(("_scale_inv", "_scale", "_scale_2")))) % 2
        weight_map[key] = f"model-{shard+1:05d}-of-00002.safetensors"
        shards[shard][key] = value.clone()
    for i, tensors in enumerate(shards):
        save_file(tensors, directory/f"model-{i+1:05d}-of-00002.safetensors")
    (directory/"model.safetensors.index.json").write_text(json.dumps({"weight_map":weight_map}),encoding="utf8")
    if draft:
        make_draft(draft, len(tok), h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--ple", action="store_true", help="Include sharded n-gram embeddings with a shared FP8 scale")
    parser.add_argument("--quant", choices=["fp8", "nvfp4", "int4"], default="fp8")
    parser.add_argument("--reference", action="store_true", help="Save independently decoded 4-bit weights as FP16")
    parser.add_argument("--draft", type=Path, help="Separate output directory for a small DFlash2 draft")
    args = parser.parse_args()
    if args.reference and args.quant == "fp8":
        parser.error("--reference requires --quant nvfp4 or int4")
    if args.draft and args.draft.resolve() == args.directory.resolve():
        parser.error("use a separate draft directory")
    main(args.directory, args.ple, args.quant, args.reference, args.draft)
