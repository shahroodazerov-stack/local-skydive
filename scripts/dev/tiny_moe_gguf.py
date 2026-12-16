"""Write a tiny random-weight Qwen3-MoE GGUF for tests/test_colab_llamacpp_live.py.

    python scripts/dev/tiny_moe_gguf.py LLAMA_CPP_CHECKOUT OUT.gguf

Uses the checkout's gguf-py and its models/ggml-vocab-qwen2.gguf tokenizer. The model
talks nonsense; it only proves llama-server loads, offloads experts and streams.
"""

import sys

import numpy as np

sys.path.insert(0, f"{sys.argv[1]}/gguf-py")
import gguf  # noqa: E402

vocab_path, out = f"{sys.argv[1]}/models/ggml-vocab-qwen2.gguf", sys.argv[2]
r = gguf.GGUFReader(vocab_path)
w = gguf.GGUFWriter(out, "qwen3moe")
n_vocab = None
for f in r.fields.values():
    if not f.name.startswith("tokenizer."):
        continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = f.types[1]
        if sub == gguf.GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        else:
            vals = [f.parts[i].tolist()[0] for i in f.data]
        if f.name == "tokenizer.ggml.tokens":
            n_vocab = len(vals)
        w.add_array(f.name, vals)
    elif t == gguf.GGUFValueType.STRING:
        w.add_string(f.name, bytes(f.parts[-1]).decode())
    else:
        v = f.parts[-1].tolist()[0]
        if t == gguf.GGUFValueType.UINT32:
            w.add_uint32(f.name, v)
        elif t == gguf.GGUFValueType.BOOL:
            w.add_bool(f.name, bool(v))
        elif t == gguf.GGUFValueType.INT32:
            w.add_int32(f.name, v)
if "tokenizer.chat_template" not in r.fields:
    w.add_chat_template(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
        "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
        "{% for c in m['content'] %}{% if c['type'] == 'text' %}{{ c['text'] }}{% endif %}{% endfor %}"
        "{% endif %}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
E, L, H, HKV, D, NE, NU, FF = 64, 4, 4, 2, 32, 8, 2, 32
w.add_block_count(L)
w.add_context_length(4096)
w.add_embedding_length(E)
w.add_feed_forward_length(FF * NU)
w.add_head_count(H)
w.add_head_count_kv(HKV)
w.add_key_length(D)
w.add_value_length(D)
w.add_rope_freq_base(1e6)
w.add_layer_norm_rms_eps(1e-6)
w.add_expert_count(NE)
w.add_expert_used_count(NU)
w.add_expert_feed_forward_length(FF)
w.add_file_type(1)
rng = np.random.default_rng(0)


def t(name, *shape, f16=True):
    a = (rng.standard_normal(shape[::-1]) * 0.02).astype(np.float16 if f16 else np.float32)
    w.add_tensor(name, a)


t("token_embd.weight", E, n_vocab)
t("output_norm.weight", E, f16=False)
for i in range(L):
    p = f"blk.{i}."
    t(p + "attn_norm.weight", E, f16=False)
    t(p + "attn_q.weight", E, H * D)
    t(p + "attn_k.weight", E, HKV * D)
    t(p + "attn_v.weight", E, HKV * D)
    t(p + "attn_output.weight", H * D, E)
    t(p + "attn_q_norm.weight", D, f16=False)
    t(p + "attn_k_norm.weight", D, f16=False)
    t(p + "ffn_norm.weight", E, f16=False)
    t(p + "ffn_gate_inp.weight", E, NE, f16=False)
    t(p + "ffn_gate_exps.weight", E, FF, NE)
    t(p + "ffn_up_exps.weight", E, FF, NE)
    t(p + "ffn_down_exps.weight", FF, E, NE)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("vocab", n_vocab)
