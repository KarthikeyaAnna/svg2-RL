"""FAST_TRAIN=1: the same training step, computed faster. Same loss, same gradient up to rounding, same videos, order and number of steps (tests/test_core_fast.py, tests/test_core_fast_run.py, analysis/fast_check.py, analysis/micro.py).
 vis      the frozen vision tower's attention windows go through the card in one batch per window size, not one by one in a Python loop
 attn     the rows of the sequence whose mask is plain causal use the flash kernel; only the other rows (the slots) use the kernel with a mask
 compile  each decoder layer is one compiled graph: fewer passes over memory, and the compiler decides which activations to keep and which to recompute (half of what it would like to keep)
 ckpt     a whole decoder layer is recomputed in the backward (gradient checkpointing) only as far as the video would not fit otherwise
kt_D.py also prepares the videos in processes when FAST_TRAIN=1 (threads do not make Python code faster)."""
import os, json, types, torch, torch.nn.functional as F
ON = dict(vis=False, attn=False, compile=False); G = dict(room=0.0); _old = {}; GB = 2 ** 30
# ---------------------------------------------------------------- attention
def causal_rows(m):
    """number of leading rows of the additive mask (1, 1, L, L) that are plain causal"""
    ok = m[0, 0] == 0; L = ok.shape[0]; n = ok.sum(1) == torch.arange(1, L + 1, device=ok.device); return L if bool(n.all()) else int((~n).nonzero()[0])
def plan(m):
    """once per video: the mask without its leading plain causal rows; split() sees from the shapes how many rows were left out. Two rows always stay: without any mask transformers would make its own from the
    position numbers, which is wrong for our slots, and shapes of 0 or 1 would be compiled again. It stays a view of block_mask's padded storage: the kernel asks for rows of a multiple of 8, and one graph then serves every length."""
    P = min(causal_rows(m), m.shape[-1] - 2); return m[:, :, P:] if P > 1 else m
def split(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    if attention_mask is None or attention_mask.dim() != 4 or attention_mask.shape[-2] == query.shape[2]: return _old["sdpa"](module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    L = query.shape[2]; P = L - attention_mask.shape[-2]; r = getattr(module, "num_key_value_groups", 1)
    if r > 1: key, value = (x[:, :, None].expand(-1, -1, r, -1, -1).reshape(x.shape[0], -1, L, x.shape[-1]) for x in (key, value))
    a = F.scaled_dot_product_attention(query[:, :, :P], key[:, :, :P], value[:, :, :P], is_causal=True, scale=scaling); b = F.scaled_dot_product_attention(query[:, :, P:], key, value, attn_mask=attention_mask, scale=scaling)
    return torch.cat([a, b], 2).transpose(1, 2).contiguous(), None
# ---------------------------------------------------------------- vision tower (Qwen2.5-VL, 3B and 7B)
_win = {}
def _windows(cu):
    """[(window size, token numbers [windows, size], or None if all windows have this size)] for the tower's window borders"""
    k = id(cu)
    if k not in _win:
        c = cu.tolist(); by = {}; [by.setdefault(b - a, []).append(a) for a, b in zip(c, c[1:])]; _win.clear() if len(_win) > 4 else None
        _win[k] = (cu, [(n, None if len(by) == 1 else (torch.tensor(a, device=cu.device)[:, None] + torch.arange(n, device=cu.device)[None])) for n, a in by.items()])
    return _win[k][1]
def vis_attn(rot):
    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kw):
        if not ON["vis"]: return _old["vis"](self, hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kw)
        L = hidden_states.shape[0]; q, k, v = self.qkv(hidden_states).reshape(L, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0); q, k = rot(q, k, *position_embeddings); W = _windows(cu_seqlens)
        f = lambda q, k, v: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=self.scaling).transpose(1, 2)
        if len(W) == 1: n = W[0][0]; out = f(*(x.reshape(L // n, n, *x.shape[1:]) for x in (q, k, v))).reshape(L, -1)
        else:
            out = torch.empty_like(q)
            for n, i in W: out[i] = f(q[i], k[i], v[i])
            out = out.reshape(L, -1)
        return self.proj(out)
    return forward
# ---------------------------------------------------------------- switch on and off
def layers_of(model): return [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer") and hasattr(m, "gradient_checkpointing")]
def set_ckpt(model, n):
    """recompute the first n decoder layers in the backward, keep what the others need"""
    for i, l in enumerate(layers_of(model)): l.gradient_checkpointing = i < n
def n_ckpt(model, L, labels):
    """how many decoder layers must be recomputed for L tokens with `labels` answer tokens. Measured: a kept layer of the 3B needs 67 KB per token on the A6000 (80 used here, times 1.15), more in proportion to the MLP's width;
    one step needs 1.5 GB and 4 copies of the fp32 logits of its answer tokens anyway."""
    n = len(layers_of(model)); c = getattr(model.config, "text_config", model.config); per = 1.15 * L * 80e3 * c.intermediate_size / 11008 / GB; room = G["room"] - 1.5 - labels * c.vocab_size * 16 / GB
    return min(n, max(0, n - int(max(0.0, room) / per)))
def compile_layers(model, on=True):
    import torch._dynamo as D, torch._functorch.config as C; C.activation_memory_budget = 0.5; D.config.cache_size_limit = 64; D.config.suppress_errors = True      # a layer that cannot be compiled runs as before (dynamo prints a warning)
    for l in layers_of(model): l.compile(dynamic=True) if on else setattr(l, "_compiled_call_impl", None)
def install(model):
    """patches once; ON decides at run time what is used"""
    if _old: return
    import transformers.modeling_utils as MU; A = MU.ALL_ATTENTION_FUNCTIONS; _old["sdpa"] = A["sdpa"]; A["sdpa"] = split
    for m in model.modules():
        if type(m).__name__ == "Qwen2_5_VLVisionAttention":
            import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as Q; _old.setdefault("vis", type(m).forward); m.forward = types.MethodType(vis_attn(Q.apply_rotary_pos_emb_vision), m)
def start(model):
    """when training starts: everything on, room for kept activations = the card (never above 42 GB) minus what is in use now, optimiser state and gradients"""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); gpu = torch.cuda.is_available(); ON.update(vis=True, attn=True, compile=os.environ.get("FAST_COMPILE", "1" if gpu else "0") == "1"); f = torch.cuda.mem_get_info() if gpu else (8 * GB, 8 * GB)
    G["room"] = (min(f[1] - 0.6 * GB, 42 * GB) - (f[1] - f[0])) / GB - 2.0; print("FAST_TRAIN on", json.dumps(dict(ON, room_gb=round(G["room"], 1), layers=len(layers_of(model)), layers_recomputed={L: n_ckpt(model, L, L // 8) for L in (2000, 4000, 6000, 8000, 13500)})), flush=True)
def first_step(model):
    """compiled at the first training step, not before: the slot self-test runs without gradients and would need graphs of its own"""
    if ON["compile"] and not G.get("compiled"): compile_layers(model); G["compiled"] = True
def stop(model):
    """decoding runs the plain code"""
    if ON["compile"]: import torch._dynamo.utils as U; print("FAST_TRAIN compiled", json.dumps({k: v for k, v in U.counters["stats"].items()}), "| compiled again", sum(U.counters["recompiles"].values()) if "recompiles" in U.counters else 0, flush=True); compile_layers(model, False); G["compiled"] = False
    set_ckpt(model, 0); ON.update({k: False for k in ON})
