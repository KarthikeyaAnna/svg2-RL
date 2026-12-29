"""Batched decoding engine (FAST_DEC=1): same model, same prompts, same greedy rules as sg_decode / seq_decode / ctl_decode / _node_pass in kt_D.py, many videos at once.
Executed inside kt_D.py's namespace by run_dev(); core/decode_run.py switches it on. The one-video-at-a-time code stays as it is and is what the speed tables time (baselines/speed_run.py).

What is different, and why the answers stay the same:
  * videos are prepared by separate processes ahead of time (same functions);
  * the vision tower runs all attention windows of one size in one call instead of one call per window;
  * every video has one row in a fixed key/value buffer; each step feeds the next tokens of ALL active videos, each token sees exactly the keys the old mask allowed
    (its video's prompt, its own slot; the list: everything before it; side branches: the list up to their pair; JOINT_SLOTS / SLOTS_SEE_EACH_OTHER: the old joint rule);
  * name slots and side branches are written at the same time as the pair slots / the list: they never see each other;
  * LoRA stays a separate 32-bit product, as in training. FAST_MERGE=1 adds it to the weights once: 16% less time on a 2080 Ti, but on fp16 it moved P(none) to one side (-0.0003 on average, 91 of 132 videos down), so it is off.
What stays: rounding. Another batch shape rounds differently in the last bits, as another card does.
FAST_ROWS = most videos at once (default: what fits), FAST_PREP = preparing processes (6), FAST_VIT=0 = the model's own vision code."""
if os.environ.get("FAST_DEBUG"): import faulthandler; faulthandler.dump_traceback_later(int(os.environ["FAST_DEBUG"]), repeat=True)
import multiprocessing as _mp, heapq as _hq, ctypes as _ct
from concurrent.futures import ProcessPoolExecutor as _PPE
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision as _rot_vis
SIZES = (1, 4, 16, 64, 136, 256, 512, 1024, 2048); _NODE0 = 10 ** 6; _DEAD = -1; _DBG = bool(os.environ.get("FAST_DEBUG")); _MERGE = os.environ.get("FAST_MERGE", "0") == "1"

# ---- preparing videos (child processes; no GPU)
def _prep_init():
    _ct.CDLL(None).prctl(1, 9); torch.set_num_threads(1); os.environ["TOKENIZERS_PARALLELISM"] = "false"
def _row_head(i):
    """everything run_dev() does for one video before the model is asked"""
    global TIME_NORM
    n, v, role = DEVS[i]; TIME_NORM = role in D3_CLOCK
    src = src_of(n, v); prep = prepare_video(src, MAX_FRAMES, MAX_PIXELS); mm = mark_map(prep["cover"]); mm = torch.zeros_like(mm) if BOX_REF else mm; kept = prep["kept"]
    row = dict(source=base_name(n), video_id=v, role=role, n=len(kept), kept=[int(k_) for k_ in kept], times=[round(float(t), 3) for t in prep["times"]],
               vis=(prep["cover"].reshape(prep["cover"].shape[0], -1, len(kept)).max(1) > 0).astype(int).tolist(), gt=[[s, nrm(p), o, sp] for s, p, o, sp in rels_of(SRCS[n]["labels"][v], kept)])
    if GT_OUT: _k = set(kept); row["gt_out"] = sorted({(int(r[0]), nrm(r[1]), int(r[2])) for r in json.loads(SRCS[n]["labels"][v]["relationships"]) if int(r[0]) != int(r[2]) and min(int(r[0]), int(r[2])) >= 0 and not {int(r[0]), int(r[2])} <= _k})
    _tl = vocab_test(n) if VOCAB else None; tail = {}
    if ARM_D == "CTL": pairs = []; enc = proc(text=[chat(prep, [(ctl_task(_tl), None)])], videos=[prep["frames"]], return_tensors="pt", padding=True, videos_kwargs=dict(fps=[prep["fps_used"]], do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8)); tail["vocab"] = _tl
    else:
        pairs = cand_pairs(n, v, len(kept), prep); enc = prefill_enc(prep, (task_with(_tl) if VOCAB else None) or TASK_SG); tail.update(pred_list=0, vocab=_tl if not isinstance(_tl, list) else len(_tl))
        if os.environ.get("D_LOGP") == "1":
            _L = SRCS[n]["labels"][v]; _nm = names_of(json.loads(_L["objects"]) if isinstance(_L["objects"], str) else _L["objects"]); tail["node_gt"] = [_nm.get(ob, "object") for ob in kept]
        tail["pairs"] = [list(p_) for p_ in pairs] + ([[b_, a_] for a_, b_ in pairs] if UNORD else []); tail["unordered"] = UNORD
    pos = rope_pos(enc); f = f"{_PV_DIR}/{os.getpid()}_{i}.npy"; np.save(f, enc["pixel_values_videos"].to(model.dtype).view(torch.int16).numpy() if model.dtype != torch.float32 else enc["pixel_values_videos"].numpy())
    return dict(i=i, row=row, tail=tail, prep=dict(times=prep["times"], kept=[int(k_) for k_ in kept], time_norm=bool(prep.get("time_norm", False))), pairs=[tuple(p_) for p_ in pairs], ids=enc["input_ids"][0].numpy(), pos=pos[:, 0].numpy(), thw=enc["video_grid_thw"].numpy(), mm=mm.numpy(), pv=f)
def _row_head_safe(i):
    try: return _row_head(i)
    except Exception as e: return dict(i=i, error=repr(e)[:300])
def _row_tail(P, res, sec):
    row = P["row"]; row.update(res); row.update(P["tail"]); row["latency_s"] = round(sec, 2); row["batched"] = True; row["time_norm"] = P["prep"]["time_norm"]; ts = P["prep"]["times"]
    if row["time_norm"]:
        for x in row.get("rels", []): x["spans_raw"] = x["spans"]; x["spans"] = [[round(back_t(a, ts), 3), round(back_t(b, ts), 3)] for a, b in x["spans"]] if all(len(sp) == 2 for sp in x["spans"]) else x["spans"]
    return row

# ---- vision tower: windows of equal size in one call
_SMALL = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 16e9
def _pieces(f, x, n): return torch.cat([f(y) for y in x.split(n)]) if _SMALL and x.shape[0] > n else f(x)      # same values, less memory at once (11 GB cards)
@torch.no_grad()
def fast_visual(pv, thw):
    vis = model.model.visual; U = vis.spatial_merge_unit; h = vis.patch_embed(pv); N = h.shape[0]; rot = vis.rot_pos_emb(thw); wi, cu = vis.get_window_index(thw); wi = wi.to(h.device)
    h = h.reshape(N // U, U, -1)[wi].reshape(N, -1); rot = rot.reshape(N // U, U, -1)[wi].reshape(N, -1); em = torch.cat((rot, rot), -1); lens = [b - a for a, b in zip(cu, cu[1:]) if b > a]; assert sum(lens) == N
    st = np.cumsum([0] + lens[:-1]); by = {}
    for s, l in zip(st.tolist(), lens): by.setdefault(l, []).append(s)
    P = torch.from_numpy(np.concatenate([(np.array(s)[:, None] + np.arange(l)[None]).reshape(-1) for l, s in by.items()])).to(h.device); inv = torch.empty_like(P); inv[P] = torch.arange(N, device=P.device)
    groups = []; at = 0
    for l, s in by.items(): groups.append((at, len(s), l)); at += len(s) * l
    fr = [int(a * b) for t, a, b in thw.tolist() for _ in range(int(t))]; same = len(set(fr)) == 1; h = h[P]; em = em[P]; pe = (em.cos(), em.sin())
    for i, blk in enumerate(vis.blocks):
        at_ = blk.attn; H = at_.num_heads; q, k, v = at_.qkv(blk.norm1(h)).reshape(N, 3, H, -1).permute(1, 0, 2, 3).unbind(0); q, k = _rot_vis(q, k, *pe)
        if i in vis.fullatt_block_indexes:
            q, k, v = q[inv], k[inv], v[inv]
            if same: T = len(fr); o = F.scaled_dot_product_attention(*(x.reshape(T, fr[0], H, -1).transpose(1, 2) for x in (q, k, v))).transpose(1, 2).reshape(N, -1)
            else: o = torch.cat([F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in t_))[0].transpose(0, 1).reshape(l, -1) for l, *t_ in zip(fr, q.split(fr), k.split(fr), v.split(fr))])
            o = o[P]
        else: o = torch.cat([F.scaled_dot_product_attention(*(x[a: a + w * l].reshape(w, l, H, -1).transpose(1, 2) for x in (q, k, v))).transpose(1, 2).reshape(w * l, -1) for a, w, l in groups])
        h = h + at_.proj(o)
        if i == len(vis.blocks) - 1 and h.dtype == torch.float16: M = blk.mlp; lin = lambda m, z: F.linear(z, m.weight.float(), m.bias.float()); f32 = lambda y: (lambda z: y.float() + lin(M.down_proj, M.act_fn(lin(M.gate_proj, z)) * lin(M.up_proj, z)))(blk.norm2(y).float()); h = _pieces(f32, h, 4096)    # fp16 cards: this block's values reach 33,000 to over 65,504 (1 of 20 videos became NaN); 32 bit here only
        else: h = h + _pieces(lambda y: blk.mlp(blk.norm2(y)), h, 4096)
    h = vis.merger(h) if h.dtype == vis.dtype else vis.merger.mlp(vis.merger.ln_q(h).to(vis.dtype).view(-1, vis.merger.hidden_size)); assert bool(torch.isfinite(h).all()), 'the vision tower gave inf or NaN'; Pu = P[::U] // U; back = torch.empty_like(Pu); back[wi[Pu]] = torch.arange(N // U, device=P.device); return h[back]

# ---- language model, written out
class _Lin:
    """one linear layer or several that read the same input (stacked), each with its 32-bit LoRA"""
    def __init__(s, mods):
        s.lo = [m if isinstance(m, LoRALinear) else None for m in mods]; b = [m.base if isinstance(m, LoRALinear) else m for m in mods]; s.sizes = [m.out_features for m in b]
        if _MERGE and all(s.lo):                                       # fp16 only: W + LoRA, summed in 32 bit, rounded once to 11 bits, finer than the 8 bits the public weights have
            for m in s.lo: m.base.weight.data = (m.base.weight.data.float() + m.scale * (m.B.data @ m.A.data)).to(m.base.weight.dtype); m.A.data = m.A.data[:, :0]; m.B.data = m.B.data[:0]
            s.lo = [None] * len(mods)
        if len(b) == 1: s.W, s.b = b[0].weight, b[0].bias
        else:                                                          # one matrix, the layers' own weights become views of it: no extra memory
            s.W = torch.cat([m.weight.data for m in b]); s.b = torch.cat([m.bias.data for m in b]) if b[0].bias is not None else None; at = 0
            for m in b:
                m.weight.data = s.W[at: at + m.out_features]
                if s.b is not None: m.bias.data = s.b[at: at + m.out_features]
                at += m.out_features
        s.A = torch.cat([m.A.data for m in s.lo]).t().contiguous() if all(s.lo) else None; s.B = [m.B.data.t().contiguous() for m in s.lo] if all(s.lo) else None; s.r = [m.r for m in s.lo] if all(s.lo) else None; s.sc = s.lo[0].scale if all(s.lo) else 1.0
        assert s.A is not None or not any(s.lo)
        if s.A is not None:                                            # the layers' own LoRA becomes views too
            at = 0
            for m, B in zip(s.lo, s.B): m.A.data = s.A.t()[at: at + m.r]; m.B.data = B.t(); at += m.r
    def __call__(s, x):
        y = F.linear(x, s.W, s.b)
        if s.A is None: return y
        z = x.float() @ s.A * s.sc
        if len(s.B) == 1: return y + (z @ s.B[0]).to(x.dtype)
        at = 0
        for zi, B, n in zip(z.split(s.r, -1), s.B, s.sizes): y[..., at: at + n] += (zi @ B).to(x.dtype); at += n
        return y
def _norm(m): w, e = m.weight, m.variance_epsilon; return lambda x: (lambda f: w * (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + e)).to(x.dtype))(x.float())
def mlp(x, n2, gu, act, dn): g, u = gu(n2(x)).chunk(2, -1); return dn(act(g) * u)
class Engine:
    def __init__(s, rows, cap):
        c = lm.config; s.H, s.G = c.num_attention_heads, c.num_key_value_heads; s.R = s.H // s.G; s.hd = c.hidden_size // s.H; s.nl = len(lm.layers); s.V = rows; s.cap = (cap + 15) // 16 * 16; s.dt = model.dtype
        s.L = [(_norm(l.input_layernorm), _Lin([l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj]), _Lin([l.self_attn.o_proj]), _norm(l.post_attention_layernorm), _Lin([l.mlp.gate_proj, l.mlp.up_proj]), l.mlp.act_fn, _Lin([l.mlp.down_proj])) for l in lm.layers]
        s.nq = [s.H * s.hd, s.G * s.hd, s.G * s.hd]; s.norm = _norm(lm.norm); s.emb = model.get_input_embeddings(); s.stat = collections.Counter()
        s.inv = lm.rotary_emb.inv_freq.float().to(dev); s.scal = lm.rotary_emb.attention_scaling; cuda = torch.cuda.is_available(); big = cuda and torch.cuda.get_device_properties(0).total_memory > 16e9; s.chunk = 192 if big else 64
        s.graphs_on = cuda and os.environ.get("FAST_GRAPHS", "1") == "1"; s.max_graphs = int(os.environ.get("FAST_MAX_GRAPHS", "120" if big else "64")); s.alloc()
    def alloc(s):
        s.fresh(); s.K = [torch.zeros(s.V, s.G, s.cap + 16, s.hd, dtype=s.dt, device=dev) for _ in range(s.nl)]; s.Va = [torch.zeros_like(k) for k in s.K]; s.kg = torch.full((s.V, s.cap + 16), _DEAD, dtype=torch.int32, device=dev); s.kf = torch.zeros_like(s.kg); s.kk = torch.zeros_like(s.kg)
        s.free = [list(range(s.cap)) for _ in range(s.V)]; s.top = [0] * s.V      # free positions of a row (a sorted list is a heap); top: highest position ever used + 1
    def fresh(s):                                                      # the buffers move: every recorded step is void
        s.graphs, s.seen = {}, collections.Counter(); s.pool = torch.cuda.graph_pool_handle() if s.graphs_on else None
    def grow(s, cap):
        """longer rows; the old content stays"""
        s.fresh(); cap = (cap + 15) // 16 * 16; d = cap - s.cap; pad = lambda t, v=0: torch.cat([t, torch.full((*t.shape[:-1], d) if t.dim() == 2 else (*t.shape[:2], d, t.shape[3]), v, dtype=t.dtype, device=dev)], 1 if t.dim() == 2 else 2)
        for i in range(s.nl): s.K[i] = pad(s.K[i]); s.Va[i] = pad(s.Va[i])
        s.kg, s.kf, s.kk = pad(s.kg, _DEAD), pad(s.kf), pad(s.kk)
        for f in s.free: [_hq.heappush(f, x) for x in range(s.cap, cap)]
        s.cap = cap; s.stat["grown"] += 1
    def take(s, r, n):
        if len(s.free[r]) < n: s.grow(max(s.cap + n - len(s.free[r]) + 512, int(s.cap * 1.2)))
        o = [_hq.heappop(s.free[r]) for _ in range(n)]; s.top[r] = max(s.top[r], o[-1] + 1) if o else s.top[r]; return o
    def give(s, r, ps): [_hq.heappush(s.free[r], p) for p in ps]
    def clear(s, r): s.kg[r] = _DEAD; s.free[r] = list(range(s.cap)); s.top[r] = 0
    def rope(s, x, pos):
        """pos [3, N] -> cos, sin [N, 1, hd]"""
        c, n = lm.rotary_emb(x, pos[:, None]); m = lm.config.rope_scaling["mrope_section"] * 2; f = lambda t: torch.cat([y[i % 3] for i, y in enumerate(t[:, 0].split(m, -1))], -1)[:, None]; return f(c), f(n)
    def run(s, x, cs, att, last=None):
        """last: only the last so many tokens are asked for anything: in the last layer the others only leave their keys and values"""
        c, n = cs; N = x.shape[0]; rh = lambda t: torch.cat((-t[..., s.hd // 2:], t[..., : s.hd // 2]), -1)
        for i, (n1, qkv, o_, n2, gu, act, dn) in enumerate(s.L):
            q, k, v = qkv(n1(x)).split(s.nq, -1); q = q.view(N, s.H, s.hd); k = k.view(N, s.G, s.hd); v = v.view(N, s.G, s.hd); q = q * c + rh(q) * n; k = k * c + rh(k) * n
            if last and i == s.nl - 1: q = q[-last:]; x = x[-last:]
            x = x + o_(att(i, q, k, v)); x = x + _pieces(lambda y: mlp(y, n2, gu, act, dn), x, 1024)
        return x
    @torch.no_grad()
    def prompt(s, r, P, make):
        """vision tower, prompt of one video and the first tokens of its slots in one pass, into row r. make(): the job, once the prompt has its places. -> (job, results of its wanted tokens; CTL: of the prompt's last token)"""
        pv = torch.from_numpy(np.load(P["pv"])); pv = (pv.view(s.dt) if s.dt != torch.float32 else pv).to(dev, non_blocking=True); thw = torch.from_numpy(P["thw"]); ids = torch.from_numpy(P["ids"]).to(dev); L = ids.shape[0]
        fe = fast_visual(pv, thw) if os.environ.get("FAST_VIT", "1") == "1" else tm.orig(pv, thw.to(dev))[0]; tm.cache = [fe]; tm.maps = [torch.from_numpy(P["mm"]).to(dev)]
        try: fe = model.model.get_video_features(None, None)[0]
        finally: tm.cache = None; tm.maps = None
        s.clear(r); L <= s.cap - 256 or s.grow(L + 1024); s.take(r, L); job = make(); f = job.feed(); n = len(f["ids"]) if f else 0; x = s.embed(ids); x = x.masked_scatter((ids == model.config.video_token_id)[:, None], fe.to(x.dtype)); pos = torch.from_numpy(P["pos"]).to(dev); m = None; q0 = 0
        s.kg[r, :L] = 0; s.kf[r, :L] = torch.arange(L, device=dev, dtype=torch.int32); s.kk[r, :L] = 0; put = torch.arange(L, device=dev); wi = torch.tensor([L - 1], device=dev)
        if n:
            T = torch.tensor([f[k] for k in ("ids", "pos", "at", "grp", "fed", "lim", "kind", "want")]).to(dev); i2, p2, at, grp, fed, lim, kind, want = T.unbind(0); s.kg[r, at] = grp.int(); s.kf[r, at] = fed.int(); s.kk[r, at] = kind.int(); put = torch.cat([put, at]); wi = L + want.nonzero()[:, 0]
            x = torch.cat([x, s.embed(i2)]); pos = torch.cat([pos, p2[None].expand(3, -1)], 1); top = min(s.cap, (s.top[r] + 15) // 16 * 16); ok = s.sees(*(y[None, :, None] for y in (grp, fed, lim, kind)), *(y[r: r + 1, None, :top] for y in (s.kg, s.kf, s.kk)), ARM_D == "SG" and (JOINT or SEE_ALL))
            m = torch.zeros(1, 1, n, top, dtype=s.dt, device=dev).masked_fill_(~ok[:, None], torch.finfo(s.dt).min)[:, :, :, None].expand(1, 1, n, s.R, top).reshape(1, 1, n * s.R, top)
        cs = s.rope(x[None], pos)
        def att(i, q, k, v):
            K, W = s.K[i], s.Va[i]; K[r, :, put] = k.transpose(0, 1); W[r, :, put] = v.transpose(0, 1); e = lambda t: t[:L].transpose(0, 1)[:, None].expand(s.G, s.R, L, s.hd).reshape(1, s.H, L, s.hd); o = []
            if q.shape[0] > n: o.append(F.scaled_dot_product_attention(q[:L].transpose(0, 1)[None], e(k), e(v), is_causal=True)[0].transpose(0, 1).reshape(L, -1))
            if n: o.append(F.scaled_dot_product_attention(q[-n:].view(1, n, s.G, s.R, s.hd).permute(0, 2, 1, 3, 4).reshape(1, s.G, n * s.R, s.hd), K[r: r + 1, :, :top], W[r: r + 1, :, :top], attn_mask=m).view(1, s.G, n, s.R, s.hd).permute(0, 2, 1, 3, 4).reshape(n, -1))
            return torch.cat(o) if len(o) > 1 else o[0]
        x = s.run(x, cs, att, last=n or None); wi = wi - L if n else wi; return job, s.rows_(s.best(x[wi]), len(wi))
    @staticmethod
    def sees(g, f_, l_, k_, kg, kf, kk, joint):
        """which keys (group kg, order kf, kind kk) a token (group g, order f_, list limit l_, kind k_) may read. Group 0: prompt and list, 1..: pair slots or side branches, _NODE0..: name slots"""
        if joint: return ((kg == 0) & (kf < l_)) | ((kf <= f_) & (((kg == g) & ((kk == 0) | (kk == k_))) | ((kg > 0) & (kg < _NODE0) & (g < _NODE0) & (kg != g) & (kk != 2))))
        return ((kg == 0) & (kf < l_)) | ((kg == g) & (kf <= f_))
    @torch.no_grad()
    def step(s, feeds, joint=False):
        """feeds: [(row, dict of equally long lists ids, pos, at, grp, fed, lim, kind, want)] -> for every wanted token, in order: (P(" []"), best token, its log-prob, best token but " []", its log-prob).
        The shapes are rounded up to a few sizes, so that a step can be recorded once (CUDA graph) and played again without Python's cost per operation."""
        up = lambda n, L: next((x for x in L if x >= n), (n + 255) // 256 * 256); rows = [r for r, _ in feeds]; A = max(len(f["ids"]) for _, f in feeds); N = sum(len(f["ids"]) for _, f in feeds)
        top = max(s.top[r] for r in rows); all_ = len(rows) * 2 > s.V or s.V <= 2; v = s.V if all_ else min(s.V, up(len(rows), (1, 2, 4, 8, 16, 32))); place = {r: r if all_ else j for j, r in enumerate(rows)}
        if s.graphs_on: top = min(s.cap, (top + 1535) // 1536 * 1536); A = up(A, (1, 8, 32, 96, 136, 256, 512)); full = A == 1; n = v if full else max(N, min(v * A, up(N, SIZES))); full = full and v == len(rows)
        else: top = min(s.cap, (top + 15) // 16 * 16); n = N; full = N == v * A
        T = [[] for _ in range(9)]; w = []
        for r, f in feeds:
            j = place[r]; k = len(f["ids"]); w += [len(T[0]) + i for i, x in enumerate(f["want"]) if x]
            for t, q in zip(T, ("ids", "pos", "at", "grp", "fed", "lim", "kind")): t += f[q]
            T[7] += [r] * k; T[8] += range(j * A, j * A + k)
        if full: assert T[8] == list(range(n))
        for t, x in zip(T, (0, 0, s.cap, _DEAD, 0, 0, 0, 0, v * A)): t += [x] * (n - N)                 # filler tokens: written to a place nobody reads
        W = len(w); wn = W if not s.graphs_on else n if n <= 64 else up(W, SIZES); key = (v, all_, A, n, wn, top, full, joint); s.stat["steps"] += 1; s.stat["tokens"] += N; s.stat["asked"] += v * A
        T = torch.tensor(T); wi = torch.tensor(w + [0] * (wn - W)); sel = None if all_ else torch.tensor(rows + rows[:1] * (v - len(rows)))
        g = s.graphs.get(key)
        if g is None:
            s.seen[key] += 1; go = lambda T, wi, sel: s.body(T, wi, sel, v, A, top, full, joint)
            if not s.graphs_on or s.seen[key] < 4 or len(s.graphs) >= s.max_graphs: return s.rows_(go(T.to(dev), wi.to(dev), None if sel is None else sel.to(dev)), W)
            I = [None if x is None else x.to(dev) for x in (T, wi, sel)]; G = torch.cuda.CUDAGraph(); torch.cuda.synchronize()
            with torch.cuda.graph(G, pool=s.pool): out = go(*I)
            g = s.graphs[key] = (G, I, out); s.stat["graphs"] += 1
        G, I, out = g; [x.copy_(y) for x, y in zip(I, (T, wi, sel)) if x is not None]; G.replay(); s.stat["replayed"] += 1; return s.rows_(out, W)
    def rows_(s, o, W): return [(p, int(i), x, int(j), y) for p, i, x, j, y in o[:W].tolist()]
    def embed(s, ids):
        x = F.embedding(ids, s.emb.weight); rel = ids - tm.base_id; m = (rel >= 0) & (rel < K_MARKS); return torch.where(m[:, None], tm.M[rel.clamp(0, K_MARKS - 1)].to(x.dtype), x)     # as TokenMarks' hook
    def body(s, T, wi, sel, v, A, top, full, joint):
        ids, pos, at, grp, fed, lim, kind, ri, fi = T.unbind(0); s.kg[ri, at] = grp.int(); s.kf[ri, at] = fed.int(); s.kk[ri, at] = kind.int(); s.kg[:, s.cap] = _DEAD
        pad = lambda y: y if full else y.new_zeros(v * A + 1, *y.shape[1:]).index_copy_(0, fi, y)[:-1]; fo = None if full else fi.clamp(max=v * A - 1); pick = lambda y: y[:, ..., :top] if sel is None else y[sel, ..., :top]
        g, f_, l_, k_ = (pad(y).view(v, A, 1) for y in (grp, fed, lim, kind)); kg, kf, kk = (pick(y)[:, None] for y in (s.kg, s.kf, s.kk))
        ok = s.sees(g, f_, l_, k_, kg, kf, kk, joint)
        if not full: ok = ok | ((torch.arange(top, device=dev) == 0) & (pad(torch.ones_like(grp)).view(v, A, 1) == 0))      # filler queries: one visible key, no NaN
        m = torch.zeros(v, 1, A, top, dtype=s.dt, device=dev).masked_fill_(~ok[:, None], torch.finfo(s.dt).min)[:, :, :, None].expand(v, 1, A, s.R, top).reshape(v, 1, A * s.R, top)
        fr = pos.float()[:, None] * s.inv[None]; em = torch.cat((fr, fr), -1); cs = ((em.cos() * s.scal).to(s.dt)[:, None], (em.sin() * s.scal).to(s.dt)[:, None])       # text tokens: the three position axes are equal
        def att(i, q, k, vv):
            K, W = s.K[i], s.Va[i]; K[ri, :, at] = k; W[ri, :, at] = vv; cut = lambda y: y[:, :, :top] if sel is None else y[sel, :, :top]
            o = F.scaled_dot_product_attention(pad(q).view(v, A, s.G, s.R, s.hd).permute(0, 2, 1, 3, 4).reshape(v, s.G, A * s.R, s.hd), cut(K), cut(W), attn_mask=m)
            o = o.view(v, s.G, A, s.R, s.hd).permute(0, 2, 1, 3, 4).reshape(v * A, -1); return o if full else o[fo]
        return s.best(s.run(s.embed(ids), cs, att)[wi])
    def best(s, h):
        out = []
        for c in s.norm(h).split(s.chunk):
            l = model.lm_head(c).float(); z = torch.logsumexp(l, -1); pn = (l[:, NONE_T0] - z).exp(); a = l.max(-1); l[:, NONE_T0] = -float("inf"); b = l.max(-1); out.append(torch.stack([pn.double(), a.indices.double(), (a.values - z).double(), b.indices.double(), (b.values - z).double()], 1))
        return torch.cat(out)

# ---- what each arm feeds: one object per video. feed() -> lists for Engine.step or None; got(results of the wanted tokens)
class _Job:
    def __init__(s, eng, r, P):
        s.e, s.r, s.P, s.L0, s.start, s.n = eng, r, P, len(P["ids"]), int(P["pos"].max()) + 1, 0; s.q = None; s.new(); s.owner = []; s.pos_of = {}; s.nodes_init() if ARM_D != "CTL" and os.environ.get("D_LOGP") == "1" else setattr(s, "nn", 0); s.begin()
    def new(s): s.q = {k: [] for k in ("ids", "pos", "grp", "fed", "lim", "kind", "want")}; s.owner = []
    def put(s, toks, pos, grp, want, lim=None, kind=0, main=None):
        """append tokens. want: who asks for the next token after the last one (None: nobody); main: order in the list, for list tokens"""
        n = len(toks); q = s.q; q["ids"] += toks; q["pos"] += range(pos, pos + n); q["grp"] += [grp] * n; q["kind"] += [kind] * n; q["want"] += [0] * (n - 1) + [int(want is not None)]
        if main is None: q["fed"] += range(s.n, s.n + n); q["lim"] += [s.L0 if lim is None else lim] * n
        else: q["fed"] += range(main, main + n); q["lim"] += range(main + 1, main + n + 1)
        s.n += n
        if want is not None: s.owner.append(want)
    def feed(s):
        if not s.q["ids"]: return None
        f = s.q; ps = s.e.take(s.r, len(f["ids"])); f["at"] = ps; s.last = s.owner
        for g, p in zip(f["grp"], ps): s.pos_of.setdefault(g, []).append(p)
        s.new(); return f
    def drop(s, g):                                                    # a finished slot: its keys are never read again
        ps = s.pos_of.pop(g, None)
        if ps: s.dead += ps
    dead = ()
    def flush(s):
        if s.dead: s.e.kg[s.r, torch.tensor(s.dead, device=dev)] = _DEAD; s.e.give(s.r, s.dead); s.dead = []
    # name slots (_node_pass)
    def nodes_init(s):
        s.nn = len(s.P["prep"]["kept"]); s.ng = [[] for _ in range(s.nn)]; s.nl_ = [[] for _ in range(s.nn)]; s.np_ = []; s.dead = []
        for j in range(s.nn): inp = NODE_A + node_ref(j) + NODE_C; s.np_.append(len(inp)); s.put(list(inp), s.start, _NODE0 + j, ("n", j))
    def node_got(s, j, x):
        s.ng[j].append(x[1]); s.nl_[j].append(x[2])
        if x[1] == IM_END or len(s.ng[j]) >= 24: s.drop(_NODE0 + j)
        else: s.put([x[1]], s.start + s.np_[j] + len(s.ng[j]) - 1, _NODE0 + j, ("n", j))
    def nodes(s): return [dict(j=j, name=tok.decode([t for t in s.ng[j] if t != IM_END]).strip(), slp=round(float(sum(s.nl_[j])), 4), ntok=len(s.ng[j])) for j in range(s.nn)]
class _SG(_Job):
    def begin(s):
        s.dead = []; S = len(s.P["pairs"]); s.gen = [[] for _ in range(S)]; s.lps = [[] for _ in range(S)]; s.pn = [0.0] * S; s.pl = []; s.joint = JOINT or SEE_ALL
        for si, (a, b) in enumerate(s.P["pairs"]): inp = EDGE_A + obj_ref(a) + EDGE_B + obj_ref(b) + EDGE_C; s.pl.append(len(inp)); s.put(list(inp), s.start, si + 1, ("p", si))
    def got(s, res):
        for (w, si), x in zip(s.last, res):
            if w == "n": s.node_got(si, x); continue
            g = s.gen[si]; first = not g; no = False
            if first: s.pn[si] = x[0]; no = s.joint and x[1] == NONE_T0; t, lp = (x[3], x[4]) if D_MODE in ("D2", "D3", "D4") else (x[1], x[2])
            else: t, lp = x[1], x[2]
            g.append(t); s.lps[si].append(lp)
            if no: s.no = getattr(s, "no", set()) | {si}; s.put([NONE_T0], s.start + s.pl[si], si + 1, None, kind=1)
            if t == IM_END or len(g) >= SLOT_MAXTOK: s.joint or s.drop(si + 1); continue
            s.put([t], s.start + s.pl[si] + len(g) - 1, si + 1, ("p", si), kind=2 if si in getattr(s, "no", ()) else 1)
        s.flush()
    def result(s):
        rels, slots = [], []
        for si, (a, b) in enumerate(s.P["pairs"]):
            g = s.gen[si]; txt = tok.decode([t for t in g if t != IM_END]); rels += slot_rels(txt.strip(), si, a, b, s.pn[si], len(g) >= SLOT_MAXTOK and g[-1] != IM_END, s.P["prep"]); d = dict(pair=[a, b], p_none=round(s.pn[si], 5), text=txt[:300])
            if os.environ.get("D_LOGP") == "1": d.update(slp=round(float(sum(s.lps[si])), 4), ntok=len(g), lps=[round(float(x), 4) for x in s.lps[si]], tok=[int(t) for t in g])
            slots.append(d)
        return dict(rels=rels, slots=slots, steps=max(map(len, s.gen), default=0), **(dict(nodes=s.nodes()) if os.environ.get("D_LOGP") == "1" else {}))
class _SEQ(_Job):
    def begin(s):
        s.dead = []; S = len(s.P["pairs"]); s.gen = [[] for _ in range(S)]; s.lps = [[] for _ in range(S)]; s.pn = [0.0] * S; s.pend = [0] * S; s.com = [False] * S; s.past = s.L0; s.si = 0; s.carry = []; s.skip = 0; s.nf = 0; s.mpos = {}; s.chunk()
    def chunk(s):
        S = len(s.P["pairs"]); m = min(SEQ_CHUNK, S - s.si); t = list(s.carry); s.ends = []
        if not m: return
        for q in range(m):
            t += seq_prompt(*s.P["pairs"][s.si + q]); s.ends.append(len(t) - 1)
            if q < m - 1: t += [NONE_T0, IM_END]
        s.main(t, s.ends, "c")
    def main(s, t, ends, w):
        at = len(s.q["ids"]); s.put(list(t), s.start + s.past - s.L0, 0, None, main=s.past)
        for e_ in ends: s.q["want"][at + e_] = 1; s.owner.append((w, e_))
    def feed(s):
        f = super().feed(); s.nf += f is not None
        for g, o, p in zip(f["grp"], f["fed"], f["at"]) if f else ():
            if g == 0: s.mpos[o] = p
        return f
    def branch(s, k):
        g = s.gen[k]
        if g[-1] == IM_END or len(g) >= SLOT_MAXTOK: s.drop(k + 1); return
        s.put([g[-1]], s.start + s.pend[k] - s.L0 + len(g) - 1, k + 1, ("b", k), lim=s.pend[k])
    def got(s, res):
        ch = []
        for (w, k), x in zip(s.last, res):
            if w == "n": s.node_got(k, x)
            elif w == "b": s.gen[k].append(x[1]); s.lps[k].append(x[2]); s.branch(k)
            elif w == "c": ch.append(x)
            else:                                                      # next token of the committed answer
                k = s.si; s.past += 1; s.gen[k].append(x[1]); s.lps[k].append(x[2]); s.commit(k)
        if ch:
            for q, x in enumerate(ch):
                k = s.si + q; s.pn[k] = x[0]; s.gen[k], s.lps[k] = [x[3]], [x[4]]; s.pend[k] = s.past + s.ends[q] + 1; s.com[k] = x[1] != NONE_T0 if SEQ_COMMIT == "argmax" else 1 - x[0] >= float(SEQ_COMMIT)
                if s.com[k]: break
                if 1 - s.pn[k] >= SEQ_BRANCH: s.branch(k)
                else: s.gen[k], s.lps[k] = [], []; s.skip += 1
            cut = s.pend[k]; s.dead += [s.mpos.pop(o) for o in [o for o in s.mpos if o >= cut]]; s.past = cut; s.carry = [NONE_T0, IM_END]; s.si = k
            if s.com[k]: s.commit(k)
            else: s.si = k + 1; s.chunk()
        s.flush()
    def commit(s, k):
        g = s.gen[k]
        if g[-1] != IM_END and len(g) < SLOT_MAXTOK: s.main([g[-1]], [0], "m"); return
        s.carry = [g[-1]] if g[-1] == IM_END else [g[-1], IM_END]; s.si = k + 1; s.chunk()
    def result(s):
        S = len(s.P["pairs"]); tx = [tok.decode([t for t in g if t != IM_END]) for g in s.gen]; rels = []
        for k, (a, b) in enumerate(s.P["pairs"]): rels += slot_rels(tx[k].strip(), k, a, b, s.pn[k], len(s.gen[k]) >= SLOT_MAXTOK and s.gen[k][-1] != IM_END, s.P["prep"])
        return dict(rels=rels, slots=[dict(pair=[a, b], p_none=round(s.pn[k], 5), text=tx[k][:300], com=int(s.com[k]), slp=round(float(sum(s.lps[k])), 4), ntok=len(s.gen[k]), lps=[round(float(x), 4) for x in s.lps[k]], tok=[int(t) for t in s.gen[k]]) for k, (a, b) in enumerate(s.P["pairs"])],
                    steps=s.nf, commit=SEQ_COMMIT, n_skipped=s.skip, nodes=s.nodes())
class _CTL(_Job):
    def begin(s):
        s.dead = []; s.g, s.lp, s.eos = [], [], set(x for x in [model.generation_config.eos_token_id] for x in (x if isinstance(x, list) else [x])) | {IM_END}
    def add(s, x):
        s.g.append(x[1]); s.lp.append(x[2])
        if x[1] not in s.eos and len(s.g) < MAX_NEW_GRAPH: s.put([x[1]], s.start + len(s.g) - 1, 0, "g", main=s.L0 + len(s.g) - 1)
    def got(s, res): s.add(res[0])
    def result(s):
        txt = tok.decode(s.g, skip_special_tokens=True); lps, ends, n_ = [], [], 0
        if RECORD_LP:
            for t_, l_ in zip(s.g, s.lp): n_ += len(tok.decode([t_], skip_special_tokens=True)); ends.append(n_); lps.append(l_)
        return dict(rels=ctl_rels(txt, lps, ends, bool(FIX_CUT) and len(lps) >= MAX_NEW_GRAPH), text=txt[:4000], ntok=len(lps) or None)

_WRITTEN_FOR = "c810f4d2a5c755f916e3b5d59c5ff1acef61285c87d087d7a4e6a38230fee6a0"      # the four functions of kt_D.py that this file does the work of; when they change: bring this file in line with them, run tests/test_core_fast_decode.py, then put the value printed by fast_ok() here
def _replaced(t): return __import__("hashlib").sha256("\n".join(_re.search(rf"^(?:@[^\n]*\n)*def {n}\(.*?(?=^\S)", t + "\nend", _re.M | _re.S).group().rstrip() for n in ("sg_decode", "seq_decode", "ctl_decode", "_node_pass")).encode()).hexdigest()
def fast_ok():
    """what the engine covers; everything else keeps the old path"""
    now = _replaced(open(__file__).read())
    if now != _WRITTEN_FOR: say("FAST_DEC: sg_decode, seq_decode, ctl_decode or _node_pass of this kt_D.py are not the ones fast_decode.py was written for:", now); return False       # e.g. the zero-shot copies
    return not BKB and D_MODE in ("D3", "D4") and os.environ.get("PRED_VOCAB") != "1" and os.environ.get("VIT_CHUNK") != "1" and not SEQ_CHECK and (ARM_D != "CTL" or float(REP_PENALTY or 1.05) == 1.0) and getattr(lm.config, "rope_scaling", None) is not None and not getattr(lm, "has_sliding_layers", False)
@torch.no_grad()
def run_fast(path, todo):
    """rows of the videos DEVS[i], i in todo, appended to path in the order they finish"""
    global _PV_DIR
    for p_ in [*model.model.visual.parameters(), *model.model.visual.buffers()]: p_.data = p_.data.to(dev)      # core_ti/kt_D.py keeps the vision tower in host memory between videos; here it stays on the card (it is used by its parts, so the hooks that would fetch it do not run)
    _PV_DIR = f"{os.environ.get('SCRATCH', OUT)}/pv_{os.getpid()}"; os.makedirs(_PV_DIR, exist_ok=True); cls = dict(SG=_SG, SEQ=_SEQ, CTL=_CTL)[ARM_D]; t0 = time.time(); nw = int(os.environ.get("FAST_PREP", "6"))
    ex = _PPE(nw, mp_context=_mp.get_context("fork"), initializer=_prep_init); todo = collections.deque(todo); futs = collections.deque(); done = 0; again = collections.deque(); prefills = 0.0; waits = 0.0; last_t = [t0]
    c = lm.config; per = len(lm.layers) * 2 * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads) * model.dtype.itemsize; cap = 32 * 252 // 2 * max(1, MAX_FRAMES // 32) + 700 + dict(SG=20 * N_SLOTS + 1200, SEQ=20 * N_SLOTS + 2400, CTL=min(MAX_NEW_GRAPH, 1500))[ARM_D]
    if torch.cuda.is_available(): torch.cuda.empty_cache(); fr = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated(); tot = torch.cuda.get_device_properties(0).total_memory; share = int(os.environ.get("FAST_PROCS", "1")); fr = min(fr, tot / share - torch.cuda.memory_allocated() - 0.4 * 2 ** 30) if share > 1 else fr; keep = float(os.environ.get("FAST_KEEP_GB", "1.5" if tot < 16e9 else "6")) * 2 ** 30
    else: fr, keep = 4e9, 0
    V = max(1, min(int(os.environ.get("FAST_ROWS", dict(SG=12, SEQ=40, CTL=48)[ARM_D])), int((fr - keep) // (per * cap)), len(todo))); eng = Engine(V, cap); say("FAST engine: videos at once", V, "| tokens per video", eng.cap, "| buffer GB", round(V * eng.cap * per / 2 ** 30, 2), "| preparing processes", nw)
    act = {}; f = open(path, "a")
    def more():
        while todo and len(futs) < max(nw + 2, min(2 * nw, V + 2)): futs.append(ex.submit(_row_head_safe, todo.popleft()))
    def write(row):
        nonlocal done
        done += 1; f.write(json.dumps(row) + "\n"); f.flush()
        if done % 10 == 0: print("KG_PROGRESS", len(TRAIN) + done, "| dev", done, "of", len(DEVS), round((time.time() - t0) / done, 2), "s/video", flush=True)
    def bad(P, e): n, v, role = DEVS[P["i"]]; write(dict(source=base_name(n), video_id=v, role=role, error=str(e)[:300])); P.get("pv") and os.path.exists(P["pv"]) and os.remove(P["pv"])
    def smaller():
        """one video less at once: the buffers are made again"""
        nonlocal V
        V -= 1; eng.V = V; eng.K = eng.Va = None; eng.fresh(); torch.cuda.empty_cache(); eng.alloc(); say("memory: now", V, "videos at once")
    more(); big_wait = 0; hold = False
    while futs or again or act or todo:
        more()
        while not hold and len(act) < V and (again or futs) and time.time() < STOP_AT_D:                      # a free row: take the next prepared video
            if again: P = again.popleft()
            else: t = time.time(); P = futs.popleft().result(); waits += time.time() - t; more()      # always the next one, also if it is not ready: which videos share a step must not depend on the load of the CPU, or a rerun would round differently
            if "error" in P: bad(P, P["error"]); continue
            r = next(i for i in range(V) if i not in act); t = time.time()
            try: j, res = eng.prompt(r, P, lambda: cls(eng, r, P)); j.got(res); act[r] = j
            except torch.OutOfMemoryError as e:
                eng.clear(r); eng.stat["prompt_oom"] += 1
                if eng.graphs: eng.fresh(); torch.cuda.empty_cache(); again.appendleft(P); continue     # the recorded steps hold memory: drop them, try again
                torch.cuda.empty_cache()
                if act: again.append(P); hold = True; break             # wait until another video is finished
                if V > 1: again.append(P); smaller(); break
                bad(P, repr(e)); continue
            except Exception as e: bad(P, repr(e)); continue
            prefills += time.time() - t
            if _DBG: torch.cuda.synchronize(); say("DBG prefill", len(P["ids"]), round(time.time() - t, 3), "gb", round(torch.cuda.memory_allocated() / 2 ** 30, 2), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        if not act:
            if time.time() >= STOP_AT_D: say("deadline: dev stopped, rows", done); break
            continue
        # videos with few tokens to feed go together every step; long feeds (prompts of new slots, the next pairs of a list) go together when some have gathered
        for r in [r for r, j in act.items() if not j.q["ids"]]:
            j = act.pop(r); P = j.P; now = time.time()
            try: write(_row_tail(P, j.result(), now - last_t[0])); os.remove(P["pv"])
            except Exception as e: bad(P, repr(e))
            last_t[0] = now; eng.clear(r); hold = False
        if not act: continue
        size = {r: len(j.q["ids"]) for r, j in act.items()}; lim = 24 if ARM_D == "SEQ" else 200; small = sorted(r for r in act if size[r] <= lim); big = sorted((r for r in act if size[r] > lim), key=lambda r: size[r]); groups = [small] if small else []; big_wait = big_wait + 1 if big else 0
        if big and (not small or len(big) >= 4 or big_wait >= 6):
            big_wait = 0; g = []
            for r in big:
                if g and (len(g) + 1) * size[r] > 1000: groups.append(g); g = []
                g.append(r)
            groups.append(g)
        for g in groups:
            g = sorted(g); t_ = time.time()
            try: fs = [(r, act[r].feed()) for r in g]; res = eng.step(fs, joint=ARM_D == "SG" and (JOINT or SEE_ALL)); at = 0
            except torch.OutOfMemoryError as e:                         # the feeds of this group are lost: these videos start again
                eng.stat["oom"] += 1; had = bool(eng.graphs)
                for r in g: again.append(act.pop(r).P); eng.clear(r)
                eng.fresh(); torch.cuda.empty_cache(); hold = False
                if not had:
                    if V == 1: bad(again.pop(), repr(e)); break
                    [again.append(j.P) for j in act.values()]; act.clear(); smaller()
                break
            if _DBG: say("DBG step rows", len(g), "tokens", sum(len(x["ids"]) for _, x in fs), "most", max(len(x["ids"]) for _, x in fs), "top", max(eng.top[r] for r in g), "s", round(time.time() - t_, 3), "gb", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            for r, x in fs: n = sum(x["want"]); act[r].got(res[at: at + n]); at += n
    f.close(); ex.shutdown(cancel_futures=True); __import__("shutil").rmtree(_PV_DIR, ignore_errors=True); say("FAST done", json.dumps(dict(rows=done, seconds=round(time.time() - t0, 1), s_per_video=round((time.time() - t0) / max(done, 1), 3), vision_and_prompt_s=round(prefills, 1), waited_for_videos_s=round(waits, 1), videos_at_once=V, **eng.stat)))
