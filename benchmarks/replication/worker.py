from pathlib import Path
import ctypes as c, json, sys, time
from importlib.metadata import version
import mlx.core as mx
from mlx_lm.generate import generate_step

d = Path(__file__).parent
m = Path(sys.argv[2])
p = sys.argv[3]
engine = sys.argv[1]
nocache = sys.argv[4] == 'on'
probe = c.CDLL(str(Path(sys.argv[5])))
probe.sample_reads.argtypes = [c.POINTER(c.c_uint64)] * 2
def measure():
    rd, peak = c.c_uint64(), c.c_uint64()
    if probe.sample_reads(c.byref(rd),c.byref(peak)): raise RuntimeError("process counters unavailable")
    return rd.value, peak.value
def log(event, **kw): print(json.dumps({"event":event,**kw}),flush=True)
try:
    log("begin", engine=engine, prompt=p, mlx=version("mlx"), mlx_lm=version("mlx-lm"))
    mx.set_memory_limit(10<<30); mx.set_cache_limit(256<<20); mx.reset_peak_memory()
    start = time.perf_counter()
    if engine == 'omlx':
        import mlx_lm
        from omlx.patches.moe_expert_offload import (apply_moe_expert_offload, materialize_offload_state, moe_offload_caches, moe_offload_stats)
        model,tok = mlx_lm.load(str(m),lazy=True)
        layers = apply_moe_expert_offload(model,m,resident_fraction=8/60)
        if layers != 24: raise ValueError(f"only {layers} wrapped")
        materialize_offload_state(model); mx.eval(model.parameters())
        caches=moe_offload_caches(model)
        if nocache:
            import fcntl
            for fd in {fd for cache in caches for fd in cache.disk._store._fds.values()}:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        capacity=lambda:sum(x.capacity for x in caches)
        stats=lambda:moe_offload_stats(caches=caches)
    else:
        from freetoken.mlx_backend import load_model_with_freetoken_cache, _expert_storage_bytes, _expert_quantization
        config=json.loads((m/'config.json').read_text())
        bytes_each=_expert_storage_bytes(config['hidden_size'],config['moe_intermediate_size'],_expert_quantization(config))
        target=192 if engine=="ft192" else 55
        _,_,model,tok,cache,_,_,info=load_model_with_freetoken_cache(str(m),target,
            expert_cache_budget_bytes=(target*bytes_each if engine=="ft192" else 256<<20),
            memory_limit_gb=10, allocator_cache_mb=256, profile="performance",
            async_overlap=True, grouped_gemv=True, cache_policy="auto",verbose=False)
        capacity=lambda:cache.cache_size
        stats=cache.stats
    mx.synchronize()
    initial=capacity()
    expected=55 if engine=="ft55" else 192
    log("loaded", capacity=initial, load_s=time.perf_counter()-start, stats=stats())
    if initial != expected: raise ValueError(f"unexpected slot capacity {initial} != {expected}")
    prompt=json.loads((d/'prompts.json').read_text())[p]
    ids=tok.encode(prompt,add_special_tokens=False); x=mx.array(ids); mx.eval(x)
    fixed=json.loads((d/'fixed_tokens.json').read_text())
    forced=iter([mx.array([t],dtype=mx.uint32) for t in fixed+[fixed[-1]]])
    def sample(_):
        return next(forced)
    mx.random.seed(42); before,_=measure()
    start=time.perf_counter_ns()
    ts=[]; seq=[]
    for token,lp in generate_step(x,model,max_tokens=32,sampler=sample,max_kv_size=512,prefill_step_size=2048):
        ts.append(time.perf_counter_ns()-start); seq.append(int(token))
        if len(seq)==1: log("first_token", token=int(token))
    mx.synchronize()
    after,peak=measure()
    log("done", capacity=capacity(), prompt_ids=ids, token_ids=seq, offsets_ns=ts,
        ttft_s=ts[0]/1e9, tps=(len(ts)-1)*1e9/(ts[-1]-ts[0]), lifetime_peak_phys_bytes=peak,
        peak_mlx_bytes=mx.get_peak_memory(), process_disk_read_bytes=after-before, stats=stats())
    if seq != fixed: raise RuntimeError("replayed tokens differ from frozen reference")
    if len(seq)!=32 or capacity()!=expected: raise ValueError("short generation or cache resize")
except Exception as e:
    log("error",kind=type(e).__name__, message=str(e).replace(str(m), "<checkpoint>").replace(str(Path.home()), "<home>")[:450])
    raise
