"""Private explicit prefill-to-decode handoff; no loader/CLI modifications."""
from freetoken.mlx_backend import _ShardPool,_make_materializer,_linear
from freetoken.expert_banks import ExpertBanks
from freetoken.mlx_cache import MLXOffloadMoeCache
from layer_retention import FixedLayerRetentionCache

class DecodeSession:
    def __init__(self,mx,nn,swiglu,model,sources,old_cache,old_pool,prefill_kv,*,policy,total_slots,top_k,experts,shard_maps,limit_bytes,diagnostic=False):
        L=len(model.layers)
        if policy not in ('global','layer') or not L==len(sources) or total_slots<top_k+L or limit_bytes<=0 or not 0<top_k<=experts or shard_maps<1:
            raise ValueError('invalid decode configuration')
        if not isinstance(old_cache,MLXOffloadMoeCache) or not isinstance(old_pool,_ShardPool):
            raise TypeError('unsupported prefill cache')
        if old_cache.num_layers!=L or old_cache.num_experts!=experts or old_pool.capacity!=shard_maps or any(a is not b for a,b in zip(old_cache.banks.sources['experts'],sources,strict=True)):
            raise ValueError('prefill bank or mapping budget mismatch')
        offsets=tuple(c.offset for c in prefill_kv)
        if len(offsets)!=L or not offsets or offsets[0]<=0 or any(x!=offsets[0] for x in offsets) or old_cache.hits+old_cache.misses==0:
            raise ValueError('prefill must be complete with synchronized equal nonempty KV offsets')
        self.mx=mx;self.nn=nn;self.model=model;self.L=L;self.K=top_k;self.limit_bytes=limit_bytes;self.diagnostic=diagnostic
        self.kv=prefill_kv;self.offset=offsets[0];self.policy=policy
        self.routes=[];self.next_layer=None;self.poisoned=False;self.calls=0
        self.check_budget()
        # Caller must have finished, evaluated and synchronized prefill logits and KV state.
        # Synchronize before dropping all old handles and shard mappings. No weight copying.
        mx.synchronize()
        # Replacing ALL switches detaches their closure over old cache.
        placeholders=[]
        self.pool=_ShardPool(mx,shard_maps)
        materializer=_make_materializer(mx,self.pool,eager=True)
        def sync(y):mx.eval(y);mx.synchronize();self.check_budget()
        self.sync=sync
        if policy=='layer':
            self.cache=FixedLayerRetentionCache(tuple(sources),experts,total_slots,top_k,materializer,sync)
        else:
            # Reserve one full transient group in both arms.
            self.cache=MLXOffloadMoeCache(ExpertBanks('mlx_affine4',{'experts':tuple(sources)}),experts,total_slots-top_k,materializer,eviction_policy='slru')
        session=self
        for l in range(L):
            class Switch(nn.Module):
                def __init__(self,i):
                    super().__init__();self.i=i
                def __call__(self,x,indices):
                    return session.group(self.i,x,indices,swiglu)
            placeholders.append(Switch(l))
        for l,w in enumerate(placeholders):model.layers[l].mlp.switch_mlp=w
        # Clear old cache only after synchronization and detachment. Old instance
        # is an exact MLXOffloadMoeCache, not arbitrary user implementation.
        old_cache._slots.clear();old_cache._probation.clear();old_cache._protected.clear()
        old_pool.clear();mx.clear_cache();self.check_budget()
    def check_budget(self):
        if self.mx.get_active_memory()+self.mx.get_cache_memory()>self.limit_bytes:
            self.poisoned=True;raise MemoryError('decode budget exceeded; discard worker')
    def group(self,l,x,indices,swiglu):
        if self.poisoned:raise RuntimeError('session poisoned')
        if self.next_layer!=l or x.ndim!=3 or x.shape[:2]!=(1,1) or tuple(indices.shape)!=(1,1,self.K):
            self.poisoned=True;raise ValueError('single-token ordered layer calls required')
        try:
            self.check_budget()
            mx=self.mx;ids=tuple(int(e) for e in indices.reshape(-1).tolist())
            if len(ids)!=self.K or len(set(ids))!=len(ids):raise ValueError('duplicate routes')
            def compute(rows):
                out=None
                for e,(up,gate,down) in zip(ids,rows):
                    y=_linear(mx,swiglu(_linear(mx,x,gate),_linear(mx,x,up)),down)
                    y=mx.where((indices==e)[...,None],y[...,None,:],0)
                    out=y if out is None else out+y
                return out
            if self.policy=='layer':y=self.cache.evaluate(l,ids,compute)
            else:
                rs=tuple(self.cache.ensure_expert(l,e) for e in ids);y=compute(rs);self.sync(y)
            if self.diagnostic:self.routes.append((self.calls,l,ids))
            self.next_layer+=1
            return y
        except BaseException:
            self.poisoned=True;raise
    def step(self,token,kv):
        if self.poisoned or self.next_layer is not None:raise RuntimeError('invalid session state')
        if tuple(token.shape)!=(1,1):self.poisoned=True;raise ValueError('no multi-token, beam, prefill or draft')
        if kv is not self.kv or any(c.offset!=self.offset for c in kv):
            self.poisoned=True;raise ValueError('KV session changed or offset inconsistent')
        self.next_layer=0
        try:
            self.check_budget()
            y=self.model(token,cache=kv)
            if self.next_layer!=self.L:raise RuntimeError('incomplete layer visit')
            self.sync(y)
            if any(c.offset!=self.offset+1 for c in kv):raise RuntimeError('KV offset failed to advance exactly once')
            self.offset+=1;self.calls+=1;self.next_layer=None
            return y
        except BaseException:
            self.poisoned=True;raise
    def stats(self):
        return dict(self.cache.stats(),shard_opens=self.pool.opens,shard_hits=self.pool.hits,completed_steps=self.calls,session_poisoned=self.poisoned)
