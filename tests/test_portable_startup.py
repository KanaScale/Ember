"""CPU contracts for automatic startup capabilities."""
from dataclasses import replace
import pytest
from ember.distributed.config import ParallelConfig
from ember.execution.startup import StartupArtifacts,StartupPlan
from ember.models.adapter import DenseTPAdapter,MODEL_ADAPTERS


def checkpoint(monkeypatch):
    monkeypatch.setenv('EMBER_NONFUSED_INIT_PLAN','1')
    monkeypatch.setenv('EMBER_WEIGHT_INDEX','1')
    monkeypatch.setenv('EMBER_EARLY_MODEL_META','1')
    monkeypatch.setenv('EMBER_STARTUP_OVERLAP','1')
    c = ParallelConfig('unused',world_size=4,mode='save',archive='/unused',max_context=8192,
                       decode_fastpath=True,weight_packing=True,overlap_weight_loading=True,
                       prefill_chunk_size=512,mla_fusion=True,pack_tp_buffers=True)
    return c,dict(model_type='minicpm3',hidden_size=2560)


def test_standalone_norm_inheritance(monkeypatch):
    c,m = checkpoint(monkeypatch)
    class Other(DenseTPAdapter):
        standalone_hidden_norm = True
    monkeypatch.setitem(MODEL_ADAPTERS,'future',Other)
    for name in ('minicpm3','future'):
        for tp in (1,2,4):
            opts = replace(c,world_size=tp,pack_tp_buffers=tp==4)
            a = StartupArtifacts.resolve(opts,model=dict(m,model_type=name))
            assert a.standalone_norm
            plan = StartupPlan.bind(replace(opts,mode='load'),a,early_cuda=True)
            assert plan.early_backend and plan.preload_host
    assert not StartupArtifacts.resolve(c,model=dict(m,model_type='qwen3')).standalone_norm
    assert not StartupArtifacts.resolve(c,model=dict(m,hidden_size=31)).standalone_norm
    assert not StartupArtifacts(False,False,False,False,True).standalone_norm
    monkeypatch.setenv('FLASHINFER_USE_CUDA_NORM','1')
    assert not StartupArtifacts.resolve(c,model=m).standalone_norm


def test_image_inheritance_and_optout(monkeypatch):
    from types import SimpleNamespace
    from ember.execution.startup import inherit_image_startup
    c,m = checkpoint(monkeypatch)
    a = StartupArtifacts.resolve(c,model=m)
    assert a.image_family=='split-mla-v1'
    plan = SimpleNamespace(startup=a,images=('digest',)*4)
    load = replace(c,mode='load')
    env = dict(EMBER_WEIGHT_TRANSFER_LIBRARY='reader.so')
    for override in (dict(EMBER_EXECUTION_IMAGE='0'),dict(EMBER_WEIGHT_TRANSFER_PLAN='0'),
                     dict(EMBER_WEIGHT_TRANSFER_OVERLAP='0'),dict(EMBER_NATIVE_LOAD='0')):
        trial = {**env,**override}
        inherit_image_startup(load,plan,trial)
        assert trial.get('EMBER_NATIVE_LOAD')!='1'
    inherit_image_startup(load,plan,env)
    assert env['EMBER_NATIVE_LOAD']==env['EMBER_WEIGHT_ON_STORAGE']=='1'
    monkeypatch.setenv('EMBER_EXECUTION_IMAGE','0')
    assert not StartupArtifacts.resolve(c,model=m).image_family


def test_module_free_split_image(monkeypatch):
    import torch
    from dataclasses import asdict
    from types import SimpleNamespace as Obj
    from tests.test_minicpm3 import config
    from ember.models.dense_tp import allocate_dense_tp
    from ember.models.minicpm3 import MiniCPM3Config
    from ember.execution.split_image import SplitImage,lower
    g = Obj(rank=0,world_size=1,all_reduce=lambda x:x)
    c = MiniCPM3Config.from_dict(config())
    model = allocate_dense_tp(c,g,device='cpu',dtype=torch.float32,decode_fastpath=True,image_layout=True)
    model.model.fuse_mla = True
    for layer in model.model.layers:
        layer.mlp.fused = True
    p = dict(model=asdict(c),**lower(model))
    weights = dict(model.named_parameters(remove_duplicate=False))
    monkeypatch.setattr(torch.nn.Module,'__init__',lambda *a:pytest.fail('module built on LOAD'))
    image = SplitImage(Obj(program=p),Obj(tensors=lambda:weights),g,device='cpu',norm=Obj())
    assert image.lm_head.weight is image.model.embed_tokens.weight
    assert len(list(image.named_buffers()))==1
    assert image.model.layers[1].self_attn.inv_freq is None
    assert image.model.layers[0].self_attn.absorbed.key_up.data_ptr()==weights['model.layers.0.self_attn.kv_b_proj.weight'].data_ptr()


def test_registered_startup_and_graph_limits(monkeypatch,tmp_path):
    import json,sys
    from dataclasses import asdict
    from ember.models.adapter import register_model,validate_model_execution
    from ember.distributed.config import MODEL_REGISTRY
    from ember.execution.prefill_shapes import serial_shapes
    c,m = checkpoint(monkeypatch)
    m.update(model_type='other_mla',qk_rope_head_dim=32,kv_lora_rank=256,max_position_embeddings=8192)
    (tmp_path/'config.json').write_text(json.dumps(m))
    monkeypatch.setattr('ember.distributed.config.MODEL_REGISTRY',dict(MODEL_REGISTRY))
    register_model('other_mla','future_mla:Decoder',revision='1',startup_like='minicpm3')
    c = replace(c,model=str(tmp_path),max_batch=64,num_blocks=12289)
    assert validate_model_execution(c,m) is None
    for tp in (1,2,4):
        a = StartupArtifacts.resolve(replace(c,world_size=tp,pack_tp_buffers=tp==4),model=m)
        assert a.serial_shapes==((32,2),(512,64),(544,64),(576,64))
        assert a.prefill_init and a.image_family=='split-mla-v1'
        b = StartupArtifacts(**json.loads(json.dumps(asdict(a))))
        assert b==a
        b.validate(c)
        from ember.execution.image import require_supported
        from types import SimpleNamespace
        require_supported(c,SimpleNamespace(startup=b),'other_mla')
    assert 'future_mla' not in sys.modules
    assert not serial_shapes(replace(c,num_blocks=2))
    assert serial_shapes(replace(c,max_batch=1))==((512,1),)
    monkeypatch.setenv('EMBER_PREFILL_INIT_PLAN','0')
    assert not StartupArtifacts.resolve(c,model=m).prefill_init
    a.validate(c)
    with pytest.raises(ValueError,match='serial prefill'):
        replace(a,prefill_init=False).validate(c)


def test_serial_metadata_and_layout_fallback():
    from types import SimpleNamespace as Obj
    import torch
    from ember.graphs.serial_prefill import SerialPrefillGraphs
    from ember.scheduling.scheduler import ChunkPlan
    g = SerialPrefillGraphs.__new__(SerialPrefillGraphs)
    g.replays = g.tokens = g.layout_misses = g.padded = 0
    g.page_size = 2
    g.packet = torch.empty(3,5,dtype=torch.long)
    chunks = (ChunkPlan('a',8,(11,12),(78,79),(),True),ChunkPlan('b',0,(1,2,3),(4,5,6),(),False))
    calls = []
    attn = Obj(plan_batch=lambda cs,t:calls.append(t),graph_layout=lambda:(9,))
    entry = Obj(replays=0,attention=attn,layout=(9,),shape=(5,2),output=object(),
                graph=Obj(replay=lambda:calls.append('ran')))
    g.by_shape = {entry.shape:entry}
    assert g.select(chunks)==(entry,0) and g.select(chunks[:1]) is None
    assert g.execute(g.select(chunks),chunks,((2,),(1,))) is entry.output
    assert g.packet.tolist()==[[11,12,1,2,3],[8,9,0,1,2],[78,79,4,5,6]]
    entry.layout = (10,)
    assert g.execute(g.select(chunks),chunks,((5,),(6,))) is None
    assert calls==[((2,),(1,)),'ran',((5,),(6,))]
    assert (g.layout_misses,g.replays,g.tokens)==(1,1,5)
    entry.layout = (9,)
    entry.output = torch.arange(5)
    assert g.execute(g.select(chunks[1:]),chunks[1:],((1,),)).tolist()==[0,1,2]
    assert calls[-2]==((1,),(0,)) and g.padded==2 and g.tokens==8
    assert g.packet[2].tolist()==[4,5,6,0,1]
