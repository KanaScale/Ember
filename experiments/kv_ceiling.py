"""Isolate the value of additional physical KV groups on one shared TP4 archive."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import signal

from experiments import external_startup as bench, memory_attribution as controls
from experiments.lifetime_service import STAGGER_MS
from experiments.memory_attribution import kv, read, write, MIB

ROOT = kv.RUNS/"kv-ceiling-20261214"
GROUPS = (225,235,253,289)
BUCKETS = [1,2,4,8,16,24,32,40,48,64]
LIMIT = 27*1024


def run(claim,arm):
    kv.GPUS = list(map(int,os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
    assert kv.GPUS == [4,5,6,7] and os.sched_getaffinity(0)==set(range(90,180))
    state = kv.verify_lease(claim,kv.GPUS)
    lease = next(r for r in state["my_allocations"] if r["id"]==claim)
    if (datetime.fromisoformat(lease["end"])-datetime.fromisoformat(state["now"])).total_seconds()<480:
        raise RuntimeError("insufficient lease time for timeout and cleanup")
    path = ROOT/arm
    saving = arm=="save"
    groups = 0 if saving else int(arm)
    cfg,command = controls.profile("full",saving,groups)
    cfg.update(archive=str(ROOT/"archive"),decode_buckets=BUCKETS)
    sources = [Path(__file__).with_name(f+".py") for f in
               ("kv_ceiling","mixed_cost","mixed_profile","lifetime_service")]
    sources.append(kv.ROOT/"ember/execution/live_kv.py")
    if saving:
        controls.save(path,"full",claim,prepared=(cfg,command),sources=sources)
        return
    cfg.update(load_device_memory_budget_mib=LIMIT-764,lifetime_admission=False,guard_decode_cost=False)
    prior = kv.RUNS/"mixed-cost-20261214/light/static"
    assert cfg == dict(read(prior/"config.json"),archive=cfg["archive"],decode_buckets=BUCKETS,
                       load_kv_groups=groups,load_device_memory_budget_mib=LIMIT-764)
    env = command["env"]
    env.update(EMBER_MIXED_PROFILE=str(path),EMBER_DECODE_LIVE_KV="1")
    assert env == dict(read(prior/"command.json")["env"],EMBER_MIXED_PROFILE=str(path))
    setup = bench.setup

    def trace(a,folder,port):
        cmd,flags,archive,ext = setup(a,folder,port)
        index = cmd.index("benchmarks.ember_server")
        cmd[index:index+1] = ["experiments.mixed_cost","serve"]
        write(folder/"command.json",dict(read(folder/"command.json"),argv=cmd))
        return cmd,flags,archive,ext

    bench.setup = trace
    try:
        controls.load(path,"full",claim,groups,prepared=(cfg,command),sources=sources,
                      limit_mib=LIMIT,stagger_ms=STAGGER_MS)
    finally:
        bench.setup = setup
    e = read(path/"evidence/final.json")["execution"]
    assert not e["kv_preemptions"] and not e["lifetime_admission"]
    for r in e["rank_startup"]:
        opts = r["stages"]["optimizations"]
        assert r["stages"]["live_kv_buckets"] and opts["attention"]=="shared-compact-tc"
        assert opts["shared_blas"]["enabled"] and opts["shared_scratch"]["enabled"]
        assert r["resource_memory"]["attention_workspace_planned_bytes"]==128*MIB
        assert not r["capture_calls"] and not r["cuda_capture_calls"]
    for r in e["rank_final"]:
        assert not r["eager_batch_sizes"] and not r["cuda_capture_calls"]
    print("REPLAY",e["rank_final"][0]["graph_replay_buckets"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("claim")
    parser.add_argument("arm",choices=["save",*map(str,GROUPS)])
    args = parser.parse_args()
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
        signal.signal(sig,stop)
    signal.alarm(420)
    run(args.claim,args.arm)
