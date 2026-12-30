"""CLI options, independent of HTTP and GPU dependencies."""
import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ember", description="Ember inference engine", allow_abbrev=False)
    parser.add_argument('--auto-startup', action=argparse.BooleanOptionalAction, default=True,
                        help='Plan verified SAVE optimizations and inherit LOAD settings (default on)')
    parser.add_argument("--image", action="append", help="local image for each <image> in --prompt")
    parser.add_argument("--lora", help="prepared LoRA directory for the whole replica")
    parser.add_argument("--reclaim-windows",action="store_true",default=None,
                        help="Release expired physical window slabs in a budgeted elastic archive")
    parser.add_argument("--attention-windows", type=int, nargs='+',
                        help="Override the model's attention span, one size or one per layer (0 means full)")
    parser.add_argument("--kv-dtype", choices=("auto","fp8"),
                        help="Store paged keys and values in activation dtype or E4M3FN with unit scales")
    parser.add_argument("--mla-fusion",action=argparse.BooleanOptionalAction,default=None,
                        help="Share step angles and fuse rotary projection and latent writes on MiniCPM3")
    parser.add_argument("--w8a8", action="store_true", default=None,
                        help="Use per-row, per-group FP8 or INT8 activation quantization with matching weights")
    parser.add_argument("--score-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="SAVE local vocabulary scores alongside greedy decode in the same graph")
    parser.add_argument("--lora-graph", action="store_true",
                        help="SAVE decode graph slots sized from --lora-adapter plans")
    parser.add_argument("--lora-adapter", action="append", default=[], metavar="NAME=DIR",
                        help="prepared per-request adapter, repeat for multiple names")
    parser.add_argument('--task', choices=('generate','hybrid','embed','rerank'), default='generate')
    parser.add_argument('--hybrid-context-bucket',type=int,default=0,help='SAVE a short paged context bucket alongside full context')
    parser.add_argument('--task-sampling',action='store_true',help='enable ordinary hybrid sampling outputs')
    parser.add_argument('--mtp', action='store_true', help='bind optional Qwen3.5 single-token draft')
    parser.add_argument('--vision-placement',choices=('owner','replicate'),default='owner')
    parser.add_argument('--vision-token-budget',type=int,help='Maximum simultaneous merged image tokens')
    parser.add_argument('--vision-cache-mib', type=int,
                        help='Enable Qwen3.5 image inputs and bound cached features (0 disables retention)')
    parser.add_argument('--task-device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument("--model", help="local model directory (optional for LOAD with saved path)")
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), default="eager")
    parser.add_argument("--archive", help="Foundry graph archive for save/load")
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--max-inflight-requests", type=int, default=0, help="per-replica limit, 0 disables")
    parser.add_argument("--max-inflight-tokens", type=int, default=0, help="per-replica KV token limit")
    parser.add_argument('--decode-buckets', nargs='+', default=(),
                        help='default at 64 local rows: 1 2 4 8 16 24 32 40 48 64; LOAD honors the saved layout. '
                             'Use step4 or explicit sizes including all powers of two')
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument('--auto-kv-capacity', action=argparse.BooleanOptionalAction, default=False,
                        help='TP: add KV blocks from schema-proven workspace savings; num-blocks is the minimum')
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--attention", choices=("auto", "torch", "flashinfer"))
    parser.add_argument("--operator-backend", choices=("ember", "vllm"),
                        help="Dense CUDA operators for SAVE (LOAD inherits the archive selection)")
    parser.add_argument("--mixed-fa2-policy", choices=("rows", "tokens", "auto", "split"), default="rows",
                        help="Native mixed attention by row count, token count, automatic selection, "
                             "or separate FA2 decode and automatic prefill plans")
    parser.add_argument("--fa3-decode-splits", type=int,
                        help="vLLM FA3 decode split bound at SAVE (1 disables splitting, LOAD inherits)")
    parser.add_argument("--fa3-decode-schedule", choices=("layer", "step"),
                        help="Prepare FA3 decode metadata inside each layer or once per step (LOAD inherits)")
    parser.add_argument("--fa3-query-view", action=argparse.BooleanOptionalAction,
                        help="Read Q directly from packed QKV with a disjoint attention output (new SAVE)")
    parser.add_argument("--graph-prefill", action="store_true",
                        help="replay FlashInfer one-token graphs during prefill and mixed steps")
    parser.add_argument("--full-prefill", action="store_true",
                        help="compute each newly admitted prompt in one causal forward")
    parser.add_argument("--prefill-chunk-size", type=int,
                        help="worker prefill chunk size (long fused EP attention DP: 2048, LOAD follows archive)")
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch",
                        help="attention kernel for chunk prefill")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", help="VMM address space (default: 16GB legacy, 128GB single worker, 64GB multi-worker)")
    parser.add_argument('--elastic-kv', action=argparse.BooleanOptionalAction, default=False, help='TP FlashInfer: commit/reclaim KV physical backing at fixed graph addresses')
    parser.add_argument('--device-memory-budget-mib',type=int,default=0,
                        help='TP elastic KV: device budget for prepared resources and physical KV')
    parser.add_argument('--kv-budget-mib',type=int,default=0,
                        help='Additional per-rank physical KV ceiling in MiB, rounded down to whole mapping groups')
    parser.add_argument('--load-device-memory-budget-mib', type=int, default=0,
                        help='LOAD: override physical device budget within the saved elastic KV layout')
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", help="generate once and exit instead of serving HTTP")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--profile", action="store_true",
                        help="collect per-request internal timing for diagnostics")
    parser.add_argument("--tp-size", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--ep-size", type=int, choices=(1, 2, 4),
                        help='MoE expert group; --tp-size 1 --ep-size 4 selects pure EP4')
    parser.add_argument('--host-prefix-mib',type=int,default=0,help='Local host prefix budget summed over ranks')
    parser.add_argument('--split-decode-assist',action='store_true',
                        help='Let prefill handle full requests when the decode group is loaded')
    parser.add_argument('--split-serving',action='store_true',help='Use one TP group for prefill and one for decode')
    parser.add_argument('--elastic-replicas',action='store_true',help='Repair independent LOAD groups on worker failure')
    parser.add_argument('--cache-aware-routing',action='store_true',help='Route DP text by reusable prefix and load')
    parser.add_argument('--shared-replica-archive',action='store_true',help='LOAD one rank archive per identical DP group')
    parser.add_argument("--dp-size", type=int, default=1,
                        help="number of independent Ember replicas; TP size is per replica")
    parser.add_argument("--legacy-single-engine", action="store_true",
                        help="use the original single-GPU prototype and its archive format")
    parser.add_argument("--decode-fastpath", action=argparse.BooleanOptionalAction, default=None,
                        help="experimental TP communication, vocab, residual and input optimizations")
    parser.add_argument("--decode-fusion", action="store_true",
                        help="native short-context decode kernels; requires --decode-fastpath")
    parser.add_argument('--decode-reduce-norm', action=argparse.BooleanOptionalAction, default=False,
                        help='Fuse decode NVLink reduction and residual RMSNorm (new SAVE required)')
    parser.add_argument("--decode-reduce-pdl", action=argparse.BooleanOptionalAction,
                        help="Enable programmatic dependent launch for fused decode reductions (new SAVE)")
    parser.add_argument('--admission-window-ms', type=float, default=0,
                        help='bounded idle admission window, ending early at batch capacity')
    parser.add_argument('--lifetime-admission', action='store_true',
                        help='check future paged KV peaks before deferring packed requests')
    parser.add_argument('--guard-decode-cost', action='store_true',
                        help='enable lifetime admission at LOAD and defer expansions at graph or split boundaries')
    parser.add_argument('--batch-token-budget', type=int, default=0,
                        help='TP/EP: total decode plus prefill tokens per iteration; 0 keeps fixed chunks')
    parser.add_argument('--streaming-prefill-tokens', type=int,
                        help='Auto: dynamic 512-row limit on eligible mixed batches. 0 disables; '
                             'a positive limit alone selects a fixed cap')
    parser.add_argument('--streaming-ttft-ms', type=int,
                        help='Relax the prefill cap at this projected TTFT (auto: 2000 ms; 0 keeps the cap fixed)')
    parser.add_argument('--recover-backlog', action='store_true',
                        help='Space out mixed steps during backlog recovery with a 30 ms TPOT target')
    parser.add_argument('--streaming-step-ms', type=int, default=100,
                        help='Estimated duration of a limited mixed step for TTFT scheduling')
    parser.add_argument("--borrow-reduce-output", action="store_true",
                        help="TP4 fastpath: consume row-reduction storage before its next reuse; new SAVE required")
    parser.add_argument('--operator-resources',action=argparse.BooleanOptionalAction, default=False,
                        help='TP: plan and bind caller-owned operator outputs; new SAVE required')
    parser.add_argument('--weight-packing',action=argparse.BooleanOptionalAction, default=False,
                        help='pack immutable TP weights into schema-planned storage; requires new SAVE')
    parser.add_argument('--pack-tp-buffers', action=argparse.BooleanOptionalAction, default=False,
                        help='Use one symmetric allocation per TP4 stream for reduction and gather. Requires new SAVE.')
    parser.add_argument('--shared-blas-workspace',action=argparse.BooleanOptionalAction, default=False,
                        help='Share a qualified serial GEMM/attention slot with an offline native build and new SAVE')
    parser.add_argument('--prefill-decode-overlap', action=argparse.BooleanOptionalAction, default=False,
                        help='Use private TP operator resources to execute prefill concurrently with decode')
    parser.add_argument('--overlap-weight-loading', action=argparse.BooleanOptionalAction, default=False,
                        help='Overlap CPU weight preparation and H2D for non-fused TP or EP4 SAVE/LOAD')
    parser.add_argument('--ep-fused-moe', action=argparse.BooleanOptionalAction, default=False,
                        help='SM90 BF16 local-expert fused MoE; requires a new SAVE')
    parser.add_argument('--ep-attention-dp', action=argparse.BooleanOptionalAction, default=False,
                        help='EP4 request-local decode attention and MoE gather; requires a new SAVE')
    parser.add_argument('--ep-one-shot', action=argparse.BooleanOptionalAction, default=False,
                        help='Use one-shot multimem reduction for small EP4 MoE batches; new SAVE required')
    parser.add_argument('--ep-prefill-dp', action=argparse.BooleanOptionalAction, default=False,
                        help='Shard balanced fresh EP4 prefills by decode owner (fused execution and sharded vocabulary)')
    parser.add_argument('--ep-decode-relay', action=argparse.BooleanOptionalAction, default=False,
                        help='EP attention DP: pipeline sampled tokens on device; runtime-only')
    parser.add_argument('--prefill-graphs', action=argparse.BooleanOptionalAction, default=False, help='Replay persisted non-sampling prefill graphs')
    parser.add_argument('--prefill-tail-graphs', action=argparse.BooleanOptionalAction, default=False, help='Include short FA2 page tails in persisted prefill graphs')
    parser.add_argument('--prefill-qkv-fusion', action=argparse.BooleanOptionalAction, default=False, help='Fuse QK norm, RoPE and KV writes before prefill attention')
    parser.add_argument('--prefill-kv-only', action=argparse.BooleanOptionalAction, default=False, help='Stop non-sampling prefill after the last layer KV write')
    parser.add_argument('--prefill-token-relay', action=argparse.BooleanOptionalAction, default=False, help='Pipeline first-token sampling through the device relay; runtime-only')
    parser.add_argument('--coalesce-prefill', action=argparse.BooleanOptionalAction, default=False, help='Combine request chunks with prefill graphs or fused EP attention DP; new SAVE required')
    parser.add_argument('--mixed-prefill-tokens', type=int, default=0,
                        help='Runtime prefill budget with ready decode, bounded by prepared capacity; 0 keeps original policy (experimental)')
    parser.add_argument('--verification-shape', nargs=2, type=int, action='append', default=[],
                        metavar=('ROWS','SEQUENCES'), help='Persist a draft verification backbone for this shape')
    parser.add_argument('--mixed-lookahead',action='store_true',help='Verify greedy continuations in idle mixed decode lanes')
    parser.add_argument('--mixed-speculation',action='store_true',help='Schedule draft verification alongside ordinary decode and chunked prefill')
    parser.add_argument('--mixed-forward', action=argparse.BooleanOptionalAction, default=False, help='Execute mixed decode/prefill in one forward (experimental)')
    parser.add_argument('--fa3-fence',default='',help='Path to the private fenced H20 FA3 module for both SAVE and LOAD')
    parser.add_argument('--graph-schedule',choices=('pack','align','cohort'),default='',
                        help='Pack chunks and optionally target saved mixed or full prefill graphs')
    parser.add_argument('--disable-turnover', action='store_true',
                        help='Disable EP/TP chunk packing and TP mixed FA2 selection and KV group filtering')
    parser.add_argument('--mixed-backbone', choices=('62x32:fa2','buckets-v1','buckets-v2'), default='',
                        help='Persist mixed backbone graphs for a matching SAVE and LOAD')
    parser.add_argument('--coalesce-requests', type=int, default=4, help='SAVE-planned prefill capacity in chunks (prepared prefill graphs also accept 1); changes require a new SAVE')
    parser.add_argument('--worker-prepare-overlap', action=argparse.BooleanOptionalAction, default=False,
                        help='Prepare TP inputs and prefill plans ahead using operator resources')
    parser.add_argument("--worker-timeout", type=float, default=300)
    parser.add_argument("--worker-log-dir", help="persistent per-rank diagnostic logs")
    parser.add_argument('--no-worker-cpu-affinity',action='store_true',
                        help='keep the inherited worker CPU affinity')
    return parser
