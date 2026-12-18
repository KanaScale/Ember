"""CLI and HTTP interface for distributed and legacy single-GPU execution."""

from __future__ import annotations

import argparse
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ember.graphs.persistence import ensure_foundry_hook, prepare_foundry


def _make_handler(engine):
    from ember.serving import Metrics, Observation, RequestRecord, StreamBuffer, model_info, respond, send, stream_items, wait_result
    metrics = Metrics()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/metrics':
                return send(self,200,metrics.render(),'text/plain; version=0.0.4; charset=utf-8')
            if self.path == '/v1/models' and (hasattr(engine,'submit_generation') or hasattr(engine,'endpoint')):
                if hasattr(engine,'request_engine'):
                    with engine.request_engine(optional=True,route_key=self.headers.get('X-Ember-Route-Key')) as current:
                        if current is None:
                            return self.send_error(503, 'no healthy generation')
                        return send(self,200,dict(object='list',data=[model_info(current)]))
                return send(self,200,dict(object='list',data=[model_info(engine)]))
            if self.path == "/health":
                if getattr(engine, "state", "ready") != "ready" or getattr(engine, "_failure", None):
                    self.send_error(503, "engine is unavailable")
                    return
                payload = {"status": "ready"}
            elif self.path == "/stats":
                payload = engine.execution_stats()
            elif self.path == "/profile":
                try:
                    payload = engine.profile_report()
                except RuntimeError:
                    self.send_error(409, "start Ember with --profile")
                    return
            else:
                self.send_error(404)
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path not in ('/generate','/generate_stream','/v1/completions','/v1/chat/completions',
                                 '/v1/embeddings','/v1/rerank'):
                return self.send_error(404)
            self.record = RequestRecord(metrics,self.path)
            try:
                return self._route()
            except (ConnectionError,TimeoutError) as exc:
                self.record.fail(exc)
            except Exception as exc:
                self.record.fail(exc)
                raise
            finally:
                metrics.finish(self.record)

        def _route(self):
            if hasattr(engine,'request_engine'):
                with engine.request_engine(optional=True,route_key=self.headers.get('X-Ember-Route-Key')) as current:
                    if current is None:
                        self.record.outcome='unavailable'
                        return self.send_error(503, 'no healthy generation')
                    return self._dispatch_post(current)
            return self._dispatch_post(engine)

        def _dispatch_post(self, engine):
            record = self.record
            record.bind(engine)
            if hasattr(engine, 'endpoint'):
                from ember.execution.text_protocol import respond_task
                return respond_task(self, engine)
            if self.path in ('/v1/chat/completions','/v1/completions') and hasattr(engine,'submit_generation'):
                return respond(self,engine,metrics)
            if self.path not in ("/generate", "/generate_stream"):
                record.outcome = 'error'
                return self.send_error(404)
            streaming = self.path == "/generate_stream"
            sink = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > (16_000_000 if getattr(engine, '_vision', None) else 1_000_000):
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                prompt = payload["prompt"]
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                count = int(payload.get("max_new_tokens", 32))
                opts = {k:payload[k] for k in ('timeout_ms','priority','adapter','cache_salt') if k in payload}
                if 'adapter' in opts and ('images' in payload or not hasattr(engine,'submit_generation')):
                    raise ValueError('per-request adapters require the distributed text engine')
                if 'sampling' in payload:
                    if streaming or 'images' in payload or not isinstance(payload['sampling'],dict):
                        raise ValueError('use /generate with a text prompt and sampling object')
                    if {'sink','draft_model','cache_salt'} & payload['sampling'].keys() or opts.keys() & payload['sampling'].keys():
                        raise ValueError('invalid or duplicate sampling controls')
                    opts.update(payload['sampling'])
                if 'images' in payload:
                    record.task = 'vision'
                    import base64
                    if not isinstance(payload['images'], list) or not payload['images']:
                        raise ValueError('expected a non-empty list of base64 images')
                    images = [base64.b64decode(v, validate=True) for v in payload['images']]
                if 'images' in payload or hasattr(engine,'submit_generation'):
                    sink = Observation(metrics,record.started,StreamBuffer(metrics) if streaming else None,record)
                    future = (engine.submit_images(prompt,images,count,sink=sink,**opts) if 'images' in payload
                              else engine.submit_generation(prompt,count,sink=sink,**opts))
                    if streaming:
                        from ember.scheduling.generation import TokenStream
                        events = TokenStream(future,sink)
                    else:
                        future.add_done_callback(sink.done)
                        result = wait_result(self,future)
                elif opts or 'sampling' in payload:
                    raise ValueError('request controls require the worker runtime')
                elif streaming:
                    events = engine.generate_stream(prompt, count)
                else:
                    result = engine.generate(prompt, count)
                status = 200
            except ConnectionError as exc:
                record.fail(exc)
                return
            except Exception as exc:
                record.fail(exc)
                status = (504 if isinstance(exc,TimeoutError) else 429 if isinstance(exc,BlockingIOError)
                          else 400 if isinstance(exc,(ValueError,KeyError,TypeError)) else 500)
                result = {"error":str(exc)}
            if streaming and status == 200:
                try:
                    self.connection.settimeout(5.)
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    stream = stream_items(self, events.read) if hasattr(events, 'read') else events
                    for token_ids in stream:
                        record.output = len(token_ids)
                        data = json.dumps({"output_ids": token_ids}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except ConnectionError as exc:
                    record.fail(exc)
                except Exception as exc:
                    record.fail(exc)
                    try:
                        data = json.dumps({"error": str(exc)}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    events.close()
                    if sink is not None:
                        sink.queue.discard()
                return
            if status==200:
                record.output=len(result.get('token_ids',()))
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _serve(engine, host: str, port: int) -> None:
    class InferenceHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128

    server = InferenceHTTPServer((host, port), _make_handler(engine))
    try:
        print(f"Ember ready at http://{host}:{port}", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ember persistence-native Qwen3 engine")
    parser.add_argument("--image", action="append", help="local image for each <image> in --prompt")
    parser.add_argument("--lora", help="prepared LoRA directory for the whole replica")
    parser.add_argument("--reclaim-windows",action="store_true",default=None,
                        help="Release expired physical window slabs in a budgeted elastic archive")
    parser.add_argument("--attention-windows", type=int, nargs='+',
                        help="Override the model's attention span, one size or one per layer (0 means full)")
    parser.add_argument("--kv-dtype", choices=("auto","fp8"),
                        help="Store paged keys and values in activation dtype or E4M3FN with unit scales")
    parser.add_argument("--mla-fusion",action="store_true",default=None,
                        help="Share step angles and fuse rotary projection and latent writes on MiniCPM3")
    parser.add_argument("--w8a8", action="store_true", default=None,
                        help="Use per-row, per-group FP8 or INT8 activation quantization with matching weights")
    parser.add_argument("--score-graph", action="store_true", default=None,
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
    parser.add_argument("--model", required=True, help="local model directory with config, tokenizer and safetensors")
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
    parser.add_argument('--auto-kv-capacity', action='store_true',
                        help='TP: add KV blocks from schema-proven workspace savings; num-blocks is the minimum')
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--attention", choices=("auto", "torch", "flashinfer"))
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
    parser.add_argument('--elastic-kv', action='store_true', help='TP FlashInfer: commit/reclaim KV physical backing at fixed graph addresses')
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
    parser.add_argument("--decode-fastpath", action="store_true",
                        help="experimental TP communication, vocab, residual and input optimizations")
    parser.add_argument("--decode-fusion", action="store_true",
                        help="native short-context decode kernels; requires --decode-fastpath")
    parser.add_argument('--decode-reduce-norm', action='store_true',
                        help='Fuse decode NVLink reduction and residual RMSNorm (new SAVE required)')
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
    parser.add_argument('--operator-resources',action='store_true',
                        help='TP: plan and bind caller-owned operator outputs; new SAVE required')
    parser.add_argument('--weight-packing',action='store_true',
                        help='pack immutable TP weights into schema-planned storage; requires new SAVE')
    parser.add_argument('--pack-tp-buffers', action='store_true',
                        help='Use one symmetric allocation per TP4 stream for reduction and gather. Requires new SAVE.')
    parser.add_argument('--shared-blas-workspace',action='store_true',
                        help='Share a qualified serial GEMM/attention slot with an offline native build and new SAVE')
    parser.add_argument('--prefill-decode-overlap', action='store_true',
                        help='Use private TP operator resources to execute prefill concurrently with decode')
    parser.add_argument('--overlap-weight-loading', action='store_true',
                        help='Overlap CPU weight preparation and H2D for non-fused TP or EP4 SAVE/LOAD')
    parser.add_argument('--ep-fused-moe', action='store_true',
                        help='SM90 BF16 local-expert fused MoE; requires a new SAVE')
    parser.add_argument('--ep-attention-dp', action='store_true',
                        help='EP4 request-local decode attention and MoE gather; requires a new SAVE')
    parser.add_argument('--ep-one-shot', action='store_true',
                        help='Use one-shot multimem reduction for small EP4 MoE batches; new SAVE required')
    parser.add_argument('--ep-prefill-dp', action='store_true',
                        help='Shard balanced fresh EP4 prefills by decode owner (fused execution and sharded vocabulary)')
    parser.add_argument('--ep-decode-relay', action='store_true',
                        help='EP attention DP: pipeline sampled tokens on device; runtime-only')
    parser.add_argument('--prefill-graphs', action='store_true', help='Replay persisted non-sampling prefill graphs')
    parser.add_argument('--prefill-tail-graphs', action='store_true', help='Include short FA2 page tails in persisted prefill graphs')
    parser.add_argument('--prefill-qkv-fusion', action='store_true', help='Fuse QK norm, RoPE and KV writes before prefill attention')
    parser.add_argument('--prefill-kv-only', action='store_true', help='Stop non-sampling prefill after the last layer KV write')
    parser.add_argument('--prefill-token-relay', action='store_true', help='Pipeline first-token sampling through the device relay; runtime-only')
    parser.add_argument('--coalesce-prefill', action='store_true', help='Combine request chunks with prefill graphs or fused EP attention DP; new SAVE required')
    parser.add_argument('--mixed-prefill-tokens', type=int, default=0,
                        help='Runtime prefill budget with ready decode, bounded by prepared capacity; 0 keeps original policy (experimental)')
    parser.add_argument('--verification-shape', nargs=2, type=int, action='append', default=[],
                        metavar=('ROWS','SEQUENCES'), help='Persist a draft verification backbone for this shape')
    parser.add_argument('--mixed-lookahead',action='store_true',help='Verify greedy continuations in idle mixed decode lanes')
    parser.add_argument('--mixed-speculation',action='store_true',help='Schedule draft verification alongside ordinary decode and chunked prefill')
    parser.add_argument('--mixed-forward', action='store_true', help='Execute mixed decode/prefill in one forward (experimental)')
    parser.add_argument('--fa3-fence',default='',help='Path to the private fenced H20 FA3 module for both SAVE and LOAD')
    parser.add_argument('--graph-schedule',choices=('pack','align','cohort'),default='',
                        help='Pack chunks and optionally target saved mixed or full prefill graphs')
    parser.add_argument('--disable-turnover', action='store_true',
                        help='Disable EP/TP chunk packing and TP mixed FA2 selection and KV group filtering')
    parser.add_argument('--mixed-backbone', choices=('62x32:fa2','buckets-v1','buckets-v2'), default='',
                        help='Persist mixed backbone graphs for a matching SAVE and LOAD')
    parser.add_argument('--coalesce-requests', type=int, default=4, help='SAVE-planned prefill capacity in chunks (prepared prefill graphs also accept 1); changes require a new SAVE')
    parser.add_argument('--worker-prepare-overlap', action='store_true',
                        help='Prepare TP inputs and prefill plans ahead using operator resources')
    parser.add_argument("--worker-timeout", type=float, default=300)
    parser.add_argument("--worker-log-dir", help="persistent per-rank diagnostic logs")
    parser.add_argument('--no-worker-cpu-affinity',action='store_true',
                        help='keep the inherited worker CPU affinity')
    args = parser.parse_args(argv)
    if args.mtp and args.task != 'hybrid':
        parser.error('--mtp requires --task hybrid')
    if args.task_sampling and args.task!='hybrid':
        parser.error('--task-sampling requires --task hybrid')
    if args.vision_placement!='owner' and args.vision_cache_mib is None:
        parser.error('--vision-placement requires --vision-cache-mib')
    if args.vision_token_budget is not None and args.vision_cache_mib is None:
        parser.error('--vision-token-budget requires --vision-cache-mib')
    if args.vision_cache_mib is not None and args.task != 'hybrid':
        parser.error('--vision-cache-mib requires --task hybrid')
    if args.task != 'generate':
        from ember.execution.text_protocol import TextConfig
        from ember.distributed.text_worker import TextWorker
        defaults = parser.parse_args(['--model', args.model])
        try:
            TextConfig.check_cli(args,defaults)
        except ValueError as exc:
            parser.error(str(exc))
        config = TextConfig(args.model, args.task, args.max_context, args.max_batch, args.mode,
            args.archive, args.task_device, 'float32' if args.task_device == 'cpu' else args.dtype,
            args.block_size, args.num_blocks, 128 if args.prefill_chunk_size is None else args.prefill_chunk_size,
            base_addr=args.base_addr, region_size=args.region_size or '16GB',
            vision_cache_mib=args.vision_cache_mib, mtp=args.mtp,tp_size=args.tp_size,
            vision_placement=args.vision_placement,vision_token_budget=args.vision_token_budget,max_inflight_requests=args.max_inflight_requests,
            max_inflight_tokens=args.max_inflight_tokens,task_sampling=args.task_sampling,context_bucket=args.hybrid_context_bucket)
        if args.image and (args.vision_cache_mib is None or not args.prompt):
            parser.error('hybrid --image requires --vision-cache-mib and --prompt')
        if config.tp_size==1:
            ensure_foundry_hook(config.mode, 'ember.cli')
        if args.dp_size>1:
            from ember.distributed.replica_pool import ReplicaPool
            engine = ReplicaPool(config,args.dp_size,cache_aware=args.cache_aware_routing)
        else:
            engine = TextWorker(config)
        if args.prompt is None:
            return _serve(engine, args.host, args.port)
        try:
            if args.image:
                from pathlib import Path
                result = engine.submit_images(args.prompt,[Path(p).read_bytes() for p in args.image],
                                               args.max_new_tokens).result()
            else:
                opts = {'speculative_tokens': 1} if args.mtp else {}
                result = engine.submit_generation(args.prompt, args.max_new_tokens, **opts).result()
            print(json.dumps(result, ensure_ascii=False))
        finally:
            engine.close()
        return
    if args.decode_buckets == ['step4']:
        args.decode_buckets = 'step4'
    else:
        try:
            args.decode_buckets = tuple(map(int, args.decode_buckets))
        except ValueError:
            parser.error('--decode-buckets expects step4 or a list of integer sizes')
    from ember.distributed.topology import ParallelTopology
    try:
        topology = ParallelTopology(args.dp_size, args.tp_size, args.ep_size)
    except ValueError as error:
        parser.error(str(error))
    if topology.ep is not None:
        from ember.distributed.config import model_identity
        from ember.models.adapter import has_experts
        if not has_experts(None,model_identity(args.model).get('model_type')):
            parser.error('--ep-size requires a MoE checkpoint')
    group_size, pure_ep = topology.group_size, topology.pure_ep
    if pure_ep and args.decode_fastpath:
        parser.error('pure EP currently uses replicated vocabulary execution')
    if args.ep_attention_dp and (args.ep_size != 4 or args.tp_size>=args.ep_size):
        parser.error('--ep-attention-dp requires multiple attention groups within EP4')
    if args.ep_decode_relay and not args.ep_attention_dp:
        parser.error('--ep-decode-relay requires --ep-attention-dp')
    if args.image and (args.legacy_single_engine or not args.prompt):
        parser.error('--image requires --prompt and the worker runtime')
    if args.legacy_single_engine and (args.max_inflight_requests or args.max_inflight_tokens):
        parser.error('request limits require the distributed worker engine')
    adapters = {}
    for spec in args.lora_adapter:
        name, _, directory = spec.partition('=')
        if not name or not directory or name in adapters or args.lora or args.legacy_single_engine:
            parser.error('use distinct --lora-adapter NAME=DIR entries on an unmerged distributed engine')
        adapters[name] = directory
    if args.score_graph and (args.mode!='save' or args.legacy_single_engine):
        parser.error('--score-graph requires distributed SAVE')
    if args.lora_graph and (not adapters or args.mode!='save'):
        parser.error('--lora-graph requires SAVE and at least one --lora-adapter')
    if args.legacy_single_engine and args.lora is not None:
        parser.error("--lora requires the distributed worker engine")
    if args.legacy_single_engine and args.tp_size != 1:
        parser.error("--legacy-single-engine requires --tp-size 1")
    if args.legacy_single_engine and args.ep_size is not None:
        parser.error('--ep-size requires the modern worker Runtime')
    if args.legacy_single_engine and args.dp_size != 1:
        parser.error('--legacy-single-engine cannot be used with DP')
    use_worker_runtime = args.tp_size > 1 or not args.legacy_single_engine
    if (args.lifetime_admission or args.guard_decode_cost) and not use_worker_runtime:
        parser.error('--lifetime-admission requires the worker runtime')
    if (args.mla_fusion or args.w8a8 or args.kv_dtype=='fp8' or args.attention_windows or args.reclaim_windows) and not use_worker_runtime:
        parser.error('MLA fusion, quantized execution and attention windows require the worker runtime')
    if args.decode_buckets and not use_worker_runtime:
        parser.error('--decode-buckets requires the worker runtime')
    fastpath = False if pure_ep else args.decode_fastpath or (args.tp_size == 1 and use_worker_runtime)
    args.attention = args.attention or ("flashinfer" if use_worker_runtime else "torch")
    if args.attention == 'auto':
        if not use_worker_runtime or (args.mode == 'load' and not args.archive):
            parser.error('automatic attention requires a worker deployment and a matching LOAD archive')
        from ember.execution.planning import select_attention
        args.attention = select_attention(args.model,args.dtype,args.tp_size,args.mode,args.archive)
    if args.weight_packing and args.tp_size == 1:
        parser.error('--weight-packing requires --tp-size 2 or 4')
    if args.shared_blas_workspace and not args.operator_resources:
        parser.error('--shared-blas-workspace requires --operator-resources')
    if args.prefill_decode_overlap and not args.operator_resources:
        parser.error('--prefill-decode-overlap requires --operator-resources')
    if args.overlap_weight_loading and (not (fastpath or pure_ep) or args.decode_fusion
                                       or args.mode not in ('save','load')):
        parser.error('--overlap-weight-loading requires non-fused fastpath or EP4 SAVE/LOAD')
    if args.worker_prepare_overlap and (not args.operator_resources
                                       or args.mode not in ('save','load')):
        parser.error('--worker-prepare-overlap requires --operator-resources and SAVE/LOAD')
    if args.elastic_kv and (args.tp_size == 1 or not fastpath or args.decode_fusion or args.attention != 'flashinfer'):
        parser.error('--elastic-kv requires TP non-fused FlashInfer fastpath')
    if args.auto_kv_capacity and args.tp_size == 1:
        parser.error('--auto-kv-capacity requires --tp-size 2 or 4')
    if args.device_memory_budget_mib < 0 or (args.device_memory_budget_mib and not args.elastic_kv):
        parser.error('--device-memory-budget-mib requires --elastic-kv and a positive limit')
    if args.kv_budget_mib<0 or (args.kv_budget_mib and not args.device_memory_budget_mib):
        parser.error('--kv-budget-mib requires a device budget and a positive limit')
    if args.load_device_memory_budget_mib < 0 or (args.load_device_memory_budget_mib and
            (args.mode != 'load' or not args.device_memory_budget_mib)):
        parser.error('--load-device-memory-budget-mib requires a budgeted elastic LOAD')
    if args.host_prefix_mib and (args.host_prefix_mib<0 or args.dp_size!=1 or args.legacy_single_engine):
        parser.error('host prefixes require a single worker group and a positive budget')
    if args.split_decode_assist and not args.split_serving:
        parser.error('--split-decode-assist requires --split-serving')
    if args.split_serving or args.elastic_replicas:
        if (args.mode!='load' or args.lora or args.lora_adapter or args.image or args.legacy_single_engine
                or args.dp_size<2 or (args.split_serving and (args.dp_size!=2 or args.elastic_replicas
                                                            or args.cache_aware_routing))):
            parser.error('split and elastic deployments require separate LOAD groups without adapters')
    if (args.cache_aware_routing or args.shared_replica_archive) and args.dp_size<2:
        parser.error('replica routing and shared archives require multiple DP replicas')
    if args.decode_fastpath and args.legacy_single_engine:
        parser.error("--decode-fastpath requires the modern worker Runtime")
    if args.decode_fusion and (not fastpath or args.tp_size == 1):
        parser.error("--decode-fusion requires --decode-fastpath")
    if args.borrow_reduce_output and (args.tp_size != 4 or not fastpath):
        parser.error("--borrow-reduce-output requires --tp-size 4 --decode-fastpath")
    if args.operator_resources and (not fastpath or
                                   args.decode_fusion or args.attention!='flashinfer'):
        parser.error('--operator-resources requires non-fused FlashInfer fastpath')
    args.region_size = args.region_size or ("64GB" if group_size > 1 else
        "128GB" if use_worker_runtime else "16GB")
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < (0 if args.tp_size > 1 else 1):
        parser.error("--prefill-chunk-size must be positive (TP permits 0 for token-wise)")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")
    if use_worker_runtime:
        if args.full_prefill or args.graph_prefill or args.dtype != "bfloat16":
            parser.error("The worker runtime uses BF16 with chunked prefill. Use --prefill-chunk-size.")
        from ember.distributed.config import ParallelConfig
        from ember.distributed.engine import DistributedEngine
        graph_layout = None
        if args.lora_graph:
            from ember.weights.graph_lora import prepare_layout
            graph_layout = prepare_layout(args.model,adapters)
        config = ParallelConfig(
            attention_windows=args.attention_windows, reclaim_windows=args.reclaim_windows, mla_fusion=args.mla_fusion,
            kv_dtype=args.kv_dtype, w8a8=args.w8a8, lora_graph=graph_layout, score_graph=args.score_graph,
            model=args.model, world_size=group_size,
            attention_tp_size=args.tp_size if args.tp_size<group_size else 0, mode=args.mode, archive=args.archive,
            max_batch=args.max_batch, max_context=args.max_context, block_size=args.block_size,
            decode_buckets=args.decode_buckets,
            num_blocks=args.num_blocks, attention=args.attention, base_addr=args.base_addr,
            auto_kv_capacity=args.auto_kv_capacity,
            elastic_kv=args.elastic_kv,
            device_memory_budget_mib=args.device_memory_budget_mib,
            load_device_memory_budget_mib=args.load_device_memory_budget_mib,kv_budget_mib=args.kv_budget_mib,
            region_size=args.region_size, timeout=args.worker_timeout,
            prefill_chunk_size=args.prefill_chunk_size,
            decode_fastpath=fastpath,
            decode_fusion=args.decode_fusion,
            borrow_reduce_output=args.borrow_reduce_output,
            decode_reduce_norm=args.decode_reduce_norm,
            batch_token_budget=args.batch_token_budget,
            streaming_prefill_tokens=args.streaming_prefill_tokens, recover_backlog=args.recover_backlog,
            streaming_ttft_ms=args.streaming_ttft_ms, streaming_step_ms=args.streaming_step_ms,
            mixed_backbone=args.mixed_backbone,
            fa3_fence=args.fa3_fence,
            graph_schedule=args.graph_schedule,
            optimize_turnover=not args.disable_turnover,
            admission_window_ms=args.admission_window_ms,
            max_inflight_requests=args.max_inflight_requests, max_inflight_tokens=args.max_inflight_tokens,
            lifetime_admission=args.lifetime_admission or args.guard_decode_cost,
            guard_decode_cost=args.guard_decode_cost,
            operator_resources=args.operator_resources,
            shared_blas_workspace=args.shared_blas_workspace,
            prefill_decode_overlap=args.prefill_decode_overlap,
            overlap_weight_loading=args.overlap_weight_loading,
            ep_fused_moe=args.ep_fused_moe,
            ep_attention_dp=args.ep_attention_dp,
            ep_decode_relay=args.ep_decode_relay,
            ep_prefill_dp=args.ep_prefill_dp,
            ep_one_shot=args.ep_one_shot,
            worker_prepare_overlap=args.worker_prepare_overlap,
            prefill_graphs=args.prefill_graphs,
            prefill_tail_graphs=args.prefill_tail_graphs,
            prefill_qkv_fusion=args.prefill_qkv_fusion,
            prefill_kv_only=args.prefill_kv_only,
            coalesce_prefill=args.coalesce_prefill,
            mixed_prefill_tokens=args.mixed_prefill_tokens,
            mixed_forward=args.mixed_forward,
            mixed_speculation=args.mixed_speculation,
            mixed_lookahead=args.mixed_lookahead,
            verification_shapes=args.verification_shape or (),
            coalesce_requests=args.coalesce_requests,
            prefill_token_relay=args.prefill_token_relay,
            weight_packing=args.weight_packing,
            pack_tp_buffers=args.pack_tp_buffers,
            worker_cpu_affinity=not args.no_worker_cpu_affinity,
        )
        if args.split_serving:
            from ember.distributed.disaggregated import SplitServing
            engine = SplitServing.from_archive(config,log_dir=args.worker_log_dir,profile=args.profile,
                                               assist=args.split_decode_assist)
        elif args.elastic_replicas:
            from ember.distributed.replica_pool import ReplicaPool
            engine = ReplicaPool(config,topology.dp,log_dir=args.worker_log_dir,profile=args.profile,
                                 cache_aware=args.cache_aware_routing)
        elif topology.dp > 1:
            from ember.distributed.dp_engine import DataParallelEngine
            route = {}
            if args.cache_aware_routing:
                route['cache_aware'] = True
            if args.shared_replica_archive:
                route['shared_archive'] = True
            engine = DataParallelEngine(config, topology.dp,**route,
                                        log_dir=args.worker_log_dir, profile=args.profile, lora=args.lora,
                                        lora_adapters=adapters)
        else:
            engine = DistributedEngine(config, log_dir=args.worker_log_dir, profile=args.profile, lora=args.lora,
                                       lora_adapters=adapters)
        if args.host_prefix_mib:
            try:
                engine.enable_host_cache(args.host_prefix_mib)
            except BaseException:
                engine.close()
                raise
        if args.prompt is not None:
            try:
                if args.image:
                    from pathlib import Path
                    result = engine.generate_images(args.prompt, [Path(p).read_bytes() for p in args.image],
                                                    args.max_new_tokens)
                else:
                    result = engine.generate(args.prompt, args.max_new_tokens)
                print(json.dumps(result, ensure_ascii=False))
            finally:
                engine.close()
        else:
            _serve(engine, args.host, args.port)
        return
    ensure_foundry_hook(args.mode, "ember.cli")
    prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from .engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, max_batch=args.max_batch,
        max_context=args.max_context, block_size=args.block_size,
        num_blocks=args.num_blocks, dtype=args.dtype, attention_backend=args.attention,
        graph_prefill=args.graph_prefill,
        full_prefill=args.full_prefill,
        prefill_chunk_size=args.prefill_chunk_size,
        chunk_attention_backend=args.chunk_attention,
        profile=args.profile,
    )
    if args.prompt is not None:
        try:
            print(json.dumps(engine.generate(args.prompt, args.max_new_tokens), ensure_ascii=False))
        finally:
            engine.close()
    else:
        _serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
