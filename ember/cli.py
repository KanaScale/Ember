"""CLI and small HTTP interface for the single GPU prototype."""

from __future__ import annotations

import argparse
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .persistence import ensure_foundry_hook, prepare_foundry


def _make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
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
            if self.path not in ("/generate", "/generate_stream"):
                self.send_error(404)
                return
            streaming = self.path == "/generate_stream"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_000_000:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                prompt = payload["prompt"]
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                count = int(payload.get("max_new_tokens", 32))
                if streaming:
                    events = engine.generate_stream(prompt, count)
                else:
                    result = engine.generate(prompt, count)
                status = 200
            except (ValueError, KeyError, TypeError) as exc:
                result, status = {"error": str(exc)}, 400
            except Exception as exc:
                result, status = {"error": str(exc)}, 500
            if streaming and status == 200:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for token_ids in events:
                        data = json.dumps({"output_ids": token_ids}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        data = json.dumps({"error": str(exc)}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return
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
    parser.add_argument("--model", required=True, help="local Qwen3 safetensors directory")
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), default="eager")
    parser.add_argument("--archive", help="Foundry graph archive for save/load")
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument('--auto-kv-capacity', action='store_true',
                        help='TP: add KV blocks from schema-proven workspace savings; num-blocks is the minimum')
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--attention", choices=("torch", "flashinfer"))
    parser.add_argument("--graph-prefill", action="store_true",
                        help="replay FlashInfer one-token graphs during prefill and mixed steps")
    parser.add_argument("--full-prefill", action="store_true",
                        help="compute each newly admitted prompt in one causal forward")
    parser.add_argument("--prefill-chunk-size", type=int,
                        help="prefill at most this many prompt tokens per worker turn")
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch",
                        help="attention kernel for chunk prefill")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", help="VMM address space (default: 16GB single GPU, 64GB TP)")
    parser.add_argument('--elastic-kv', action='store_true', help='TP FlashInfer: commit/reclaim KV physical backing at fixed graph addresses')
    parser.add_argument('--device-memory-budget-mib',type=int,default=0,
                        help='TP elastic KV: device budget for prepared resources and physical KV')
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
                        help='Qwen3 MoE expert group; --tp-size 1 --ep-size 4 selects pure EP4')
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
                        help='TP: bounded idle admission window, ending early at batch capacity')
    parser.add_argument('--batch-token-budget', type=int, default=0,
                        help='TP: total decode plus prefill tokens per mixed forward; 0 keeps fixed chunks')
    parser.add_argument("--borrow-reduce-output", action="store_true",
                        help="TP4 fastpath: consume row-reduction storage before its next reuse; new SAVE required")
    parser.add_argument('--operator-resources',action='store_true',
                        help='TP: plan and bind caller-owned operator outputs; new SAVE required')
    parser.add_argument('--weight-packing',action='store_true',
                        help='pack immutable TP weights into schema-planned storage; requires new SAVE')
    parser.add_argument('--shared-blas-workspace',action='store_true',
                        help='TP4 operator resources: share GEMM/attention scratch; offline native build and new SAVE required')
    parser.add_argument('--prefill-decode-overlap', action='store_true',
                        help='TP4 operator resources: execute prefill concurrently with decode using private scratch')
    parser.add_argument('--overlap-weight-loading', action='store_true',
                        help='TP4 non-fused SAVE/LOAD: overlap CPU weight packing and H2D')
    parser.add_argument('--ep-fused-moe', action='store_true',
                        help='SM90 BF16 local-expert fused MoE; requires a new SAVE')
    parser.add_argument('--ep-attention-dp', action='store_true',
                        help='EP4 request-local decode attention and MoE gather; requires a new SAVE')
    parser.add_argument('--ep-decode-relay', action='store_true',
                        help='EP attention DP: pipeline sampled tokens on device; runtime-only')
    parser.add_argument('--prefill-graphs', action='store_true', help='Replay persisted non-sampling prefill graphs')
    parser.add_argument('--prefill-tail-graphs', action='store_true', help='Include short FA2 page tails in persisted prefill graphs')
    parser.add_argument('--prefill-qkv-fusion', action='store_true', help='Fuse QK norm, RoPE and KV writes before prefill attention')
    parser.add_argument('--prefill-kv-only', action='store_true', help='Stop non-sampling prefill after the last layer KV write')
    parser.add_argument('--prefill-token-relay', action='store_true', help='Pipeline first-token sampling through the device relay; runtime-only')
    parser.add_argument('--coalesce-prefill', action='store_true', help='Combine up to four request chunks when no decode is ready; requires prefill graphs and new SAVE')
    parser.add_argument('--mixed-prefill-tokens', type=int, default=0,
                        help='Runtime prefill budget with ready decode, bounded by prepared capacity; 0 keeps original policy (experimental)')
    parser.add_argument('--mixed-forward', action='store_true', help='Execute mixed decode/prefill in one forward (experimental)')
    parser.add_argument('--coalesce-requests', type=int, default=4, help='SAVE-planned cross-request prefill capacity; new SAVE required above four')
    parser.add_argument('--worker-prepare-overlap', action='store_true',
                        help='TP4 operator resources: prepare next inputs and prefill planning ahead')
    parser.add_argument("--worker-timeout", type=float, default=300)
    parser.add_argument("--worker-log-dir", help="persistent per-rank diagnostic logs")
    parser.add_argument('--no-worker-cpu-affinity',action='store_true',
                        help='TP: keep the inherited worker CPU affinity')
    args = parser.parse_args(argv)
    if args.dp_size < 1:
        parser.error('--dp-size must be positive')
    if args.ep_size is not None:
        from .tp_contract import model_identity
        if model_identity(args.model).get('model_type') != 'qwen3_moe':
            parser.error('--ep-size requires a Qwen3 MoE checkpoint')
        if args.ep_size != args.tp_size and args.tp_size != 1:
            parser.error('TP and EP sizes must match unless --tp-size is 1')
    group_size = max(args.tp_size, args.ep_size or 1)
    pure_ep = args.ep_size is not None and args.ep_size > 1 and args.tp_size == 1
    if pure_ep and args.decode_fastpath:
        parser.error('pure EP currently uses replicated vocabulary execution')
    if args.ep_attention_dp and (not pure_ep or args.ep_size != 4):
        parser.error('--ep-attention-dp requires pure EP4')
    if args.ep_decode_relay and not args.ep_attention_dp:
        parser.error('--ep-decode-relay requires --ep-attention-dp')
    if args.legacy_single_engine and args.tp_size != 1:
        parser.error("--legacy-single-engine requires --tp-size 1")
    if args.legacy_single_engine and args.ep_size is not None:
        parser.error('--ep-size requires the modern worker Runtime')
    if args.legacy_single_engine and args.dp_size != 1:
        parser.error('--legacy-single-engine cannot be used with DP')
    use_tp_runtime = args.tp_size > 1 or not args.legacy_single_engine
    fastpath = False if pure_ep else args.decode_fastpath or (args.tp_size == 1 and use_tp_runtime)
    args.attention = args.attention or ("flashinfer" if use_tp_runtime else "torch")
    if args.weight_packing and args.tp_size == 1:
        parser.error('--weight-packing requires --tp-size 2 or 4')
    if args.shared_blas_workspace and (not args.operator_resources or args.tp_size!=4):
        parser.error('--shared-blas-workspace requires TP4 --operator-resources')
    if args.prefill_decode_overlap and (not args.operator_resources or args.tp_size not in (1, 4)):
        parser.error('--prefill-decode-overlap requires TP1/TP4 --operator-resources')
    if args.overlap_weight_loading and (args.tp_size not in (1, 4) or not (fastpath or pure_ep) or args.decode_fusion
                                       or args.mode not in ('save','load')):
        parser.error('--overlap-weight-loading requires non-fused fastpath or EP4 SAVE/LOAD')
    if args.worker_prepare_overlap and (args.tp_size not in (1, 4) or not args.operator_resources
                                       or args.mode not in ('save','load')):
        parser.error('--worker-prepare-overlap requires TP1/TP4 --operator-resources and SAVE/LOAD')
    if args.elastic_kv and (args.tp_size == 1 or not fastpath or args.decode_fusion or args.attention != 'flashinfer'):
        parser.error('--elastic-kv requires TP non-fused FlashInfer fastpath')
    if args.auto_kv_capacity and args.tp_size == 1:
        parser.error('--auto-kv-capacity requires --tp-size 2 or 4')
    if args.device_memory_budget_mib < 0 or (args.device_memory_budget_mib and not args.elastic_kv):
        parser.error('--device-memory-budget-mib requires --elastic-kv and a positive limit')
    if args.load_device_memory_budget_mib < 0 or (args.load_device_memory_budget_mib and
            (args.mode != 'load' or not args.device_memory_budget_mib)):
        parser.error('--load-device-memory-budget-mib requires a budgeted elastic LOAD')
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
        "128GB" if use_tp_runtime else "16GB")
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < (0 if args.tp_size > 1 else 1):
        parser.error("--prefill-chunk-size must be positive (TP permits 0 for token-wise)")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")
    if use_tp_runtime:
        if args.full_prefill or args.graph_prefill or args.dtype != "bfloat16":
            parser.error("TP uses BF16 with chunked prefill; use --prefill-chunk-size (0 for token-wise)")
        from .tp_contract import TPConfig
        from .tp_engine import TensorParallelEngine
        config = TPConfig(
            model=args.model, world_size=group_size,
            attention_tp_size=1 if pure_ep else 0, mode=args.mode, archive=args.archive,
            max_batch=args.max_batch, max_context=args.max_context, block_size=args.block_size,
            num_blocks=args.num_blocks, attention=args.attention, base_addr=args.base_addr,
            auto_kv_capacity=args.auto_kv_capacity,
            elastic_kv=args.elastic_kv,
            device_memory_budget_mib=args.device_memory_budget_mib,
            load_device_memory_budget_mib=args.load_device_memory_budget_mib,
            region_size=args.region_size, timeout=args.worker_timeout,
            prefill_chunk_size=128 if args.prefill_chunk_size is None else args.prefill_chunk_size,
            decode_fastpath=fastpath,
            decode_fusion=args.decode_fusion,
            borrow_reduce_output=args.borrow_reduce_output,
            decode_reduce_norm=args.decode_reduce_norm,
            batch_token_budget=args.batch_token_budget,
            admission_window_ms=args.admission_window_ms,
            operator_resources=args.operator_resources,
            shared_blas_workspace=args.shared_blas_workspace,
            prefill_decode_overlap=args.prefill_decode_overlap,
            overlap_weight_loading=args.overlap_weight_loading,
            ep_fused_moe=args.ep_fused_moe,
            ep_attention_dp=args.ep_attention_dp,
            ep_decode_relay=args.ep_decode_relay,
            worker_prepare_overlap=args.worker_prepare_overlap,
            prefill_graphs=args.prefill_graphs,
            prefill_tail_graphs=args.prefill_tail_graphs,
            prefill_qkv_fusion=args.prefill_qkv_fusion,
            prefill_kv_only=args.prefill_kv_only,
            coalesce_prefill=args.coalesce_prefill,
            mixed_prefill_tokens=args.mixed_prefill_tokens,
            mixed_forward=args.mixed_forward,
            coalesce_requests=args.coalesce_requests,
            prefill_token_relay=args.prefill_token_relay,
            weight_packing=args.weight_packing,
            worker_cpu_affinity=not args.no_worker_cpu_affinity,
        )
        if args.dp_size > 1:
            from .dp_engine import DataParallelEngine
            engine = DataParallelEngine(config, args.dp_size,
                                        log_dir=args.worker_log_dir, profile=args.profile)
        else:
            engine = TensorParallelEngine(config, log_dir=args.worker_log_dir, profile=args.profile)
        if args.prompt is not None:
            try:
                print(json.dumps(engine.generate(args.prompt, args.max_new_tokens), ensure_ascii=False))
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
