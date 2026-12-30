"""Engine process for the Azure offline replay. All times in host monotonic ns."""

import asyncio
import json
import mmap
import sys
import time
from pathlib import Path

clock = time.perf_counter_ns


def dump(path, data):
    path.write_text(json.dumps(data, default=str, separators=(",", ":")) + "\n")


async def run(path):
    # Avoid shadowing the external datasets package with the trace downloader.
    sys.path = [s for s in sys.path if Path(s).resolve() != Path(__file__).resolve().parent]
    spec = json.loads((path / "spec.json").read_bytes())
    group, phase = spec["group"], spec["phase"]
    ember = group in ("A", "B")
    engine = None
    marks = {"entry": clock()}
    completed = []
    if ember:
        from ember.distributed.config import ParallelConfig
        from ember.engine.coordinator import DistributedEngine
    elif group == "V":
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM
    else:
        from sglang.srt.entrypoints.engine import Engine
        from sglang.srt.server_args import prepare_server_args
    marks["imports"] = clock()
    try:
        if ember:
            args = ParallelConfig(**spec["config"])
            marks["construct"] = clock()
            engine = DistributedEngine(args)
            engine.tokenizer.eos_token_id = None
            assert not engine.stop_tokens.resolve(None)
            effective = args.max_context
        elif group == "V":
            args = AsyncEngineArgs(**spec["kwargs"])
            marks["construct"] = clock()
            engine = AsyncLLM.from_engine_args(args)
            effective = engine.vllm_config.model_config.max_model_len
        else:
            args = prepare_server_args(spec["args"])
            marks["construct"] = clock()
            engine = Engine(server_args=args)
            delta = getattr(engine.tokenizer_manager, "incremental_streaming_output", False)
            effective = engine.tokenizer_manager.model_config.context_len
        marks["ready"] = clock()
        marks["context"] = effective
        if effective != spec["expected"]:
            raise RuntimeError(f"Unexpected runtime context {effective} vs {spec['expected']}")
        print("READY", marks, flush=True)

        async def one(i, prompt, n):
            ids, parts, times = [], [], []
            raw = not isinstance(prompt, str)

            class Sink:
                def put(self, values):
                    times.append(clock())

            sent = clock()
            if ember:
                submit = engine.submit_token_ids if raw else engine.submit_many
                (f,) = submit([prompt], n, stream_sinks=[Sink()])
                result = await asyncio.wrap_future(f)
                ids, text = result["token_ids"], result["text"]
            elif group == "V":
                params = SamplingParams(
                    temperature=0,
                    ignore_eos=True,
                    max_tokens=n,
                    detokenize=True,
                    output_kind=RequestOutputKind.DELTA,
                )
                data = {"prompt_token_ids": prompt} if raw else prompt
                async for result in engine.generate(data, params, str(i)):
                    for item in result.outputs:
                        ids.extend(item.token_ids)
                        times.extend([clock()] * (len(ids) - len(times)))
                        parts.append(item.text)
                text = "".join(parts)
            else:
                field = {"input_ids": prompt} if raw else {"prompt": prompt}
                gen = await engine.async_generate(
                    **field,
                    stream=True,
                    sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=n),
                )
                async for item in gen:
                    if delta:
                        ids.extend(item["output_ids"])
                        parts.append(item.get("text", ""))
                    else:
                        ids = item["output_ids"]
                    times.extend([clock()] * (len(ids) - len(times)))
                text = "".join(parts) if delta else item["text"]
            done = clock()
            if len(ids) != n or len(times) != n or not isinstance(text, str):
                raise ValueError((i, len(ids), len(times), n, type(text)))
            completed.append(dict(request=i, ids=ids, times=times, text=text, sent=sent, done=done))
            k = len(completed)
            if k in (1, 16, 64) or k % 128 == 0:
                print("COMPLETE", k, i, round((done - marks["ready"]) / 1e9, 3), flush=True)

        if phase in ("save", "short"):
            await one(0, "The capital of France is", 16)
        else:
            buf = mmap.mmap(spec["fd"], 0, access=mmap.ACCESS_READ)
            data = memoryview(buf).cast("I")
            jobs = spec["jobs"]

            def prompt(job):
                _, offset, x, y = job
                return data[offset : offset + x].tolist()

            if phase == "check":
                await one(0, "The capital of France is", 16)
                longest = max(jobs, key=lambda x: x[2] + x[3])
                await one(-1, prompt(longest), longest[3])
                prompts = json.loads(Path(spec["fixture"]).read_bytes())
                await one(-2, prompts[0], 32)
                await asyncio.gather(*(one(-2 - i, prompts[i], 32) for i in range(1, 5)))
                it = iter(enumerate(prompts[5:], 1))

                async def fixed():
                    for i, p in it:
                        await one(i, p, 1024)

                await asyncio.gather(*(fixed() for _ in range(64)))
                # Separate from the C64 window. Negative IDs cannot enter the reference set.
                if "drain" in spec:
                    probe = spec["drain"]
                    for batch in probe["batches"]:
                        prompts = []
                        for row in batch:
                            job = jobs[row["source"] - 1]
                            assert job[0] == row["source"]
                            prompts.append(prompt(job) + row["prefix"])
                        await asyncio.gather(*(
                            one(-10 * len(batch) - i, p, probe["outputs"])
                            for i, p in enumerate(prompts)
                        ))
            else:
                it = iter(jobs)

                async def worker():
                    for job in it:
                        await one(job[0], prompt(job), job[3])

                await asyncio.gather(*(worker() for _ in range(64)))
        marks["end"] = max(x["done"] for x in completed)
        if group == "V":
            from prometheus_client import REGISTRY

            cfg = engine.vllm_config
            dump(
                path / "actual.json",
                {
                    k: str(getattr(cfg, k, None))
                    for k in [
                        "cache_config",
                        "scheduler_config",
                        "parallel_config",
                        "attention_config",
                        "compilation_config",
                        "kernel_config",
                        "optimization_level",
                    ]
                },
            )
            dump(
                path / "metrics.json",
                [
                    (s.name, s.labels, s.value)
                    for m in REGISTRY.collect()
                    for s in m.samples
                    if s.name.startswith("vllm:") and s.name.endswith(("_total", "_count", "_sum"))
                ],
            )
        elif not ember:
            dump(path / "actual.json", vars(args))
    finally:
        dump(path / "marks.json", marks)
        dump(path / "events.json", completed)
        if engine is not None:
            if ember:
                engine.close()
                dump(path / "engine.json", engine.profile_report()["execution"])
            else:
                engine.shutdown()


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
