"""
To run with real mode:
python run_exp.py --backend sglang --suite a10g --breakdown  --mode real

python run_exp.py --backend slora --suite a10g --breakdown  --mode real
with synthetic mode:
python run_exp.py --backend slora --suite a10g --breakdown  --mode synthetic
default to synthetic mode.
"""
import argparse
import asyncio
import csv
import json
from pathlib import Path
from pprint import pprint
import numpy as np
import os
import pickle
import sys
import time
from dataclasses import dataclass, asdict
from tqdm import tqdm
from typing import List, Tuple

import aiohttp

from exp_suite_sglang import BenchmarkConfig, get_all_suites, to_dict, BASE_MODEL
from trace_sglang import generate_requests, get_real_requests
sys.path.append("../bench_lora")

GB = 1024 ** 3

def attainment_func(response_time):
    response_ub = 6
    # 1 for < slo, 0 for >= slo
    if response_time < response_ub:
        return 1
    else:
        return 0

@dataclass
class Response:
    user_id: str
    prompt_len: int
    output_len: int
    request_latency: float
    first_token_latency: float
    req_time: float


async def send_request(
    backend: str,
    server: str,
    req_time: float,
    req_id: str,
    user_id: str,
    prompt: str,
    prompt_len: int,
    output_len: int,
    debug: bool,
) -> None:
    request_start_time = time.time()
    headers = {'Content-Type': 'application/json'}
    headers = {"User-Agent": "Benchmark Client"}
    
    if backend in ["sglang"]:
        # url = server + "/v1/chat/completions"
        url = server + "/generate"
        # print(url)

        data = {
            ("text" if isinstance(prompt, str) else "input_ids"): prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                # "ignore_eos": not args.disable_ignore_eos,
                "ignore_eos": True,
            },
            # "stream": not args.disable_stream,
            "stream": True,
            "user_id": user_id,
            # "return_logprob": args.return_logprob,
            "logprob_start_len": -1,
            # **request_func_input.extra_request_body,
        }
    else:
        raise NotImplementedError()

    first_token_latency = None
    timeout = aiohttp.ClientTimeout(total=3 * 3600)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
        while True:
            async with session.post(url, headers=headers, json=data) as response:
                chunks = []
                async for chunk, _ in response.content.iter_chunks():
                    if first_token_latency is None:
                        first_token_latency = time.time() - request_start_time
                    chunks.append(chunk)
            output = b"".join(chunks).decode("utf-8")
            # output = json.loads(output)
            # print(output)
            
            if '\"finished\": -1' not in output:
                break
            else:
                first_token_latency = None
                break
            # #     print(output)
            # #     print(json.loads(output))
            # break

    request_end_time = time.time()
    request_latency = request_end_time - request_start_time
    if first_token_latency is None: # avoid the case where the request is aborted
        first_token_latency = request_latency = -1
    print(f"req_id {req_id} req_time {req_time} user_id {user_id} "
          f"prompt_len {prompt_len} output_len {output_len} "
          f"request_latency {request_latency:.2f} s, first_token_latency {first_token_latency:.2f} s")
    return Response(user_id, prompt_len, output_len,
                    request_latency, first_token_latency, req_time)


async def benchmark(
    backend: str,
    server: str,
    input_requests: List[Tuple[str, str, str, int, int]],
    debug=False,
) -> None:
    start = time.time()
    tasks: List[asyncio.Task] = []
    for req in input_requests:
        await asyncio.sleep(start + req.req_time - time.time())
        if debug:
            print(f"{req.req_id} {req.req_time:.5f} wait {start + req.req_time - time.time():.5f} "
                  f"{req.user_id}")
        task = asyncio.create_task(send_request(backend, server, req.req_time,
                                                req.req_id, req.user_id,
                                                req.prompt, req.prompt_len, req.output_len,
                                                debug))
        tasks.append(task)
    responses = await asyncio.gather(*tasks)
    return responses

def get_users(num_users):
    return ["client_" + str(i) for i in range(num_users)]

def get_res_stats(responses, benchmark_time, backend):
    # get throughput
    num_abort = len([x for x in responses if x.first_token_latency is None])
    responses = [x for x in responses if x.first_token_latency is not None]
    throughput = len(responses) / benchmark_time
    # print(responses)
    print(f"Total time: {benchmark_time:.2f} s")
    print(f"Aborted Request: {num_abort}")
    print(f"Throughput: {throughput:.2f} requests/s")

    # compute the latency statistics.
    avg_latency = np.mean([x.request_latency for x in responses])
    print(f"Average latency: {avg_latency:.2f} s")
    avg_per_token_latency = np.mean([
        x.request_latency / (x.prompt_len + x.output_len)
        for x in responses
    ])
    print(f"Average latency per token: {avg_per_token_latency:.2f} s")
    avg_per_output_token_latency = np.mean([
        x.request_latency / x.output_len
        for x in responses
    ])
    print("Average latency per output token: "
          f"{avg_per_output_token_latency:.2f} s")

    # compute the first token latency
    first_token_latency = [x.request_latency for x in responses]
    avg_first_token_latency = np.mean(first_token_latency)
    print(f"Average first token latency: {avg_first_token_latency:.2f} s")
    print(f"90 percentile first token latency: < {np.percentile(first_token_latency, 90):.2f} s")
    print(f"50 percentile first token latency: < {np.percentile(first_token_latency, 50):.2f} s")

    # compute the attainment
    attainment = [attainment_func(x.request_latency) for x in responses]
    avg_attainment = np.mean(attainment)
    print(f"Average attainment: {avg_attainment:.2f}")

    # compute the per adapter first token latency (ftl) and attainment
    ftl_per_adapter = {}
    attainment_per_adapter = {}
    for x in responses:
        if x.user_id not in ftl_per_adapter:
            ftl_per_adapter[x.user_id] = [x.request_latency]
            attainment_per_adapter[x.user_id] = [attainment_func(x.request_latency)]
        else:
            ftl_per_adapter[x.user_id].append(x.request_latency)
            attainment_per_adapter[x.user_id].append(attainment_func(x.request_latency))
    for k, v in ftl_per_adapter.items():
        print(f"Average first token latency ({len(v)}) for adapter {k}: {np.mean(v)} s")
    for k, v in attainment_per_adapter.items():
        print(f"Average attainment ({len(v)}) for adapter {k}: {np.mean(v)}")

    # dump results
    result = {"total_time": benchmark_time, "num_abort": num_abort,
              "throughput": throughput,
              "avg_latency": avg_latency, "avg_per_token_latency": avg_per_token_latency,
              "avg_per_output_token_latency": avg_per_output_token_latency,
              "avg_first_token_latency": avg_first_token_latency,
              "avg_attainment": avg_attainment,
              "responses": [asdict(x) for x in responses]}
    res = {"config": to_dict(config), "result": result}
    
    return res


def run_exp(model_setting, backend, server, config, output, seed=42, debug=False):
    print([(k, v) for k, v in zip(BenchmarkConfig._fields, config)])

    num_users, alpha, req_rate, cv, duration, input_range, output_range, on_off, mode = config
    # assert duration >= 30
    base_model = BASE_MODEL[model_setting]

    if mode == "real":
        print("*** num_users, cv and alpha are not used in real mode ***")
        pkl_file_path = Path("real_trace.pkl")
        if pkl_file_path.exists():        
            with open(pkl_file_path, "rb") as pkl_file:
                obj = pickle.load(pkl_file)
            user_ids, requests = obj[0], obj[1]
        else:
            user_ids, requests = get_real_requests(trace_file="dummy_chat_conv_20231016.json",
                                                       req_rate=req_rate, duration=duration,
                                                       base_model=base_model, user_ids=user_ids,
                                                       input_range=input_range, output_range=output_range,
                                                       seed=seed)
            with open(pkl_file_path, "wb") as pkl_file:
                pickle.dump([user_ids, requests], pkl_file)
    else:
        user_ids = get_users(num_users)

        if len(user_ids) == 0:
            user_ids = "N/A"
            num_users = 1
        requests = generate_requests(len(user_ids), alpha, req_rate, cv, duration, input_range, output_range, on_off, mode, user_ids, seed=seed)
    avg_prompt_len = np.mean([req.prompt_len for req in requests])
    avg_output_len = np.mean([req.output_len for req in requests])
    avg_len = np.mean([req.prompt_len + req.output_len for req in requests])
    max_len = np.max([req.prompt_len + req.output_len for req in requests])
    print("num_users", len(user_ids), "num_requests", len(requests), "avg_len:", avg_len, "avg_prompt_len:", avg_prompt_len, "avg_output_len:", avg_output_len, "max_len:", max_len)
       
    if debug:
        print("num requests:", len(requests))
        for req in requests[:4]:
            print(req)

    # benchmark
    benchmark_start_time = time.time()
    responses = asyncio.run(benchmark(backend, server, requests, debug))
    benchmark_end_time = time.time()
    benchmark_time = benchmark_end_time - benchmark_start_time

    res = get_res_stats(responses, benchmark_time, backend)



    print("---")
    print("Output:")
    pprint(output)
    print("---")

    output.parent.mkdir(parents=True, exist_ok=True)    
    
    with open(output, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=str, default="sglang")
    parser.add_argument("--suite", type=str, default="default")

    parser.add_argument("--model-setting", type=str, default="S1")
    parser.add_argument("--debug", action="store_true")

    parser.add_argument("--append", action="store_true")

    parser.add_argument("--server", type=str, default="http://localhost:30000")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # set output file name
    if args.output is None:
        args.output = Path(f"all_results_{args.suite}.jsonl")
    if args.debug:
        args.output = Path("debug_" + args.output)

    suites = get_all_suites(debug=args.debug, suite=args.suite)

    if not args.append:
        args.output = Path(args.output)
        args.output.unlink(missing_ok=True)
        results = []
    else:
        with open(args.output, "r") as f:
            lines = f.readlines()
        results = [json.loads(line)["config"] for line in lines]

    for config in tqdm(suites, desc="suites"):
        if to_dict(config) not in results:
            stats = run_exp(args.model_setting, args.backend, args.server, config,
                            args.output, args.seed, args.debug)
