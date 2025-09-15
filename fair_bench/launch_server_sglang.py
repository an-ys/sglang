import argparse
import os
import psutil
import sys

from exp_suite_sglang import BASE_MODEL, LORA_DIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-setting", type=str, default="S1")

    parser.add_argument("--num-users", type=int, required=True)
    parser.add_argument("--num-token", type=int, default=10000)

    # parser.add_argument("--scheduler", type=str, default="vtc")
    parser.add_argument("--scheduler", type=str, required=True)
    parser.add_argument("--fair-weights", type=float, nargs="+", default=[1])
    parser.add_argument("--enable-abort", action="store_true")
    parser.add_argument("--rate-limit", type=int, default=None)
    parser.add_argument("--predict-range", type=float, default=0)
    parser.add_argument("--cost-func", type=str, default="linear",
                        choices=["linear", "profile"])
    args = parser.parse_args()

    base_model = BASE_MODEL[args.model_setting]
    adapter_dirs = LORA_DIR[args.model_setting]

    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;9.0;9.2"
    
    cmd = (
        f"python -m sglang.launch_server --max-total-tokens {args.num_token}"
        " --device cuda"
        f" --model-path {base_model}"
        " --tokenizer-mode auto"
        # " --load-format dummy"
        f" --schedule-policy {args.scheduler}"
    )

    # num_iter = args.num_adapter // len(adapter_dirs) + 1
    # for i in range(num_iter):
    #     for adapter_dir in adapter_dirs:
    #         cmd += f" --lora {adapter_dir}-{i}"

    # ----
    # # Enable lora
    # num_iter = args.num_users // len(adapter_dirs) + 1
    # cmd += " --lora-paths"
    # for i in range(num_iter):        
    #     for adapter_dir in adapter_dirs:
    #         cmd += f" user-{i}={adapter_dir}"
    #         print(f"Adding LoRA adapter: user-{i}={adapter_dir}")
    # ----

    # cmd += " --fair-weights"
    # for w in args.fair_weights:
    #     cmd += f" {w}"

    # print(cmd)
    # exit()

    # print(cmd)
    os.system(cmd)
