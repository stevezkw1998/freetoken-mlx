import argparse
import sys

from .runtime import run, run_demo


def main(argv=None):
    p = argparse.ArgumentParser(description="Stream Qwen2-MoE experts through an MLX LRU cache")
    p.add_argument("--model", default="Qwen/Qwen1.5-MoE-A2.7B")
    p.add_argument("--prompt", default="Explain why Apple Silicon uses unified memory in one sentence.")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--expert-cache", type=int, default=4, help="resident experts per MoE layer")
    p.add_argument("--json", action="store_true", help="print only final benchmark JSON")
    p.add_argument("--demo", action="store_true", help="download-free executable cache/streaming PoC")
    args = p.parse_args(argv)
    try:
        if args.demo:
            run_demo(args.prompt, args.expert_cache, args.json)
        else:
            run(args.model, args.prompt, args.max_tokens, args.expert_cache, args.json)
    except (RuntimeError, ValueError) as exc:
        p.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
