"""Child entry point for the Mac memory guard."""

from nanoquant_mlx.qwen4_chat import options, worker

if __name__ == "__main__":
    worker(options())
