"""vLLM server configuration and health-check utilities.

vLLM serves LLMs with continuous batching, PagedAttention for efficient
KV-cache management, and an OpenAI-compatible API.

Usage (standalone)::

    # Start vLLM with our config
    python -m ml.inference.serving.vllm_config --print-cmd | bash

    # Or start directly:
    python -m vllm.entrypoints.openai.api_server \\
        --model meta-llama/Meta-Llama-3.1-8B-Instruct \\
        --host 0.0.0.0 --port 8100 \\
        --tensor-parallel-size 1 \\
        --gpu-memory-utilization 0.90 \\
        --max-model-len 2048

Docker Compose integration::

    services:
      vllm:
        image: vllm/vllm-openai:latest
        command: >
          --model meta-llama/Meta-Llama-3.1-8B-Instruct
          --host 0.0.0.0 --port 8000
          --tensor-parallel-size 1
          --gpu-memory-utilization 0.90
          --max-model-len 2048
        ports:
          - "8100:8000"
        deploy:
          resources:
            reservations:
              devices:
                - driver: nvidia
                  count: 1
                  capabilities: [gpu]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class VLLMConfig:
    """Configuration for a vLLM OpenAI-compatible server."""

    model_path: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    host: str = "0.0.0.0"
    port: int = 8100
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 2048
    dtype: str = "auto"
    quantization: str | None = None
    enforce_eager: bool = False
    trust_remote_code: bool = False
    api_key: str | None = None
    extra_args: list[str] = field(default_factory=list)

    def to_cli_args(self) -> list[str]:
        """Generate CLI arguments for ``python -m vllm.entrypoints.openai.api_server``."""
        args = [
            "--model", self.model_path,
            "--host", self.host,
            "--port", str(self.port),
            "--tensor-parallel-size", str(self.tensor_parallel_size),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-model-len", str(self.max_model_len),
            "--dtype", self.dtype,
        ]
        if self.quantization:
            args.extend(["--quantization", self.quantization])
        if self.enforce_eager:
            args.append("--enforce-eager")
        if self.trust_remote_code:
            args.append("--trust-remote-code")
        if self.api_key:
            args.extend(["--api-key", self.api_key])
        args.extend(self.extra_args)
        return args

    def to_command(self) -> str:
        """Return the full shell command string."""
        args = " ".join(self.to_cli_args())
        return f"python -m vllm.entrypoints.openai.api_server {args}"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


async def check_vllm_health(base_url: str, timeout: float = 5.0) -> bool:
    """Check if a vLLM server is healthy."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{base_url}/health")
            healthy = resp.status_code == 200
            if healthy:
                logger.info("vLLM server at {} is healthy", base_url)
            else:
                logger.warning("vLLM health check returned {}", resp.status_code)
            return healthy
    except httpx.ConnectError:
        logger.warning("vLLM server at {} is not reachable", base_url)
        return False


async def list_vllm_models(base_url: str, timeout: float = 5.0) -> list[str]:
    """List models available on a vLLM server."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{base_url}/v1/models")
            resp.raise_for_status()
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]
    except Exception as exc:
        logger.warning("Failed to list vLLM models: {}", exc)
        return []


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM configuration helper")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--gpu-mem", type=float, default=0.90, help="GPU memory utilization")
    parser.add_argument("--max-len", type=int, default=2048, help="Max model length")
    parser.add_argument("--quantization", type=str, default=None, choices=["awq", "gptq", "squeezellm"])
    parser.add_argument("--print-cmd", action="store_true", help="Print launch command and exit")
    parser.add_argument("--check-health", type=str, default=None, help="URL to health-check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.check_health:
        import asyncio

        healthy = asyncio.run(check_vllm_health(args.check_health))
        raise SystemExit(0 if healthy else 1)

    config = VLLMConfig(
        model_path=args.model,
        port=args.port,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_len,
        quantization=args.quantization,
    )

    if args.print_cmd:
        print(config.to_command())
    else:
        print("vLLM launch command:")
        print(f"  {config.to_command()}")
        print(f"\nAPI base URL: {config.base_url}")
        print(f"OpenAI-compatible endpoint: {config.base_url}/v1/completions")


if __name__ == "__main__":
    main()
