"""Shim: upstream qwen4 imports capture mode from here; this fork keeps it on cuda_graph_runner."""

from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode

__all__ = ["get_is_capture_mode"]
