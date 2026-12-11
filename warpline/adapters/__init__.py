"""Pluggable GPU/AI Infra evidence adapters."""

from .ncu import parse_ncu_csv, summarize_ncu
from .nsys import (
    parse_nsys_api_sum,
    parse_nsys_kern_sum,
    parse_nsys_mem_sum,
    parse_nsys_sqlite,
    summarize_nsys,
)
from .ptxas import parse_ptxas_log, summarize_ptxas
from .torch_bench import normalize_benchmark_payload

__all__ = [
    "parse_nsys_kern_sum",
    "parse_nsys_api_sum",
    "parse_nsys_mem_sum",
    "parse_nsys_sqlite",
    "summarize_nsys",
    "parse_ncu_csv",
    "summarize_ncu",
    "parse_ptxas_log",
    "summarize_ptxas",
    "normalize_benchmark_payload",
]
