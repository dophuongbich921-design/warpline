"""Tests for GPU/AI Infra evidence adapters: nsys, ncu, ptxas, multi-rank straggler."""

from __future__ import annotations

from warpline.adapters import (
    normalize_benchmark_payload,
    parse_ncu_csv,
    parse_nsys_api_sum,
    parse_nsys_kern_sum,
    parse_nsys_mem_sum,
    parse_ptxas_log,
    summarize_ncu,
    summarize_nsys,
    summarize_ptxas,
)


def test_nsys_adapters():
    kern_csv = (
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100.0,2947400,20,147370.0,147100.0,146000,149000,500.0,_fused_add_rmsnorm_tuned_kernel\n"
    )
    api_csv = (
        "Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "85.0,2500000,20,125000.0,125000.0,120000,130000,1000.0,cudaStreamSynchronize\n"
        "15.0,440000,20,22000.0,22000.0,20000,25000,500.0,cuLaunchKernel\n"
    )
    mem_csv = (
        "Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation\n"
        "100.0,120000,4,30000.0,30000.0,29000,31000,400.0,[CUDA memcpy PtoP]\n"
    )
    k = parse_nsys_kern_sum(kern_csv)
    k.update(parse_nsys_api_sum(api_csv))
    k.update(parse_nsys_mem_sum(mem_csv))
    assert k["unique_kernels"] == 1
    assert k["sync_api_us"] == 2500.0
    assert k["launch_api_us"] == 440.0
    assert k["total_mem_us"] == 120.0
    assert "memcpy 120.0 us" in summarize_nsys(k)


def test_ncu_and_ptxas_adapters():
    ncu_csv = """\
==PROF== Connected to process 1234
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","_fused_kernel","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","78.4"
"0","_fused_kernel","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","24.1"
"0","_fused_kernel","lts__t_sector_hit_rate.pct","%","62.5"
"0","_fused_kernel","sm__warps_active.avg.pct_of_peak_sustained_active","%","49.2"
"0","_fused_kernel","launch__registers_per_thread","register","64"
"0","_fused_kernel","l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum","sector","0"
"""
    parsed = parse_ncu_csv(ncu_csv)
    assert parsed["regime"] == "Memory-Bound"
    assert parsed["metrics"]["dram_throughput_pct"] == 78.4
    assert "DRAM=78.4%" in summarize_ncu(parsed)

    ptxas = """\
ptxas info    : Compiling entry function '_fused_kernel' for 'sm_89'
ptxas info    : Used 64 registers, 4096 bytes smem, 128 bytes spill stores, 64 bytes spill loads
"""
    p = parse_ptxas_log(ptxas)
    assert p["max_registers"] == 64
    assert p["total_spill_bytes"] == 192
    assert "192 B total spills" in summarize_ptxas(p)


def test_multi_rank_straggler_aggregation():
    raw = {
        "geo_bw_gbps": 420.0,
        "ranks": [
            {"rank": 0, "latency_us": 120.0},
            {"rank": 1, "latency_us": 122.0},
            {"rank": 2, "latency_us": 168.0},
            {"rank": 3, "latency_us": 121.0},
        ],
    }
    norm = normalize_benchmark_payload(raw, "geo_bw_gbps")
    rs = norm["rank_summary"]
    assert rs["world_size"] == 4
    assert rs["straggler_rank"] == 2
    assert rs["skew_ratio"] == 1.4
