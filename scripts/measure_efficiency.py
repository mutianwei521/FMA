"""  # opening docstring for module
Model Efficiency Measurement

Paper reference:
  - Fig. 2c: Efficiency comparison (params vs FPS scatter plot)
  - Table S1: FMA-ViT specs (6.47M params, 76.3 FPS, 13.1ms latency, 0.27GB)
  - Section "Computational efficiency" (Results)

Measures:
  1. Parameter count (M)
  2. FLOPs (G) via fvcore
  3. FPS and latency (GPU warm-up + timed inference)
  4. Peak GPU memory (GB)

All measurements use 512x512 input on a single GPU with batch_size=1.
"""  # closing docstring for module
import sys  # import system utilities for path manipulation
import time  # import time module for performance measurement
from pathlib import Path  # import Path for filesystem path handling
import torch  # import PyTorch deep learning framework
import torch.nn as nn  # import PyTorch neural network module
import numpy as np  # import NumPy for statistical calculations
from fvcore.nn import FlopCountAnalysis, parameter_count_table  # import fvcore tools for FLOPs and parameter counting

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # add project root to Python path for local imports
import fma_vit  # noqa  # import fma_vit to register custom model architectures
from timm.models import create_model  # import timm factory function to instantiate models by name


def measure_fps(model, input_size=(1, 3, 512, 512), device='cuda',  # measure inference speed in frames per second
                warmup=50, num_runs=200, use_amp=True):  # configurable warmup, runs, and mixed-precision toggle
    """Measure FPS with warmup and proper CUDA synchronization."""  # docstring
    model.eval()  # set model to evaluation mode (disable dropout, batchnorm training)
    dummy = torch.randn(*input_size, device=device)  # create random input tensor on target device

    # Warmup
    with torch.no_grad():  # disable gradient computation for inference
        for _ in range(warmup):  # run warmup iterations to stabilise GPU clocks and caches
            if use_amp:  # check if automatic mixed precision is enabled
                with torch.amp.autocast('cuda'):  # enable FP16 mixed-precision context
                    _ = model(dummy)  # run forward pass under AMP
            else:  # full-precision mode
                _ = model(dummy)  # run forward pass in FP32

    torch.cuda.synchronize()  # wait for all warmup GPU operations to complete

    # Timed runs
    times = []  # list to store per-run latencies
    with torch.no_grad():  # disable gradients for timing runs
        for _ in range(num_runs):  # iterate over timed inference runs
            torch.cuda.synchronize()  # sync before starting timer to drain GPU queue
            t0 = time.perf_counter()  # record start time with high-resolution clock
            if use_amp:  # check if AMP is enabled
                with torch.amp.autocast('cuda'):  # enable FP16 autocast
                    _ = model(dummy)  # forward pass under mixed precision
            else:  # FP32 mode
                _ = model(dummy)  # forward pass in full precision
            torch.cuda.synchronize()  # sync after forward pass to ensure GPU is done
            t1 = time.perf_counter()  # record end time
            times.append(t1 - t0)  # store elapsed time for this run

    times = np.array(times)  # convert times list to NumPy array for stats
    # Use median to be robust against outliers
    median_time = np.median(times)  # compute median latency (robust to outliers)
    mean_time = np.mean(times)  # compute mean latency
    std_time = np.std(times)  # compute standard deviation of latencies
    fps_median = 1.0 / median_time  # convert median latency to FPS
    fps_mean = 1.0 / mean_time  # convert mean latency to FPS

    return {  # return dictionary of timing statistics
        'median_time_ms': median_time * 1000,  # median latency in milliseconds
        'mean_time_ms': mean_time * 1000,  # mean latency in milliseconds
        'std_time_ms': std_time * 1000,  # standard deviation in milliseconds
        'fps_median': fps_median,  # frames per second based on median
        'fps_mean': fps_mean,  # frames per second based on mean
        'min_time_ms': np.min(times) * 1000,  # fastest run in milliseconds
        'max_time_ms': np.max(times) * 1000,  # slowest run in milliseconds
    }  # end of return dict


def measure_memory(model, input_size=(1, 3, 512, 512), device='cuda', use_amp=True):  # measure peak GPU memory during inference
    """Measure peak GPU memory during inference."""  # docstring
    model.eval()  # set model to evaluation mode
    torch.cuda.reset_peak_memory_stats(device)  # reset peak memory tracker to zero
    torch.cuda.empty_cache()  # free unused cached GPU memory

    dummy = torch.randn(*input_size, device=device)  # create random input tensor on GPU

    with torch.no_grad():  # disable gradients for memory measurement
        if use_amp:  # check if mixed precision is enabled
            with torch.amp.autocast('cuda'):  # enable FP16 autocast
                _ = model(dummy)  # run forward pass under AMP
        else:  # full-precision mode
            _ = model(dummy)  # run forward pass in FP32

    peak_mem = torch.cuda.max_memory_allocated(device) / (1024**3)  # GB  # get peak allocated memory and convert bytes to GB
    return peak_mem  # return peak memory usage in GB


def main():  # entry point for efficiency benchmarking
    device = 'cuda'  # set computation device to CUDA GPU
    img_size = 512  # set input image resolution to 512x512

    print('=' * 70)  # print separator line
    print('FMA-ViT Efficiency Measurement')  # print benchmark title
    print(f'Device: {torch.cuda.get_device_name(0)}')  # print GPU device name
    print(f'Input: {img_size}x{img_size}, FP16 mixed precision')  # print input configuration
    print('=' * 70)  # print separator line

    # Create model
    model = create_model('tost_crack_v2_tiny', pretrained=False,  # instantiate FMA-ViT tiny variant without pretrained weights
                         img_size=img_size, num_dirs=4)  # configure for 512px input with 4 directional heads
    model = model.to(device)  # move model parameters to GPU
    model.eval()  # set model to evaluation mode

    # 1. Parameter count
    total_params = sum(p.numel() for p in model.parameters())  # count total number of parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # count only trainable parameters
    print(f'\n--- Parameter Count ---')  # print section header
    print(f'Total parameters: {total_params:,} ({total_params/1e6:.2f}M)')  # print total params with millions
    print(f'Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)')  # print trainable params with millions

    # Detailed parameter breakdown
    print(f'\n--- Parameter Breakdown ---')  # print section header
    print(parameter_count_table(model, max_depth=2))  # print hierarchical parameter count table

    # 2. FLOPs
    print(f'\n--- FLOPs ---')  # print section header
    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)  # create dummy input for FLOP analysis
    flops = FlopCountAnalysis(model, dummy_input)  # initialise FLOP counter with model and input
    total_flops = flops.total()  # compute total floating-point operations
    print(f'Total FLOPs: {total_flops:,} ({total_flops/1e9:.2f}G)')  # print FLOPs in giga-FLOPs

    # 3. FPS (FP32)
    print(f'\n--- FPS (FP32) ---')  # print section header
    fps_fp32 = measure_fps(model, device=device, use_amp=False)  # measure FPS without mixed precision
    print(f'Median: {fps_fp32["fps_median"]:.1f} FPS ({fps_fp32["median_time_ms"]:.1f}ms)')  # print median FPS and latency
    print(f'Mean: {fps_fp32["fps_mean"]:.1f} FPS ({fps_fp32["mean_time_ms"]:.1f}ms ± {fps_fp32["std_time_ms"]:.1f}ms)')  # print mean FPS with std dev
    print(f'Range: {fps_fp32["min_time_ms"]:.1f}ms - {fps_fp32["max_time_ms"]:.1f}ms')  # print min-max latency range

    # 4. FPS (FP16 mixed precision)
    print(f'\n--- FPS (FP16 Mixed Precision) ---')  # print section header
    fps_fp16 = measure_fps(model, device=device, use_amp=True)  # measure FPS with FP16 mixed precision
    print(f'Median: {fps_fp16["fps_median"]:.1f} FPS ({fps_fp16["median_time_ms"]:.1f}ms)')  # print median FPS under AMP
    print(f'Mean: {fps_fp16["fps_mean"]:.1f} FPS ({fps_fp16["mean_time_ms"]:.1f}ms ± {fps_fp16["std_time_ms"]:.1f}ms)')  # print mean FPS under AMP
    print(f'Range: {fps_fp16["min_time_ms"]:.1f}ms - {fps_fp16["max_time_ms"]:.1f}ms')  # print latency range under AMP

    # 5. Memory
    print(f'\n--- Memory Usage ---')  # print section header
    mem_fp32 = measure_memory(model, device=device, use_amp=False)  # measure peak GPU memory in FP32
    mem_fp16 = measure_memory(model, device=device, use_amp=True)  # measure peak GPU memory in FP16
    print(f'Peak GPU memory (FP32): {mem_fp32:.2f} GB')  # print FP32 peak memory
    print(f'Peak GPU memory (FP16): {mem_fp16:.2f} GB')  # print FP16 peak memory

    # 6. Batch throughput test
    print(f'\n--- Batch Throughput (batch_size=4, FP16) ---')  # print section header
    fps_batch = measure_fps(model, input_size=(4, 3, img_size, img_size),  # measure throughput with batch size 4
                           device=device, use_amp=True, warmup=20, num_runs=50)  # fewer runs for batch test
    print(f'Median: {fps_batch["fps_median"]*4:.1f} images/s ({fps_batch["median_time_ms"]:.1f}ms per batch)')  # print batch throughput (multiply by batch size)

    # Summary
    print(f'\n{"=" * 70}')  # print separator line
    print(f'SUMMARY')  # print summary title
    print(f'{"=" * 70}')  # print separator line
    print(f'Parameters:     {total_params/1e6:.2f}M')  # print parameter count summary
    print(f'FLOPs:          {total_flops/1e9:.2f}G')  # print FLOPs summary
    print(f'FPS (FP16):     {fps_fp16["fps_median"]:.1f}')  # print FP16 FPS summary
    print(f'FPS (FP32):     {fps_fp32["fps_median"]:.1f}')  # print FP32 FPS summary
    print(f'Memory (FP16):  {mem_fp16:.2f} GB')  # print FP16 memory summary
    print(f'Memory (FP32):  {mem_fp32:.2f} GB')  # print FP32 memory summary
    print(f'Latency (FP16): {fps_fp16["median_time_ms"]:.1f} ms')  # print FP16 latency summary
    print(f'{"=" * 70}')  # print closing separator line


if __name__ == '__main__':  # guard for direct script execution
    main()  # run the efficiency measurement pipeline
