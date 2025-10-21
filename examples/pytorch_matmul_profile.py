"""
PyTorch GPU matmul power profiling example
Demonstrates idle -> active -> idle power monitoring with dual monitors
"""

import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from elexa import NvidiaPowerMonitor, PMD2PowerMonitor, PowerProfiler


def run_matmul_workload(size=8192, iterations=50):
    """Run matrix multiplication workload on GPU"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if device.type != 'cuda':
        raise RuntimeError("CUDA not available. This example requires a GPU.")

    print(f"Running matmul on {torch.cuda.get_device_name(0)}")
    print(f"Matrix size: {size}x{size}")
    print(f"Iterations: {iterations}")

    # Warm up
    A = torch.randn(size, size, device=device)
    B = torch.randn(size, size, device=device)
    _ = torch.matmul(A, B)
    torch.cuda.synchronize()

    # Actual workload
    for i in range(iterations):
        A = torch.randn(size, size, device=device)
        B = torch.randn(size, size, device=device)
        C = torch.matmul(A, B)
        torch.cuda.synchronize()

    del A, B, C
    torch.cuda.empty_cache()


def plot_power_trace(samples_dict, workload_start, workload_end, output_path='power_trace.png'):
    """Plot power trace with workload execution highlighted and sampling markers"""
    if not samples_dict:
        print("No samples to plot")
        return

    fig, ax = plt.subplots(figsize=(14, 7))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    markers = ['o', 's', '^', 'D']

    all_powers = []

    # Plot each monitor
    for idx, (monitor_name, samples) in enumerate(samples_dict.items()):
        if len(samples) == 0:
            continue

        timestamps = samples[:, 0]
        power = samples[:, 1]
        all_powers.extend(power)

        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        # Plot line
        ax.plot(timestamps, power, linewidth=1.5, alpha=0.8, color=color,
                label=monitor_name.replace('_', ' '))

        # Plot markers (subsample for readability)
        marker_interval = max(1, len(timestamps) // 100)
        ax.plot(timestamps[::marker_interval], power[::marker_interval],
                marker=marker, markersize=3, linestyle='', alpha=0.6, color=color)

    # Highlight workload execution period
    ax.axvspan(workload_start, workload_end, alpha=0.2, color='red',
               label=f'Workload ({workload_end-workload_start:.2f}s)', zorder=0)

    # Calculate statistics
    if all_powers:
        mean_power = np.mean(all_powers)
        max_power = np.max(all_powers)
        min_power = np.min(all_powers)

        # Add horizontal line for mean
        ax.axhline(y=mean_power, color='gray', linestyle='--',
                   label=f'Mean: {mean_power:.1f}W', alpha=0.5, linewidth=1.5)

        # Add watermark-style text annotations (centered vertically)
        first_samples = list(samples_dict.values())[0]
        max_time = first_samples[-1, 0]
        mid_power = (max_power + min_power) / 2

        # IDLE (left)
        ax.text(workload_start/2, mid_power,
                'IDLE', ha='center', va='center', fontsize=35,
                fontweight='bold', style='italic', color='gray', alpha=0.15, zorder=1)

        # ACTIVE (center)
        ax.text((workload_start+workload_end)/2, mid_power,
                'ACTIVE', ha='center', va='center', fontsize=35,
                fontweight='bold', style='italic', color='red', alpha=0.2, zorder=1)

        # IDLE (right)
        ax.text(workload_end + (max_time-workload_end)/2, mid_power,
                'IDLE', ha='center', va='center', fontsize=35,
                fontweight='bold', style='italic', color='gray', alpha=0.15, zorder=1)

    ax.set_xlabel('Time (s)', fontsize=16, fontweight='bold')
    ax.set_ylabel('Power (W)', fontsize=16, fontweight='bold')
    ax.set_title('GPU Power Consumption: Idle -> Active -> Idle', fontsize=18, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linewidth=1)
    ax.legend(loc='upper right', fontsize=13, framealpha=0.9)
    ax.tick_params(axis='both', which='major', labelsize=13)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Power trace saved to {output_path}")
    plt.close()


def main():
    print("\n" + "="*60)
    print("PyTorch GPU Matmul Power Profiling")
    print("="*60 + "\n")

    # Configuration
    IDLE_TIME = 2.0      # seconds
    ACTIVE_TIME = 5.0    # seconds
    SAMPLING = 0.010     # 5ms (200Hz)
    MATRIX_SIZE = 8192

    # Create monitors
    monitors = []

    # Try NVIDIA monitor
    try:
        nvidia_monitor = NvidiaPowerMonitor(gpu_index=0, sampling_interval=SAMPLING)
        monitors.append(nvidia_monitor)
        print("✓ NVIDIA monitor added")
    except Exception as e:
        print(f"✗ NVIDIA monitor not available: {e}")

    # Try PMD2 monitor
    try:
        pmd2_monitor = PMD2PowerMonitor(channels='PCIE1+PCIE2+PCIE3', sampling_interval=SAMPLING)
        monitors.append(pmd2_monitor)
        print("✓ PMD2 monitor added")
    except Exception as e:
        print(f"✗ PMD2 monitor not available: {e}")

    if not monitors:
        print("Error: No monitors available")
        return

    print(f"\nUsing {len(monitors)} monitor(s)")

    # Track workload timing
    workload_start_time = None
    workload_end_time = None

    try:
        with PowerProfiler(monitors, name="pytorch_matmul") as profiler:
            print("Phase 1: Idle (2s)")
            print("  Measuring baseline GPU power...")
            time.sleep(IDLE_TIME)

            print("\nPhase 2: Active (5s)")
            print("  Running GPU matmul workload...")
            workload_start_time = time.perf_counter() - profiler._start_time
            start_time = time.time()
            run_matmul_workload(size=MATRIX_SIZE, iterations=50)
            workload_time = time.time() - start_time
            workload_end_time = time.perf_counter() - profiler._start_time
            print(f"  Workload completed in {workload_time:.2f}s")

            # Additional time to capture tail
            remaining = ACTIVE_TIME - workload_time
            if remaining > 0:
                time.sleep(remaining)

            print("\nPhase 3: Idle (2s)")
            print("  Measuring cooldown...")
            time.sleep(IDLE_TIME)

        # Get results
        print("\n" + "="*60)
        print("Profiling Results")
        print("="*60)
        print(profiler.summary())

        # Get samples for plotting
        results = profiler.results()

        # Collect all samples
        samples_dict = profiler._samples

        if samples_dict:
            total_samples = sum(len(s) for s in samples_dict.values())
            print(f"\nCollected {total_samples} total samples across {len(samples_dict)} monitor(s)")

            for monitor_name, samples in samples_dict.items():
                if len(samples) > 0:
                    sampling_rate = len(samples) / results['duration']

                    # Calculate actual sampling interval
                    if len(samples) > 1:
                        time_diffs = np.diff(samples[:, 0])
                        avg_interval = np.mean(time_diffs)
                        std_interval = np.std(time_diffs)
                        min_interval = np.min(time_diffs)
                        max_interval = np.max(time_diffs)

                        print(f"  {monitor_name}: {len(samples)} samples ({sampling_rate:.1f} Hz)")
                        print(f"    Target interval: {SAMPLING*1000:.2f}ms")
                        print(f"    Actual interval: {avg_interval*1000:.2f}±{std_interval*1000:.2f}ms (min={min_interval*1000:.2f}ms, max={max_interval*1000:.2f}ms)")
                    else:
                        print(f"  {monitor_name}: {len(samples)} samples ({sampling_rate:.1f} Hz)")

            # Plot power trace with workload highlighting
            plot_power_trace(samples_dict, workload_start_time, workload_end_time,
                           'examples/pytorch_matmul_power_trace.png')

            # Calculate idle vs active power for each monitor
            idle_threshold = IDLE_TIME
            active_start = idle_threshold
            active_end = active_start + ACTIVE_TIME

            print(f"\nPower Analysis:")
            for monitor_name, samples in samples_dict.items():
                if len(samples) == 0:
                    continue

                idle_samples = samples[samples[:, 0] < idle_threshold]
                active_samples = samples[(samples[:, 0] >= active_start) &
                                         (samples[:, 0] < active_end)]

                if len(idle_samples) > 0 and len(active_samples) > 0:
                    idle_power = np.mean(idle_samples[:, 1])
                    active_power = np.mean(active_samples[:, 1])
                    power_increase = active_power - idle_power

                    print(f"\n  {monitor_name}:")
                    print(f"    Idle power: {idle_power:.1f}W")
                    print(f"    Active power: {active_power:.1f}W")
                    print(f"    Power increase: {power_increase:.1f}W ({power_increase/idle_power*100:.1f}%)")

        print("\n" + "="*60)
        print("Profiling completed successfully!")
        print("="*60 + "\n")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
