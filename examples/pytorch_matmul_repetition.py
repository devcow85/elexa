"""
PyTorch GPU matmul repetition profiling
Compares power measurement with varying idle intervals
Tests: idle->active->idle(1.0s)->active->idle
       idle->active->idle(0.5s)->active->idle
       idle->active->idle(0.1s)->active->idle
"""

import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from elexa import NvidiaPowerMonitor, PMD2PowerMonitor, PowerProfiler


def run_matmul_workload(size=8192, iterations=20, duration=1.0):
    """Run matrix multiplication workload for specified duration"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if device.type != 'cuda':
        raise RuntimeError("CUDA not available. This example requires a GPU.")

    # Warm up
    A = torch.randn(size, size, device=device)
    B = torch.randn(size, size, device=device)
    _ = torch.matmul(A, B)
    torch.cuda.synchronize()

    # Run for specified duration
    start_time = time.time()
    while (time.time() - start_time) < duration:
        A = torch.randn(size, size, device=device)
        B = torch.randn(size, size, device=device)
        C = torch.matmul(A, B)
        torch.cuda.synchronize()

    del A, B, C
    torch.cuda.empty_cache()


def run_test_sequence(monitor, middle_idle_time, test_name):
    """Run test sequence with specified middle idle time"""
    INITIAL_IDLE = 1.0
    WORKLOAD_TIME = 1.0
    FINAL_IDLE = 1.0
    MATRIX_SIZE = 8192
    SAMPLING = 0.005

    workload_times = []

    print(f"\n{test_name}: middle_idle={middle_idle_time}s")

    with PowerProfiler(monitor, name=test_name) as profiler:
        # Phase 1: Initial Idle
        print(f"  Phase 1: Initial idle ({INITIAL_IDLE}s)")
        time.sleep(INITIAL_IDLE)

        # Phase 2: First workload
        print(f"  Phase 2: First workload ({WORKLOAD_TIME}s)")
        workload_start1 = time.perf_counter() - profiler._start_time
        run_matmul_workload(size=MATRIX_SIZE, duration=WORKLOAD_TIME)
        workload_end1 = time.perf_counter() - profiler._start_time
        workload_times.append((workload_start1, workload_end1))

        # Phase 3: Middle Idle
        print(f"  Phase 3: Middle idle ({middle_idle_time}s)")
        time.sleep(middle_idle_time)

        # Phase 4: Second workload
        print(f"  Phase 4: Second workload ({WORKLOAD_TIME}s)")
        workload_start2 = time.perf_counter() - profiler._start_time
        run_matmul_workload(size=MATRIX_SIZE, duration=WORKLOAD_TIME)
        workload_end2 = time.perf_counter() - profiler._start_time
        workload_times.append((workload_start2, workload_end2))

        # Phase 5: Final Idle
        print(f"  Phase 5: Final idle ({FINAL_IDLE}s)")
        time.sleep(FINAL_IDLE)

    results = profiler.results()
    samples_dict = profiler._samples

    return samples_dict, workload_times, results


def plot_comparison(all_samples, all_workloads, test_names, output_path='power_comparison.png'):
    """Plot three test results vertically for comparison"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)

    colors = ['#2E86AB', '#A23B72', '#F18F01']
    markers = ['o', 's', '^']

    for idx, (ax, samples_dict, workload_times, test_name) in enumerate(zip(axes, all_samples, all_workloads, test_names)):
        if not samples_dict:
            continue

        all_powers = []

        # Plot each monitor
        for mon_idx, (monitor_name, samples) in enumerate(samples_dict.items()):
            if len(samples) == 0:
                continue

            timestamps = samples[:, 0]
            power = samples[:, 1]
            all_powers.extend(power)

            color = colors[mon_idx % len(colors)]
            marker = markers[mon_idx % len(markers)]

            # Plot line
            ax.plot(timestamps, power, linewidth=1.5, alpha=0.8, color=color,
                    label=monitor_name.replace('_', ' '))

            # Plot markers (subsample)
            marker_interval = max(1, len(timestamps) // 80)
            ax.plot(timestamps[::marker_interval], power[::marker_interval],
                    marker=marker, markersize=2, linestyle='', alpha=0.5, color=color)

        # Highlight workload periods
        for work_idx, (work_start, work_end) in enumerate(workload_times):
            ax.axvspan(work_start, work_end, alpha=0.15, color='red', zorder=0)

        if all_powers:
            mean_power = np.mean(all_powers)
            max_power = np.max(all_powers)
            min_power = np.min(all_powers)
            mid_power = (max_power + min_power) / 2

            # Add mean line
            ax.axhline(y=mean_power, color='gray', linestyle='--',
                       alpha=0.4, linewidth=1.5)

            # Get max time
            first_samples = list(samples_dict.values())[0]
            max_time = first_samples[-1, 0]

            # Calculate middle idle region
            if len(workload_times) == 2:
                middle_start = workload_times[0][1]
                middle_end = workload_times[1][0]
                middle_duration = middle_end - middle_start

                # Add watermark labels
                # IDLE (left)
                ax.text(workload_times[0][0]/2, mid_power,
                        'IDLE', ha='center', va='center', fontsize=36,
                        fontweight='bold', style='italic', color='gray', alpha=0.12, zorder=1)

                # ACTIVE (first)
                ax.text((workload_times[0][0] + workload_times[0][1])/2, mid_power,
                        'ACTIVE', ha='center', va='center', fontsize=36,
                        fontweight='bold', style='italic', color='red', alpha=0.15, zorder=1)

                # IDLE (middle) - with duration label
                middle_center = (middle_start + middle_end) / 2
                ax.text(middle_center, mid_power,
                        f'IDLE\n{middle_duration:.1f}s', ha='center', va='center', fontsize=36,
                        fontweight='bold', style='italic', color='gray', alpha=0.12, zorder=1)

                # ACTIVE (second)
                ax.text((workload_times[1][0] + workload_times[1][1])/2, mid_power,
                        'ACTIVE', ha='center', va='center', fontsize=36,
                        fontweight='bold', style='italic', color='red', alpha=0.15, zorder=1)

                # IDLE (right)
                ax.text(workload_times[1][1] + (max_time - workload_times[1][1])/2, mid_power,
                        'IDLE', ha='center', va='center', fontsize=36,
                        fontweight='bold', style='italic', color='gray', alpha=0.12, zorder=1)

        # Subplot settings
        ax.set_ylabel('Power (W)', fontsize=14, fontweight='bold')
        ax.set_title(test_name, fontsize=15, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3, linewidth=0.8)
        ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
        ax.tick_params(axis='both', which='major', labelsize=12)

    # X-label only on bottom plot
    axes[-1].set_xlabel('Time (s)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved to {output_path}")
    plt.close()


def analyze_middle_idle_impact(all_samples, all_workloads, test_names):
    """Analyze the impact of middle idle duration on power measurements"""
    print("\n" + "="*60)
    print("Middle Idle Impact Analysis")
    print("="*60)

    for samples_dict, workload_times, test_name in zip(all_samples, all_workloads, test_names):
        if not samples_dict or len(workload_times) != 2:
            continue

        print(f"\n{test_name}:")

        middle_start = workload_times[0][1]
        middle_end = workload_times[1][0]
        middle_duration = middle_end - middle_start

        for monitor_name, samples in samples_dict.items():
            if len(samples) == 0:
                continue

            # Extract regions
            active1_samples = samples[(samples[:, 0] >= workload_times[0][0]) &
                                     (samples[:, 0] <= workload_times[0][1])]
            middle_idle_samples = samples[(samples[:, 0] >= middle_start) &
                                         (samples[:, 0] <= middle_end)]
            active2_samples = samples[(samples[:, 0] >= workload_times[1][0]) &
                                     (samples[:, 0] <= workload_times[1][1])]

            if len(active1_samples) > 0 and len(middle_idle_samples) > 0 and len(active2_samples) > 0:
                active1_power = np.mean(active1_samples[:, 1])
                middle_power = np.mean(middle_idle_samples[:, 1])
                active2_power = np.mean(active2_samples[:, 1])

                print(f"  {monitor_name}:")
                print(f"    Middle idle duration: {middle_duration:.3f}s")
                print(f"    Middle idle samples: {len(middle_idle_samples)}")
                print(f"    Active1 power: {active1_power:.1f}W")
                print(f"    Middle idle power: {middle_power:.1f}W")
                print(f"    Active2 power: {active2_power:.1f}W")

                # Check if middle idle reached baseline
                power_drop = active1_power - middle_power
                power_drop_pct = (power_drop / active1_power) * 100
                print(f"    Power drop in middle idle: {power_drop:.1f}W ({power_drop_pct:.1f}%)")


def main():
    print("\n" + "="*60)
    print("PyTorch GPU Matmul Repetition Profiling")
    print("Comparing different middle idle intervals")
    print("="*60)

    # Create monitors
    monitors = []

    try:
        nvidia_monitor = NvidiaPowerMonitor(gpu_index=0, sampling_interval=0.005)
        monitors.append(nvidia_monitor)
        print("✓ NVIDIA monitor added")
    except Exception as e:
        print(f"✗ NVIDIA monitor not available: {e}")

    try:
        pmd2_monitor = PMD2PowerMonitor(channels='PCIE1+PCIE2+PCIE3', sampling_interval=0.005)
        monitors.append(pmd2_monitor)
        print("✓ PMD2 monitor added")
    except Exception as e:
        print(f"✗ PMD2 monitor not available: {e}")

    if not monitors:
        print("Error: No monitors available")
        return

    # Test configurations
    middle_idle_times = [1.0, 0.5, 0.1]
    test_names = [
        "Test 1: Middle Idle = 1.0s",
        "Test 2: Middle Idle = 0.5s",
        "Test 3: Middle Idle = 0.1s"
    ]

    all_samples = []
    all_workloads = []

    # Run tests
    for middle_idle, test_name in zip(middle_idle_times, test_names):
        samples_dict, workload_times, results = run_test_sequence(monitors, middle_idle, test_name)
        all_samples.append(samples_dict)
        all_workloads.append(workload_times)

    # Plot comparison
    plot_comparison(all_samples, all_workloads, test_names, 'examples/pytorch_matmul_repetition.png')

    # Analyze impact
    analyze_middle_idle_impact(all_samples, all_workloads, test_names)

    print("\n" + "="*60)
    print("Profiling completed successfully!")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
