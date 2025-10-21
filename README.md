<p align="center">
  <img src="logo.svg" alt="ELEXA Logo" width="300"/>
</p>

# Elexa

High-precision power profiling framework for accelerators

## Overview

Elexa is a Python framework for high-precision, real-time power measurement of accelerators. It supports multiple monitoring devices with flexible sampling strategies for performance optimization and energy analysis.

## Features

- **High-Precision Sampling**: Up to 200Hz+ with configurable jitter
- **Multi-Device Support**: NVIDIA GPUs (pynvml) + PMD2 hardware monitors
- **Real-Time Profiling**: Thread-based monitoring with minimal overhead
- **Statistical Analysis**: Mean, std, percentiles, energy consumption
- **Easy Integration**: Simple context manager API

![LLM Power Analysis](examples/llm_power_analysis_fixed.png)

## Installation

```bash
pip install pyserial numpy pynvml
git clone https://github.com/devcow85/elexa.git
cd elexa
pip install -e .
```

## Quick Start

### Basic Usage

```python
from elexa import NvidiaPowerMonitor, PowerProfiler

monitor = NvidiaPowerMonitor(gpu_index=0, sampling_interval=0.005)

with PowerProfiler(monitor, name="my_workload") as profiler:
    run_my_workload()

print(profiler.summary())
```

### Multi-Device Monitoring

```python
from elexa import NvidiaPowerMonitor, PMD2PowerMonitor, PowerProfiler

monitors = [
    NvidiaPowerMonitor(gpu_index=0, sampling_interval=0.005),
    PMD2PowerMonitor(channels='PCIE1+PCIE2+PCIE3', sampling_interval=0.005)
]

with PowerProfiler(monitors, name="dual_monitor") as profiler:
    run_workload()

print(profiler.summary())
```

### Sampling with Jitter

```python
# Add 50% random jitter to avoid aliasing
monitor = NvidiaPowerMonitor(
    gpu_index=0,
    sampling_interval=0.005,
    sampling_jitter=0.5  # ±50% variation
)
```

## Examples

### PyTorch MatMul

```bash
python examples/pytorch_matmul_profile.py
```

Demonstrates idle → active → idle power transitions.

### LLM Power Analysis

```bash
python examples/llm_power_profile.py
```

Comprehensive LLM inference profiling with:
- Prefill vs decode power analysis
- Per-token energy consumption
- Statistical power distribution

## API

### NvidiaPowerMonitor

```python
NvidiaPowerMonitor(
    gpu_index=0,              # GPU device index
    sampling_interval=0.005,  # 5ms (200Hz)
    sampling_jitter=0.0       # 0.0-1.0 (0=fixed, 1=±100%)
)
```

### PMD2PowerMonitor

```python
PMD2PowerMonitor(
    channels='PCIE1+PCIE2',   # PCIE1/2/3, EPS1/2, HPWR1/2, ATX24_12V
    sampling_interval=0.005,
    sampling_jitter=0.0
)
```

### PowerProfiler

```python
with PowerProfiler(monitors, name="profile") as profiler:
    # Your code here
    pass

results = profiler.results()      # Get detailed dict
print(profiler.summary())         # Print summary
profiler.export("output.json")    # Export to JSON
```

## Advanced Usage

### Custom Analysis

```python
from elexa import NvidiaPowerMonitor

monitor = NvidiaPowerMonitor(sampling_interval=0.005)
monitor.connect()
monitor.start()

run_workload()

samples = monitor.stop()  # numpy array: [[timestamp, power], ...]
monitor.close()

# Custom processing
timestamps = samples[:, 0]
power = samples[:, 1]
energy = np.sum(power[:-1] * np.diff(timestamps))  # Joules
```

### Phase-Based Analysis

```python
from elexa import PowerProfiler, NvidiaPowerMonitor

monitor = NvidiaPowerMonitor(sampling_interval=0.005)

with PowerProfiler(monitor) as profiler:
    time.sleep(2.0)  # Idle
    idle_end = time.perf_counter() - profiler._start_time

    run_workload()  # Active
    active_end = time.perf_counter() - profiler._start_time

    time.sleep(2.0)  # Cooldown

samples = profiler._samples[list(profiler._samples.keys())[0]]
idle_power = np.mean(samples[samples[:, 0] < idle_end][:, 1])
active_power = np.mean(samples[(samples[:, 0] >= idle_end) &
                                (samples[:, 0] < active_end)][:, 1])
```

## Performance

- **Overhead**: <1% CPU per monitor, ~800KB per 100k samples
- **GPU Impact**: None (read-only operations)
- **Recommended Intervals**:
  - 5ms (200Hz) - General purpose
  - 1ms (1000Hz) - Short bursts
  - 10ms (100Hz) - Long workloads

## License

MIT License

## Contact

- Author: Seokhun Jeon
- Email: seokhun.jeon@keti.re.kr
- GitHub: https://github.com/devcow85/elexa
