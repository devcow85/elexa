"""
Base class for power monitoring
"""

import numpy as np
import random
import time
import threading
import queue
from abc import ABC, abstractmethod


class PowerMonitor(ABC):
    """Abstract base class for power monitors"""

    def __init__(self, sampling_interval=0.005, sampling_jitter=0.0, buffer_size=100000):
        """
        Initialize power monitor

        Args:
            sampling_interval: Base sampling interval in seconds (default: 5ms)
            sampling_jitter: Sampling jitter as fraction of interval (0.0-1.0)
                            0.0 = fixed interval (no jitter)
                            0.5 = ±50% random variation
                            1.0 = ±100% random variation (0 to 2x interval)
            buffer_size: Maximum number of samples to buffer
        """
        self.sampling_interval = sampling_interval
        self.sampling_jitter = max(0.0, min(1.0, sampling_jitter))  # Clamp to [0, 1]
        self.buffer_size = buffer_size
        self.monitoring = False
        self.samples = []
        self.sample_queue = queue.Queue(maxsize=buffer_size)
        self.thread = None
        self.start_time = None

    @abstractmethod
    def connect(self):
        """Connect to device"""
        pass

    @abstractmethod
    def read_power(self):
        """
        Read single power value with timestamp

        Returns:
            tuple: (timestamp, power) where timestamp is relative to monitoring start
                   Returns None if reading fails
        """
        pass

    @abstractmethod
    def close(self):
        """Close connection"""
        pass

    def _get_next_interval(self):
        """Calculate next sampling interval with jitter"""
        if self.sampling_jitter == 0.0:
            return self.sampling_interval

        # Apply random jitter: interval * (1 ± jitter * random)
        jitter_range = self.sampling_jitter
        random_factor = random.uniform(-jitter_range, jitter_range)
        jittered_interval = self.sampling_interval * (1.0 + random_factor)

        # Ensure minimum interval (don't go below 10% of base interval)
        min_interval = self.sampling_interval * 0.1
        return max(min_interval, jittered_interval)

    def monitor_thread(self):
        """Monitoring thread with optional random sampling"""
        next_sample_time = time.perf_counter()

        while self.monitoring:
            current_time = time.perf_counter()

            # Only sample if it's time
            if current_time >= next_sample_time:
                try:
                    result = self.read_power()
                    if result is not None:
                        timestamp, power = result
                        self.sample_queue.put((timestamp, power), block=False)
                except queue.Full:
                    pass  # Buffer overflow, skip sample
                except Exception as e:
                    print(f"Monitoring error: {e}")

                # Schedule next sample with jitter
                next_sample_time += self._get_next_interval()

                # If we're falling behind, reset to catch up
                if next_sample_time < current_time:
                    next_sample_time = current_time + self._get_next_interval()
            else:
                # Sleep for a short time to avoid busy waiting
                time.sleep(0.001)  # 0.1ms

    def start(self):
        """Start monitoring"""
        self.monitoring = True
        self.samples = []
        self.start_time = time.perf_counter()
        self.thread = threading.Thread(target=self.monitor_thread, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop monitoring"""
        self.monitoring = False
        if self.thread:
            self.thread.join(timeout=1.0)

        # Collect all samples from queue
        while not self.sample_queue.empty():
            try:
                self.samples.append(self.sample_queue.get_nowait())
            except queue.Empty:
                break

        return np.array(self.samples) if self.samples else np.array([]).reshape(0, 2)

    def get_statistics(self, samples=None):
        """Calculate statistics"""
        if samples is None:
            samples = np.array(self.samples) if self.samples else np.array([]).reshape(0, 2)

        if len(samples) == 0:
            return {}

        powers = samples[:, 1]
        mean_power = np.mean(powers)
        std_power = np.std(powers)

        return {
            'mean': mean_power,
            'std': std_power,
            'min': np.min(powers),
            'max': np.max(powers),
            'cv': std_power / mean_power if mean_power > 0 else 0,
            'samples': len(powers),
            'duration': samples[-1, 0] - samples[0, 0] if len(samples) > 1 else 0
        }
