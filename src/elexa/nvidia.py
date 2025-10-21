"""
NVIDIA GPU Power Monitor Implementation (pynvml)
"""

import pynvml
import time

from .base import PowerMonitor


class NvidiaPowerMonitor(PowerMonitor):
    """NVIDIA GPU power monitor (based on pynvml)"""

    def __init__(self, gpu_index=0, sampling_interval=0.005, sampling_jitter=0.0):
        super().__init__(sampling_interval, sampling_jitter)
        self.gpu_index = gpu_index
        self.handle = None
        self.gpu_name = None
        self.power_limit = None
        self.power_management_mode = None

    def _get_gpu_info_from_pynvml(self):
        """Get GPU information from pynvml"""
        try:
            # Get power limit
            self.power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0  # mW to W
        except Exception:
            self.power_limit = None

        try:
            # Get power management mode
            self.power_management_mode = pynvml.nvmlDeviceGetPowerManagementMode(self.handle)
        except Exception:
            self.power_management_mode = None

    def connect(self):
        """Connect to GPU and initialize"""
        # Skip if already connected
        if self.handle is not None:
            return

        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        self.gpu_name = pynvml.nvmlDeviceGetName(self.handle)

        # Get GPU info from pynvml
        self._get_gpu_info_from_pynvml()

        self._print_connection_info()

    def _print_connection_info(self):
        """Print GPU connection information"""
        print(f"✓ NVIDIA GPU connected")
        print(f"  GPU{self.gpu_index}: {self.gpu_name}")

        # Print pynvml-acquired information
        if self.power_limit is not None:
            print(f"  Power Limit: {self.power_limit:.1f}W")
        if self.power_management_mode is not None:
            mode_str = "Enabled" if self.power_management_mode else "Disabled"
            print(f"  Power Management: {mode_str}")

        # Print sampling configuration
        print(f"  Sampling: {self.sampling_interval*1000:.1f}ms ({1/self.sampling_interval:.0f}Hz)")

    def read_power(self):
        """Read power with timestamp (W)"""
        timestamp = time.perf_counter() - self.start_time if self.start_time else 0

        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            return (timestamp, power_mw / 1000.0)
        except Exception:
            return None

    def close(self):
        """Close connection"""
        try:
            pynvml.nvmlShutdown()
            print("✓ NVIDIA GPU disconnected")
        except:
            pass

    def get_instant_power(self):
        """Read instant power (when new API is supported)"""
        try:
            # Try new API first (if available)
            power_mw = pynvml.nvmlDeviceGetInstantPowerUsage(self.handle)
            return power_mw / 1000.0
        except AttributeError:
            # Fall back to standard API
            return self.read_power()

    def get_average_power(self):
        """Read average power (when new API is supported)"""
        try:
            # Try average power API (if available)
            power_mw = pynvml.nvmlDeviceGetAveragePowerUsage(self.handle)
            return power_mw / 1000.0
        except AttributeError:
            # Fall back to standard API
            return self.read_power()
