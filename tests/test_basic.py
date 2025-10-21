"""
Simple unit tests for forge power monitoring
"""

import pytest
import numpy as np
from forge import PowerMonitor, PMD2PowerMonitor, NvidiaPowerMonitor


class SimplePowerMonitor(PowerMonitor):
    """Simple test implementation"""

    def __init__(self):
        super().__init__(sampling_interval=0.01)
        self.power = 100.0

    def connect(self):
        pass

    def read_power(self):
        import time
        timestamp = time.perf_counter() - self.start_time if self.start_time else 0
        return (timestamp, self.power)

    def close(self):
        pass


def test_monitor_init():
    """Test monitor initialization"""
    monitor = SimplePowerMonitor()
    assert monitor.sampling_interval == 0.01
    assert monitor.monitoring is False


def test_monitor_read_power():
    """Test reading power"""
    monitor = SimplePowerMonitor()
    monitor.start_time = 0
    result = monitor.read_power()
    assert result is not None
    assert len(result) == 2
    timestamp, power = result
    assert power == 100.0


def test_pmd2_channel_parsing():
    """Test PMD2 channel parsing"""
    monitor = PMD2PowerMonitor(channels='PCIE1')
    assert monitor.channels == [7]

    monitor = PMD2PowerMonitor(channels='PCIE1,PCIE2')
    assert monitor.channels == [7, 8]


def test_pmd2_invalid_channel():
    """Test invalid channel raises error"""
    with pytest.raises(ValueError):
        PMD2PowerMonitor(channels='INVALID')


def test_nvidia_init():
    """Test NVIDIA monitor initialization"""
    monitor = NvidiaPowerMonitor(gpu_index=0)
    assert monitor.gpu_index == 0
    assert monitor.handle is None


def test_statistics_empty():
    """Test statistics with no samples"""
    monitor = SimplePowerMonitor()
    stats = monitor.get_statistics()
    assert stats == {}


def test_statistics_with_data():
    """Test statistics calculation"""
    monitor = SimplePowerMonitor()
    samples = np.array([[0.0, 100.0], [0.1, 150.0], [0.2, 125.0]])

    stats = monitor.get_statistics(samples)
    assert stats['samples'] == 3
    assert stats['mean'] == 125.0
    assert stats['min'] == 100.0
    assert stats['max'] == 150.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
