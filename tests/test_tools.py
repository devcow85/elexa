"""
Test for power profiling tools
"""

import pytest
import time
import json
import os
from forge import PowerProfiler, power_profiler
from forge.base import PowerMonitor


class MockMonitor(PowerMonitor):
    """Mock monitor for testing"""

    def __init__(self, power_value=100.0):
        super().__init__(sampling_interval=0.01)
        self.power_value = power_value
        self.connected = False

    def connect(self):
        self.connected = True

    def read_power(self):
        timestamp = time.perf_counter() - self.start_time if self.start_time else 0
        return (timestamp, self.power_value)

    def close(self):
        self.connected = False


def test_profiler_single_monitor():
    """Test PowerProfiler with single monitor"""
    monitor = MockMonitor(power_value=150.0)

    with PowerProfiler(monitor, name="test") as profiler:
        time.sleep(0.1)

    results = profiler.results()
    assert results['name'] == "test"
    assert results['duration'] > 0
    assert len(results['monitors']) == 1


def test_profiler_multiple_monitors():
    """Test PowerProfiler with multiple monitors"""
    monitor1 = MockMonitor(power_value=100.0)
    monitor2 = MockMonitor(power_value=200.0)

    with PowerProfiler([monitor1, monitor2], name="dual") as profiler:
        time.sleep(0.1)

    results = profiler.results()
    assert len(results['monitors']) == 2


def test_profiler_results():
    """Test profiler results structure"""
    monitor = MockMonitor(power_value=125.0)

    with PowerProfiler(monitor) as profiler:
        time.sleep(0.05)

    results = profiler.results()

    # Check structure
    assert 'name' in results
    assert 'duration' in results
    assert 'monitors' in results

    # Check monitor data
    monitor_data = list(results['monitors'].values())[0]
    assert 'samples' in monitor_data
    assert 'stats' in monitor_data

    stats = monitor_data['stats']
    assert 'mean' in stats
    assert 'std' in stats
    assert 'min' in stats
    assert 'max' in stats


def test_profiler_summary():
    """Test profiler summary output"""
    monitor = MockMonitor(power_value=150.0)

    with PowerProfiler(monitor, name="summary_test") as profiler:
        time.sleep(0.05)

    summary = profiler.summary()

    assert isinstance(summary, str)
    assert "summary_test" in summary
    assert "Mean:" in summary
    assert "Std:" in summary


def test_profiler_export():
    """Test profiler export to JSON"""
    monitor = MockMonitor(power_value=180.0)
    filepath = "/tmp/test_profile.json"

    with PowerProfiler(monitor, name="export_test") as profiler:
        time.sleep(0.05)

    profiler.export(filepath)

    # Check file exists
    assert os.path.exists(filepath)

    # Check content
    with open(filepath, 'r') as f:
        data = json.load(f)

    assert data['name'] == "export_test"
    assert 'duration' in data
    assert 'monitors' in data

    # Cleanup
    os.remove(filepath)


def test_power_profiler_function():
    """Test power_profiler convenience function"""
    monitor = MockMonitor(power_value=120.0)

    with power_profiler(monitor, name="func_test") as profiler:
        time.sleep(0.05)

    results = profiler.results()
    assert results['name'] == "func_test"


def test_profiler_auto_connect_close():
    """Test automatic connect and close"""
    monitor = MockMonitor(power_value=100.0)

    assert monitor.connected is False

    with PowerProfiler(monitor):
        pass

    assert monitor.connected is False


def test_profiler_statistics():
    """Test statistics calculation"""
    monitor = MockMonitor(power_value=100.0)

    with PowerProfiler(monitor) as profiler:
        # Change power during profiling
        time.sleep(0.02)
        monitor.power_value = 150.0
        time.sleep(0.02)
        monitor.power_value = 125.0
        time.sleep(0.02)

    results = profiler.results()
    stats = list(results['monitors'].values())[0]['stats']

    assert stats['samples'] > 0
    assert stats['min'] > 0
    assert stats['max'] > 0
    assert stats['mean'] > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
