"""
Power profiling tools
"""

import time
import json
from typing import List, Dict, Any

from .base import PowerMonitor


class PowerProfiler:
    """Context manager for power profiling"""

    def __init__(self, monitors, name="profile"):
        """Initialize power profiler"""
        self.monitors = monitors if isinstance(monitors, list) else [monitors]
        self.name = name
        self._samples = {}
        self._start_time = None
        self._end_time = None

    def __enter__(self):
        """Start profiling"""
        for monitor in self.monitors:
            monitor.connect()

        self._start_time = time.perf_counter()
        for monitor in self.monitors:
            monitor.start()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop profiling"""
        self._end_time = time.perf_counter()

        for i, monitor in enumerate(self.monitors):
            samples = monitor.stop()
            monitor_name = f"{monitor.__class__.__name__}_{i}"
            self._samples[monitor_name] = samples

        for monitor in self.monitors:
            monitor.close()

        return False

    def results(self) -> Dict[str, Any]:
        """Get profiling results"""
        if not self._samples:
            return {}

        total_duration = self._end_time - self._start_time
        results = {
            "name": self.name,
            "duration": total_duration,
            "monitors": {}
        }

        for monitor_name, samples in self._samples.items():
            monitor = None
            for m in self.monitors:
                if m.__class__.__name__ in monitor_name:
                    monitor = m
                    break

            stats = monitor.get_statistics(samples) if monitor else {}
            results["monitors"][monitor_name] = {
                "samples": len(samples),
                "stats": stats
            }

        return results

    def summary(self) -> str:
        """Get readable summary"""
        results = self.results()
        lines = [
            "=" * 60,
            f"Profile: {results['name']}",
            f"Duration: {results['duration']:.3f}s",
            ""
        ]

        for monitor_name, data in results.get("monitors", {}).items():
            lines.append(f"{monitor_name}:")
            stats = data.get("stats", {})
            if stats:
                lines.append(f"  Mean: {stats.get('mean', 0):.2f}W")
                lines.append(f"  Std: {stats.get('std', 0):.2f}W")
                lines.append(f"  Min/Max: {stats.get('min', 0):.2f}/{stats.get('max', 0):.2f}W")
                lines.append(f"  Samples: {data.get('samples', 0)}")
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)

    def export(self, filepath: str):
        """Export results to JSON"""
        results = self.results()

        # Convert numpy types to native Python types
        for monitor_name, data in results.get("monitors", {}).items():
            stats = data.get("stats", {})
            for key, value in stats.items():
                if hasattr(value, 'item'):
                    stats[key] = value.item()

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)


def power_profiler(monitors, name="profile"):
    """
    Convenience function to create PowerProfiler

    Usage:
        with power_profiler(nvidia_monitor) as profiler:
            # your code
            pass
        print(profiler.summary())
    """
    return PowerProfiler(monitors, name)
