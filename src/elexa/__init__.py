"""
Elexa - High-Precision Power Measurement Framework
"""

from .base import PowerMonitor
from .pmd2 import PMD2PowerMonitor
from .nvidia import NvidiaPowerMonitor
from .tools import PowerProfiler, power_profiler
from .correction import StatisticalPowerCorrector, apply_statistical_correction

__all__ = [
    'PowerMonitor',
    'PMD2PowerMonitor',
    'NvidiaPowerMonitor',
    'PowerProfiler',
    'power_profiler',
    'StatisticalPowerCorrector',
    'apply_statistical_correction',
]

__version__ = '0.1.0'
