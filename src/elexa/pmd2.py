"""
ElmorLabs PMD2 Power Monitor Implementation
"""

import serial
import serial.tools.list_ports
import time
from ctypes import Structure, c_int16, c_int32, c_uint16, c_uint8, sizeof
from enum import IntEnum

from .base import PowerMonitor


# ============================================================
# PMD2 Hardware Interface
# ============================================================

SENSOR_POWER_NUM = 10


class PowerSensor(Structure):
    _pack_ = 1
    _fields_ = [
        ('Voltage', c_int16),
        ('Current', c_int32),
        ('Power', c_int32)
    ]


class SensorStruct(Structure):
    _pack_ = 1
    _fields_ = [
        ('Vdd', c_uint16),
        ('Tchip', c_int16),
        ('PowerReadings', PowerSensor * SENSOR_POWER_NUM),
        ('EpsPower', c_uint16),
        ('PciePower', c_uint16),
        ('MbPower', c_uint16),
        ('TotalPower', c_uint16),
        ('Ocp', c_uint8 * SENSOR_POWER_NUM)
    ]


class UART_CMD(IntEnum):
    CMD_READ_SENSOR_VALUES = 4
    CMD_NOP = 0xFF

    def toByte(self):
        return self.value.to_bytes(1, byteorder='little')


# ============================================================
# PMD2 Power Monitor Implementation
# ============================================================

class PMD2PowerMonitor(PowerMonitor):
    """ElmorLabs PMD2 power monitor"""

    # Channel mapping
    CHANNEL_MAP = {
        'PCIE1': 7,
        'PCIE2': 8,
        'PCIE3': 9,
        'HPWR1': 4,
        'HPWR2': 5,
        'EPS1': 5,
        'EPS2': 6,
        'ATX24_12V': 0
    }

    def __init__(self, channels='PCIE1', sampling_interval=0.005, sampling_jitter=0.0):
        super().__init__(sampling_interval, sampling_jitter)
        self.channels = self._parse_channels(channels)
        self.channel_names = channels
        self.ser = None

    def _parse_channels(self, channel_str):
        """Parse channel string"""
        if isinstance(channel_str, list):
            return channel_str

        import re
        channel_str = channel_str.strip('()')
        channels = re.split(r'[,+\s]+', channel_str.strip())

        indices = []
        for ch in channels:
            ch = ch.strip().upper()
            if ch in self.CHANNEL_MAP:
                indices.append(self.CHANNEL_MAP[ch])
            else:
                raise ValueError(f"Unknown channel: {ch}")

        return indices

    def _find_pmd2_port(self):
        """Find PMD2 device port"""
        PMD2_USB_ID = 'USB VID:PID=0483:5740'
        ports = [
            port for port, _, hwid in serial.tools.list_ports.comports()
            if hwid.startswith(PMD2_USB_ID)
        ]
        if not ports:
            raise Exception("PMD2 device not found. Please check USB connection.")
        return ports[0]

    def connect(self):
        """Connect to PMD2 device"""
        # Skip if already connected
        if self.ser and self.ser.is_open:
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            return

        port = self._find_pmd2_port()

        self.ser = serial.Serial(
            port,
            baudrate=115200,
            timeout=0.1,  # Reduced timeout for faster response
            rtscts=False,
            dsrdtr=False
        )
        time.sleep(0.2)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        print(f"✓ PMD2 connected on {port}")
        print(f"  Channels: {self.channel_names} -> indices {self.channels}")
        print(f"  Sampling: {self.sampling_interval*1000:.1f}ms ({1/self.sampling_interval:.0f}Hz)")

    def read_power(self):
        """Read power with timestamp (W)"""
        if not self.ser or not self.ser.is_open:
            return None

        timestamp = time.perf_counter() - self.start_time if self.start_time else 0

        try:
            self.ser.write(UART_CMD.CMD_READ_SENSOR_VALUES.toByte())
            buffer = self.ser.read(sizeof(SensorStruct))

            if len(buffer) == sizeof(SensorStruct):
                sensor = SensorStruct.from_buffer_copy(buffer)
                # Sum power from selected channels and convert mW to W
                power_mw = sum(sensor.PowerReadings[ch].Power for ch in self.channels)
                return (timestamp, power_mw / 1000.0)
            return None
        except Exception:
            return None

    def close(self):
        """Close connection"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("✓ PMD2 disconnected")
