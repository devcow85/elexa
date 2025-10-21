"""
Power Signal Correction and Calibration

Corrects slow/smoothed power measurements (e.g., pynvml)
to match fast/accurate measurements (e.g., PMD2)

Primary approach: Statistical phase-aware calibration
"""

import numpy as np


class StatisticalPowerCorrector:
    """
    Statistical power corrector using phase-aware calibration

    Learns correction factors from reference measurements (PMD2)
    and applies them to smooth measurements (pynvml)

    Approach: Linear correction per phase
        corrected_power = scale * measured_power + offset
    """

    def __init__(self):
        self.calibration_model = {}
        self.is_calibrated = False

    def calibrate(self, reference_trace, measured_trace, phase_regions):
        """
        Calibrate correction model using reference data

        Args:
            reference_trace: (timestamps, powers) from PMD2
            measured_trace: (timestamps, powers) from pynvml
            phase_regions: List of (start, end, phase_name) tuples

        Returns:
            calibration_model: Dict mapping phase_name to correction params
        """
        ref_times, ref_powers = reference_trace
        meas_times, meas_powers = measured_trace

        # For each phase, compute correction factor
        phase_corrections = {}

        for start, end, phase_name in phase_regions:
            # Extract samples in this phase
            ref_mask = (ref_times >= start) & (ref_times <= end)
            meas_mask = (meas_times >= start) & (meas_times <= end)

            ref_phase_powers = ref_powers[ref_mask]
            meas_phase_powers = meas_powers[meas_mask]

            if len(ref_phase_powers) > 0 and len(meas_phase_powers) > 0:
                # Compute statistics
                ref_mean = np.mean(ref_phase_powers)
                ref_std = np.std(ref_phase_powers)
                meas_mean = np.mean(meas_phase_powers)
                meas_std = np.std(meas_phase_powers)

                # Linear correction: corrected = scale * measured + offset
                # Goal: match mean (primary) and preserve relative variations

                if meas_std > 0:
                    scale = ref_std / meas_std  # Match variance
                else:
                    scale = 1.0

                offset = ref_mean - scale * meas_mean  # Match mean

                phase_corrections[phase_name] = {
                    'scale': scale,
                    'offset': offset,
                    'ref_mean': ref_mean,
                    'ref_std': ref_std,
                    'meas_mean': meas_mean,
                    'meas_std': meas_std,
                    'n_samples_ref': len(ref_phase_powers),
                    'n_samples_meas': len(meas_phase_powers)
                }

        # Also compute global correction for unknown phases
        if len(ref_powers) > 0 and len(meas_powers) > 0:
            ref_mean_global = np.mean(ref_powers)
            ref_std_global = np.std(ref_powers)
            meas_mean_global = np.mean(meas_powers)
            meas_std_global = np.std(meas_powers)

            if meas_std_global > 0:
                scale_global = ref_std_global / meas_std_global
            else:
                scale_global = 1.0

            offset_global = ref_mean_global - scale_global * meas_mean_global

            phase_corrections['__global__'] = {
                'scale': scale_global,
                'offset': offset_global,
                'ref_mean': ref_mean_global,
                'ref_std': ref_std_global,
                'meas_mean': meas_mean_global,
                'meas_std': meas_std_global
            }

        self.calibration_model = phase_corrections
        self.is_calibrated = True

        return phase_corrections

    def apply_correction(self, measured_trace, phase_regions=None):
        """
        Apply calibrated correction to measurements

        Args:
            measured_trace: (timestamps, powers) to correct
            phase_regions: Optional list of (start, end, phase_name)
                          If None, uses global correction

        Returns:
            corrected_powers: Corrected power values
        """
        if not self.is_calibrated:
            raise ValueError("Corrector not calibrated. Call calibrate() first.")

        times, powers = measured_trace
        corrected = np.zeros_like(powers)

        if phase_regions is None:
            # Use global correction
            if '__global__' in self.calibration_model:
                params = self.calibration_model['__global__']
                corrected = params['scale'] * powers + params['offset']
            else:
                corrected = powers.copy()
        else:
            # Apply phase-specific corrections
            # Start with global correction as default
            if '__global__' in self.calibration_model:
                params = self.calibration_model['__global__']
                corrected = params['scale'] * powers + params['offset']
            else:
                corrected = powers.copy()

            # Override with phase-specific corrections
            for start, end, phase_name in phase_regions:
                if phase_name in self.calibration_model:
                    mask = (times >= start) & (times <= end)
                    params = self.calibration_model[phase_name]
                    corrected[mask] = params['scale'] * powers[mask] + params['offset']

        return corrected

    def get_calibration_summary(self):
        """Get human-readable calibration summary"""
        if not self.is_calibrated:
            return "Not calibrated"

        summary = []
        summary.append("Statistical Power Correction Calibration")
        summary.append("=" * 60)

        for phase_name, params in self.calibration_model.items():
            if phase_name == '__global__':
                summary.append("\nGlobal (fallback):")
            else:
                summary.append(f"\n{phase_name.capitalize()}:")

            summary.append(f"  Reference:  {params['ref_mean']:.1f} ± {params['ref_std']:.1f} W")
            summary.append(f"  Measured:   {params['meas_mean']:.1f} ± {params['meas_std']:.1f} W")
            summary.append(f"  Correction: P_corrected = {params['scale']:.3f} × P_measured + {params['offset']:.1f}")

            if 'n_samples_ref' in params:
                summary.append(f"  Samples:    {params['n_samples_ref']} (ref), {params['n_samples_meas']} (meas)")

        return "\n".join(summary)


# Convenience function
def apply_statistical_correction(reference_trace, measured_trace, phase_regions, apply_to_trace=None):
    """
    Calibrate and apply statistical correction

    Args:
        reference_trace: (timestamps, powers) from PMD2
        measured_trace: (timestamps, powers) from pynvml (for calibration)
        phase_regions: List of (start, end, phase_name)
        apply_to_trace: Optional (timestamps, powers) to correct (if None, uses measured_trace)

    Returns:
        corrected_powers: Corrected power values
        corrector: Calibrated corrector object
    """
    corrector = StatisticalPowerCorrector()
    corrector.calibrate(reference_trace, measured_trace, phase_regions)

    if apply_to_trace is None:
        apply_to_trace = measured_trace

    corrected = corrector.apply_correction(apply_to_trace, phase_regions)

    return corrected, corrector
