"""
Simple LLM Power Profiler for 1B Models
Measures power during text generation with precise token control
"""

import torch
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from elexa import NvidiaPowerMonitor, PMD2PowerMonitor, PowerProfiler

class LLMEngine:
    """Simple power profiler"""

    def __init__(self, model_name="meta-llama/Llama-3.2-1B", device = 'cuda'):
        self.model_name = model_name
        self.device = device

        self.model = None
        self.tokenizer = None
        
        self.load_model()

    def load_model(self):
        """Load model to GPU"""
        print(f"\nLoading {self.model_name}...")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
        ).to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

        print(f"✓ Model loaded")
        print(f"  Type: {self.model.config.model_type}")
        print(f"  Layers: {self.model.config.num_hidden_layers}")
        print(f"  Hidden size: {self.model.config.hidden_size}")

    def warmup(self, iter = 3):
        """Warm up GPU for stable measurements"""
        print("\nWarming up GPU...")
        for _ in range(iter):
            self.generate(seq_len=512, max_new_tokens=50)
        torch.cuda.empty_cache()
        print("✓ Warmup complete")

    def generate(self, seq_len=1024, max_new_tokens=1024, record_steps=False):
        """Generate text with precise token count control"""
        # Generate random token IDs (excluding special tokens)
        vocab_size = self.model.config.vocab_size

        input_ids = torch.randint(
            low=0,
            high=vocab_size - 100,  # Avoid special tokens at end
            size=(1, seq_len),
            dtype=torch.long,
            device=self.device
        )

        step_timestamps = []
        step_counter = [0]  # Use list to allow mutation in nested function

        if record_steps:
            # Wrap model.forward to track each step
            original_forward = self.model.forward
            start_time = time.time()

            def wrapped_forward(*args, **kwargs):
                result = original_forward(*args, **kwargs)
                torch.cuda.synchronize()
                timestamp = time.time() - start_time

                step_timestamps.append((step_counter[0], timestamp))
                step_counter[0] += 1
                return result

            self.model.forward = wrapped_forward

        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,  # Force exact token count
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=None,  # Disable early stopping
                use_cache=True
            )

        if record_steps:
            # Restore original forward
            self.model.forward = original_forward

        torch.cuda.synchronize()

        if record_steps:
            return output, step_timestamps
        return output, None

def run_benchmark(engine, mon_nvml, mon_pmd2, sl, mnt, iter, csv_filename):
    """Run benchmark for a specific configuration"""
    print(f"\n{'='*60}")
    print(f"Running benchmark: prefill={sl}, decode={mnt}, iterations={iter}")
    print(f"{'='*60}")

    all_step_timestamps = []  # Collect all iterations
    iteration_latencies = []  # Track E2E latency for each iteration

    with PowerProfiler([mon_nvml,mon_pmd2], name="LLM") as profiler:
        profiler_start = time.time()
        for i in range(iter):
            start_time = time.time()
            _, step_timestamps = engine.generate(seq_len = sl, max_new_tokens = mnt, record_steps = True)
            end_time = time.time()

            e2e_latency = end_time - start_time
            iteration_latencies.append(e2e_latency)

            # Adjust timestamps to profiler's timeline
            iter_offset = start_time - profiler_start
            adjusted_timestamps = []
            for step_num, timestamp in step_timestamps:
                adjusted_timestamps.append((step_num, timestamp + iter_offset))
            all_step_timestamps.extend(adjusted_timestamps)

            if (i + 1) % 10 == 0 or i == 0:
                print(f"  iter[{i+1}/{iter}], elapsed_time : {e2e_latency:.4f} sec")
    
    print("\n" + "="*60)
    print("Power Statistics Summary")
    print("="*60)

    # Calculate prefill/decode ratio and latencies from step timestamps
    prefill_count = 0
    decode_count = 0
    prefill_latencies = []
    decode_latencies = []

    if all_step_timestamps is not None and len(all_step_timestamps) > 0:
        prev_time = 0
        for step_num, timestamp in all_step_timestamps:
            latency = timestamp - prev_time
            if step_num == 0:
                prefill_count += 1
                prefill_latencies.append(latency)
            else:
                decode_count += 1
                decode_latencies.append(latency)
            prev_time = timestamp

    total_steps = prefill_count + decode_count
    prefill_ratio = prefill_count / total_steps if total_steps > 0 else 0

    print(f"\nPrefill/Decode Ratio: {prefill_ratio:.4f} (Prefill: {prefill_count}, Decode: {decode_count})")

    # Print E2E latency statistics
    print(f"\nE2E Latency Statistics:")
    if len(iteration_latencies) > 0:
        avg_e2e_latency = np.mean(iteration_latencies)
        std_e2e_latency = np.std(iteration_latencies)
        print(f"  Average E2E Latency: {avg_e2e_latency*1000:.2f} ms")
        print(f"  Std Deviation:       {std_e2e_latency*1000:.2f} ms")
        print(f"  Min Latency:         {np.min(iteration_latencies)*1000:.2f} ms")
        print(f"  Max Latency:         {np.max(iteration_latencies)*1000:.2f} ms")

    # Print per-step latency statistics
    print(f"\nPer-Step Latency Statistics:")
    if len(prefill_latencies) > 0:
        print(f"  Prefill Latency:  {np.mean(prefill_latencies)*1000:.2f} ms (avg), {np.std(prefill_latencies)*1000:.2f} ms (std)")
    if len(decode_latencies) > 0:
        print(f"  Decode Latency:   {np.mean(decode_latencies)*1000:.2f} ms (avg), {np.std(decode_latencies)*1000:.2f} ms (std)")

    for monitor_name, samples in profiler._samples.items():
        if samples is not None and len(samples) > 0:
            powers = samples[:, 1]

            # Calculate top percentile average (representing prefill power)
            top_percentile = 1 - prefill_ratio
            top_percentile_threshold = np.percentile(powers, top_percentile * 100)
            top_percentile_powers = powers[powers >= top_percentile_threshold]

            avg_power = np.mean(powers)
            prefill_power = np.mean(top_percentile_powers)

            print(f"\n[{monitor_name}]")
            print(f"  Average Power:       {avg_power:.2f} W")
            print(f"  Std Deviation:       {np.std(powers):.2f} W")
            print(f"  Min Power:           {np.min(powers):.2f} W")
            print(f"  Max Power:           {np.max(powers):.2f} W")
            print(f"  Median Power:        {np.median(powers):.2f} W")
            print(f"  ---")
            print(f"  Top {prefill_ratio*100:.1f}% Avg (≈Prefill): {prefill_power:.2f} W")

            # Calculate energy consumption per inference
            if len(iteration_latencies) > 0:
                energy_per_inference = avg_power * avg_e2e_latency  # Watt * second = Joule
                print(f"  ---")
                print(f"  Energy per Inference: {energy_per_inference:.2f} J ({energy_per_inference/1000:.4f} kJ)")

    print("\n" + "="*60)

    # Collect data for DataFrame
    results_dict = {
        'prefill_tokens': sl,
        'decode_tokens': mnt,
        'iterations': iter,
        'e2e_latency_avg_ms': np.mean(iteration_latencies) * 1000 if len(iteration_latencies) > 0 else 0,
        'e2e_latency_std_ms': np.std(iteration_latencies) * 1000 if len(iteration_latencies) > 0 else 0,
        'e2e_latency_min_ms': np.min(iteration_latencies) * 1000 if len(iteration_latencies) > 0 else 0,
        'e2e_latency_max_ms': np.max(iteration_latencies) * 1000 if len(iteration_latencies) > 0 else 0,
        'prefill_latency_avg_ms': np.mean(prefill_latencies) * 1000 if len(prefill_latencies) > 0 else 0,
        'prefill_latency_std_ms': np.std(prefill_latencies) * 1000 if len(prefill_latencies) > 0 else 0,
        'decode_latency_avg_ms': np.mean(decode_latencies) * 1000 if len(decode_latencies) > 0 else 0,
        'decode_latency_std_ms': np.std(decode_latencies) * 1000 if len(decode_latencies) > 0 else 0,
        'prefill_count': prefill_count,
        'decode_count': decode_count,
        'prefill_ratio': prefill_ratio,
    }

    # Add power statistics for each monitor
    for monitor_name, samples in profiler._samples.items():
        if samples is not None and len(samples) > 0:
            powers = samples[:, 1]

            # Calculate top percentile average (representing prefill power)
            top_percentile = 1 - prefill_ratio
            top_percentile_threshold = np.percentile(powers, top_percentile * 100)
            top_percentile_powers = powers[powers >= top_percentile_threshold]

            avg_power = np.mean(powers)
            prefill_power = np.mean(top_percentile_powers)

            # Calculate energy
            avg_e2e_latency = np.mean(iteration_latencies) if len(iteration_latencies) > 0 else 0
            energy_per_inference = avg_power * avg_e2e_latency

            # Clean monitor name for column
            mon_prefix = monitor_name.lower().replace(' ', '_').replace('-', '_')

            results_dict[f'{mon_prefix}_power_avg_w'] = avg_power
            results_dict[f'{mon_prefix}_power_std_w'] = np.std(powers)
            results_dict[f'{mon_prefix}_power_min_w'] = np.min(powers)
            results_dict[f'{mon_prefix}_power_max_w'] = np.max(powers)
            results_dict[f'{mon_prefix}_power_median_w'] = np.median(powers)
            results_dict[f'{mon_prefix}_prefill_power_w'] = prefill_power
            results_dict[f'{mon_prefix}_prefill_power_percentile'] = top_percentile * 100
            results_dict[f'{mon_prefix}_energy_per_inference_j'] = energy_per_inference

    # Create DataFrame and save to CSV
    df = pd.DataFrame([results_dict])
    df.to_csv(csv_filename, index=False)

    print(f"\n✓ Results saved to: {csv_filename}")

    return results_dict


def main():
    engine = LLMEngine()
    engine.warmup(iter=5)

    mon_nvml = NvidiaPowerMonitor(sampling_jitter=0.0, gpu_index=0, sampling_interval=0.005)
    mon_pmd2 = PMD2PowerMonitor(sampling_jitter=0.0, channels='PCIE1+PCIE2', sampling_interval=0.005)

    # Configuration
    iter = 100
    seq_lens = [512, 1024]
    max_new_tokens_list = [64]

    # Store all results
    all_results = []

    # Run benchmarks for all combinations
    for sl in seq_lens:
        for mnt in max_new_tokens_list:
            csv_filename = f'examples/llm_power_profile_sl{sl}_mnt{mnt}.csv'
            result = run_benchmark(engine, mon_nvml, mon_pmd2, sl, mnt, iter, csv_filename)
            all_results.append(result)

    # Save combined results
    combined_df = pd.DataFrame(all_results)
    combined_csv = 'examples/llm_power_profile_all_results.csv'
    combined_df.to_csv(combined_csv, index=False)

    print(f"\n{'='*60}")
    print(f"All benchmarks completed!")
    print(f"Combined results saved to: {combined_csv}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
