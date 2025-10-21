import pandas as pd
import matplotlib.pyplot as plt
import glob
import re
from pathlib import Path

# 파일 패턴에 맞는 모든 CSV 파일 찾기
file_pattern = "examples/llm_power_profile_sl*_mnt*.csv"
csv_files = glob.glob(file_pattern)

# 데이터를 저장할 리스트
all_data = []

# 각 파일에서 데이터 읽기
for file_path in csv_files:
    # 파일명에서 sl과 mnt 값 추출
    filename = Path(file_path).name
    match = re.search(r'sl(\d+)_mnt(\d+)', filename)

    if match:
        sl = int(match.group(1))
        mnt = int(match.group(2))

        # CSV 파일 읽기
        df = pd.read_csv(file_path)

        # sl과 mnt 컬럼 추가
        df['sequence_length'] = sl
        df['monitor_tokens'] = mnt

        all_data.append(df)

# 모든 데이터를 하나의 DataFrame으로 합치기
combined_df = pd.concat(all_data, ignore_index=True)

# 합쳐진 데이터를 CSV로 저장
output_file = "examples/llm_power_profile_combined.csv"
combined_df.to_csv(output_file, index=False)
print(f"Combined data saved to {output_file}")

# 그래프 그리기
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 12))

# 고유한 prefill_tokens 값들
prefill_tokens_list = sorted(combined_df['prefill_tokens'].unique())

# 사용할 monitor (nvidia와 pmd2)
monitors = ['nvidiapowermonitor_0', 'pmd2powermonitor_1']
monitor_labels = {'nvidiapowermonitor_0': 'NVIDIA', 'pmd2powermonitor_1': 'PMD2'}

# 색상 및 마커 설정
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
markers = ['o', 's', '^', 'D']

# 1. 좌측 그래프: decode_tokens vs e2e_latency_avg_ms (Bar Chart)
import numpy as np
decode_tokens_list = sorted(combined_df['decode_tokens'].unique())
x = np.arange(len(decode_tokens_list))
width = 0.35

# Prefill별 색상
prefill_colors_bar = {512: '#3498db', 1024: '#e67e22'}
prefill_patterns_bar = {512: '', 1024: '///'}

for idx, prefill in enumerate(prefill_tokens_list):
    prefill_data = combined_df[combined_df['prefill_tokens'] == prefill].copy()
    prefill_data = prefill_data.sort_values('decode_tokens')

    offset = width * (idx - 0.5)

    ax1.bar(x + offset,
            prefill_data['e2e_latency_avg_ms'],
            width,
            label=f'Prefill={prefill}',
            color=prefill_colors_bar[prefill],
            alpha=0.7,
            edgecolor='black',
            linewidth=1.5,
            hatch=prefill_patterns_bar[prefill])

ax1.set_xlabel('Max New Tokens', fontsize=12)
ax1.set_ylabel('E2E Latency (ms)', fontsize=12)
ax1.set_title('Average E2E Latency', fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(decode_tokens_list)
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3, axis='y')

# 2. 우측: Boxplot style - Power 비교 (mean±std box, prefill power as whisker)
from matplotlib.patches import Rectangle
import numpy as np

decode_tokens_list = sorted(combined_df['decode_tokens'].unique())
monitors = ['nvidiapowermonitor_0', 'pmd2powermonitor_1']
monitor_labels = {'nvidiapowermonitor_0': 'NVIDIA', 'pmd2powermonitor_1': 'PMD2'}
monitor_colors = {'nvidiapowermonitor_0': '#3498db', 'pmd2powermonitor_1': '#e67e22'}

x_positions = []
box_width = 0.3
x_base = np.arange(len(decode_tokens_list)) * 2

position_counter = 0

# Prefill 패턴 설정
prefill_patterns = {512: '', 1024: '///'}  # 512=무늬없음, 1024=사선

for decode_idx, decode_tokens in enumerate(decode_tokens_list):
    for prefill_idx, prefill in enumerate(prefill_tokens_list):
        for monitor_idx, monitor in enumerate(monitors):
            # 데이터 추출
            data_row = combined_df[(combined_df['decode_tokens'] == decode_tokens) &
                                   (combined_df['prefill_tokens'] == prefill)]

            if len(data_row) == 0:
                continue

            data_row = data_row.iloc[0]

            mean_power = data_row[f'{monitor}_power_avg_w']
            std_power = data_row[f'{monitor}_power_std_w']
            median_power = data_row[f'{monitor}_power_median_w']
            prefill_power = data_row[f'{monitor}_prefill_power_w']

            # x 위치 계산
            x_offset = (prefill_idx * 2 + monitor_idx) * box_width
            x_center = x_base[decode_idx] + x_offset - 0.3

            # Box 그리기 (mean ± std)
            box_bottom = mean_power - std_power
            box_height = 2 * std_power

            rect = Rectangle((x_center - box_width/2, box_bottom),
                            box_width, box_height,
                            facecolor=monitor_colors[monitor],
                            alpha=0.7,
                            edgecolor='black',
                            linewidth=1.5,
                            hatch=prefill_patterns[prefill])
            ax2.add_patch(rect)

            # Median line (중간선)
            ax2.plot([x_center - box_width/2, x_center + box_width/2],
                    [median_power, median_power],
                    color='red',
                    linewidth=2,
                    zorder=5)

            # Mean marker (점)
            ax2.plot(x_center, mean_power,
                    marker='o',
                    color='white',
                    markersize=6,
                    markeredgecolor='black',
                    markeredgewidth=1.5,
                    zorder=6)

            # Whisker to prefill power
            whisker_top = max(prefill_power, mean_power + std_power)
            whisker_bottom = min(mean_power - std_power, prefill_power)

            # Vertical whisker line
            ax2.plot([x_center, x_center],
                    [whisker_bottom, whisker_top],
                    color='black',
                    linewidth=1.5,
                    linestyle='--',
                    alpha=0.7)

            # Prefill power marker (별)
            ax2.plot(x_center, prefill_power,
                    marker='*',
                    color='red',
                    markersize=10,
                    markeredgecolor='black',
                    markeredgewidth=0.5,
                    zorder=7)

# X축 레이블 설정
x_label_positions = x_base
ax2.set_xticks(x_label_positions)
ax2.set_xticklabels([f'{dt}' for dt in decode_tokens_list])
ax2.set_xlabel('Max New Tokens', fontsize=12)
ax2.set_ylabel('Power (W)', fontsize=12)
ax2.set_title('Power Distribution', fontsize=12)

# 범례 생성
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
legend_elements = []

# Prefill 패턴 (무늬로 구분)
for prefill in prefill_tokens_list:
    legend_elements.append(Patch(facecolor='gray',
                                 edgecolor='black',
                                 hatch=prefill_patterns[prefill],
                                 label=f'Prefill={prefill}'))

# Monitor 색상
for monitor in monitors:
    legend_elements.append(Patch(facecolor=monitor_colors[monitor],
                                edgecolor='black',
                                label=f'{monitor_labels[monitor]}'))

# 통계 마커들
legend_elements.append(Line2D([0], [0], color='red', linewidth=2,
                             label='Median'))
legend_elements.append(Line2D([0], [0], marker='o', color='w',
                             markerfacecolor='white', markersize=6,
                             markeredgecolor='black', markeredgewidth=1.5,
                             label='Mean'))
legend_elements.append(Line2D([0], [0], marker='*', color='w',
                             markerfacecolor='red', markersize=10,
                             label='Prefill Peak', markeredgecolor='black'))

ax2.legend(handles=legend_elements, loc='upper left', fontsize=9, ncol=2)
ax2.grid(True, alpha=0.3, axis='y')

# 레이아웃 조정 및 저장
plt.tight_layout()
output_plot = "examples/llm_power_profile_plot.png"
plt.savefig(output_plot, dpi=300, bbox_inches='tight')
print(f"Plot saved to {output_plot}")

# 화면에 표시
plt.show()

# 데이터 요약 출력
print("\n=== Data Summary ===")
print(f"Total records: {len(combined_df)}")
print(f"Prefill tokens: {prefill_tokens_list}")
print(f"Decode tokens: {sorted(combined_df['decode_tokens'].unique())}")
print("\nCombined DataFrame shape:", combined_df.shape)
print("\n=== Detailed Data ===")
print(combined_df[['prefill_tokens', 'decode_tokens', 'e2e_latency_avg_ms',
                   'nvidiapowermonitor_0_power_avg_w', 'nvidiapowermonitor_0_power_median_w',
                   'nvidiapowermonitor_0_prefill_power_w',
                   'pmd2powermonitor_1_power_avg_w', 'pmd2powermonitor_1_power_median_w',
                   'pmd2powermonitor_1_prefill_power_w']].to_string(index=False))
