"""Builds Figure.ipynb: simple, functional plots for the manuscript figures
(E6, PRC, E11, E14, E18, E24). Each encounter's plotting code is written out
manually (no shared plot_comparison() function) so tick/xticks handling is
identical and explicit everywhere, matching the E6 figure's style: fixed
3-hour ticks from 00:00 to 24:00, rather than matplotlib's automatic
AutoDateLocator (which picked inconsistent tick spacing per encounter).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Manuscript Figures -- E6, PRC, E11, E14, E18, E24

Simple, functional plots for the manuscript figures in Main.tex. Each
encounter's full plotting code (including tick formatting) is written out
individually below, matching the same style: fixed 3-hour x-ticks from
00:00 to 24:00, and a date label on the bottom axis.

Deliberately unstyled otherwise -- restyle colors/fonts/layout as needed.
"""))

cells.append(nbf.v4.new_code_cell(
"""import sys
sys.path.insert(0, '.')
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import joblib
from sklearn.metrics import precision_recall_curve, average_precision_score

import sharp_lr.features as feat
import sharp_lr.data_quality as dq
import sharp_lr.catalogs as cat
import sharp_lr.load_later_encounters as lle
from sharp_lr.evaluate import merge_positive_windows

QUALITY_COLORS = {1: 'black', 2: 'firebrick', 3: 'darkorange'}

blob = joblib.load('sharp_lr/sharp_model_v1.joblib')
model, feature_columns = blob['model'], blob['feature_columns']
"""))

cells.append(nbf.v4.new_code_cell(
"""def load_and_predict(enc):
    \"\"\"Data-prep helper only (not plotting/style): returns raw df, Huang
    events overlapping the day, merged SHARP events, and the F1-maximizing
    threshold for a later encounter (E9-E24).
    \"\"\"
    date_str = lle.ENCOUNTER_DATES[enc]
    catpath = f'SBs/{enc}_PSP_switchback_event_list_v0.csv'

    raw = lle.load_encounter_day(date_str)
    day_start, day_end = raw['Datetime'].min(), raw['Datetime'].max()

    df = raw.set_index(pd.to_datetime(raw['Datetime']))
    X = feat.build_feature_table(df)

    flat = dq.detect_forward_filled(raw['V_t'])
    fs = feat.infer_fs_hz(df.index)
    win = max(1, int(round(feat.WindowingConfig().win_sec * fs)))
    hop = max(1, int(round(feat.WindowingConfig().hop_sec * fs)))
    win_idx = feat.window_indices(len(df), win, hop)
    flat_frac = dq.window_forward_fill_fraction(flat, win_idx)
    X['valid'] = dq.valid_window_mask(flat_frac, max_flat_frac=0.2)
    clean = X[X['valid']].copy()
    clean['proba'] = model.predict_proba(clean[feature_columns])[:, 1]

    huang_all = cat.load_huang_catalog(catpath, quality_max=3)
    y_huang = cat.label_windows_by_overlap(clean['win_start'], clean['win_end'], huang_all, min_overlap_frac=0.1)

    prec, rec, thr = precision_recall_curve(y_huang, clean['proba'].values)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    tau = float(thr[int(np.nanargmax(f1))])

    yhat = (clean['proba'].values >= tau).astype(int)
    sharp_events = merge_positive_windows(clean['win_start'], clean['win_end'], yhat, clean['proba'].values)

    huang_raw = pd.read_csv(catpath)
    huang_raw['Quality Flag'] = pd.to_numeric(huang_raw['Quality Flag'], errors='coerce')
    huang_raw['LQP Start Time'] = pd.to_datetime(huang_raw['LQP Start Time'], format='%Y-%m-%d/%H:%M:%S', errors='coerce')
    huang_raw['TQP End Time'] = pd.to_datetime(huang_raw['TQP End Time'], format='%Y-%m-%d/%H:%M:%S', errors='coerce')
    huang_raw = huang_raw.dropna(subset=['LQP Start Time', 'TQP End Time'])
    huang_day = huang_raw[(huang_raw['TQP End Time'] >= day_start) & (huang_raw['LQP Start Time'] <= day_end)]

    return raw, huang_day, sharp_events, tau


def daily_ticks(day_start):
    \"\"\"Explicit, identical x-ticks for every figure: 00:00 to 24:00 in 3h
    steps. Used instead of AutoDateLocator, which chose different tick
    spacing per encounter and gave an inconsistent look across figures.
    \"\"\"
    day0 = day_start.normalize()
    day1 = day0 + pd.Timedelta(days=1)
    ticks = pd.date_range(day0, day1, freq='3h')
    ticklabels = [t.strftime('%H:%M') for t in ticks]
    return day0, day1, ticks, ticklabels
"""))

cells.append(nbf.v4.new_markdown_cell("## Figure 2 -- Encounter 6 (fig:E6, Huang / Pecora / SHARP)"))
cells.append(nbf.v4.new_code_cell(
"""# Point these at your own local copies of the pre-merged E1-E8 prediction
# input files and the Huang/Pecora ground-truth catalog files.
pred_dir = 'data/Prediction Datasets'
gt_dir = 'data/Ground Truth Datasets - Huang et al. (2023) and Pecora et al. (2022) Catalogs'

raw = pd.read_csv(f'{pred_dir}/PSP_E6_ForPrediction.txt', sep='\\t')
raw['Datetime'] = pd.to_datetime(raw['Datetime'])
day_start, day_end = raw['Datetime'].min(), raw['Datetime'].max()

E6 = pd.read_parquet('sharp_lr/E6_predictions.parquet')
clean = E6[E6['valid']].copy()

tau_e6 = 0.164
yhat = (clean['proba'].values >= tau_e6).astype(int)
sharp_events = merge_positive_windows(clean['win_start'], clean['win_end'], yhat, clean['proba'].values)

huang_raw = pd.read_csv('Catalogs/E06_PSP_switchback_event_list.csv')
huang_raw['Quality Flag'] = pd.to_numeric(huang_raw['Quality Flag'], errors='coerce')
huang_raw['LQP Start Time'] = pd.to_datetime(huang_raw['LQP Start Time'], format='%Y-%m-%d/%H:%M:%S', errors='coerce')
huang_raw['TQP End Time'] = pd.to_datetime(huang_raw['TQP End Time'], format='%Y-%m-%d/%H:%M:%S', errors='coerce')
huang_raw = huang_raw.dropna(subset=['LQP Start Time', 'TQP End Time'])
huang_day = huang_raw[(huang_raw['TQP End Time'] >= day_start) & (huang_raw['LQP Start Time'] <= day_end)]

pecora_e6 = cat.load_pecora_catalog(f'{gt_dir}/SignalROI_E6_Pecora_10s_6hr.txt', f'{pred_dir}/PSP_E6_ForPrediction.txt')

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

ax1.plot(raw['Datetime'], raw['B_r'], color='gray', lw=0.7, alpha=0.6)
present_q = sorted(huang_day['Quality Flag'].dropna().astype(int).unique())
for _, row in huang_day.iterrows():
    seg = raw[(raw['Datetime'] >= max(row['LQP Start Time'], day_start)) & (raw['Datetime'] <= min(row['TQP End Time'], day_end))]
    q = int(row['Quality Flag']) if not pd.isna(row['Quality Flag']) else None
    ax1.plot(seg['Datetime'], seg['B_r'], color=QUALITY_COLORS.get(q, 'gray'), lw=1.3)
ax1.set_ylabel(r'$B_r$ [nT]')
ax1.set_title('E6: Huang et al. (2023) - LQP start to TQP end')
legend1 = [Line2D([0], [0], color='gray', lw=1, label='Full signal')] + [
    Line2D([0], [0], color=QUALITY_COLORS[q], lw=2, label=f'Quality {q}') for q in present_q if q in QUALITY_COLORS]
ax1.legend(handles=legend1, loc='upper right', ncols=2, fontsize=9, frameon=False)
ax1.grid(alpha=0.3)

ax2.plot(raw['Datetime'], raw['B_r'], color='gray', lw=0.7, alpha=0.6)
for _, row in pecora_e6.iterrows():
    seg = raw[(raw['Datetime'] >= row['start']) & (raw['Datetime'] <= row['end'])]
    ax2.plot(seg['Datetime'], seg['B_r'], color='royalblue', lw=2)
ax2.set_ylabel(r'$B_r$ [nT]')
ax2.set_title(f'Pecora et al. (2022): 10s cadence, 6hr background window (N={len(pecora_e6)})')
ax2.legend(handles=[Line2D([0], [0], color='royalblue', lw=2, label='Pecora event')], loc='upper right', fontsize=9, frameon=False)
ax2.grid(alpha=0.3)

ax3.plot(raw['Datetime'], raw['B_r'], color='gray', lw=0.7, alpha=0.6)
for _, row in sharp_events.iterrows():
    seg = raw[(raw['Datetime'] >= row['start_time']) & (raw['Datetime'] <= row['end_time'])]
    ax3.plot(seg['Datetime'], seg['B_r'], color='crimson', lw=1.5)
ax3.set_ylabel(r'$B_r$ [nT]')
ax3.set_title(f'SHARP prediction (tau={tau_e6:.3f}, N={len(sharp_events)})')
ax3.legend(handles=[Line2D([0], [0], color='crimson', lw=2, label='Predicted positive')], loc='upper right', fontsize=9, frameon=False)
ax3.grid(alpha=0.3)

day0, day1, ticks, ticklabels = daily_ticks(day_start)
for ax in (ax1, ax2, ax3):
    ax.set_xlim(day0, day1)
    ax.set_xticks(ticks)
ax3.set_xticklabels(ticklabels)
ax3.set_xlabel(str(day_start.date()))

plt.tight_layout()
fig.savefig('sharp_lr/allplots_notebook/E6_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("## Figure 3 -- Precision-Recall Curve (fig:prc, Encounter 6)"))
cells.append(nbf.v4.new_code_cell(
"""E6 = pd.read_parquet('sharp_lr/E6_predictions.parquet')
huang_e6 = cat.load_huang_catalog('Catalogs/E06_PSP_switchback_event_list.csv', quality_max=3)
y_e6 = cat.label_windows_by_overlap(E6['win_start'], E6['win_end'], huang_e6, min_overlap_frac=0.1)

prec, rec, thr = precision_recall_curve(y_e6, E6['proba'].values)
pr_auc = average_precision_score(y_e6, E6['proba'].values)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot(rec, prec, lw=2, color='blue')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title(f'Precision-Recall Curve (AUC = {pr_auc:.2f})')

for t in [0.5, 0.3, 0.164, 0.1]:
    idx = np.argmin(np.abs(thr - t))
    ax.scatter(rec[idx], prec[idx], color='red', zorder=5, s=40, edgecolor='black', linewidth=0.5)
    ax.annotate(r'$\\tau$=' + f'{t:.3f}', (rec[idx], prec[idx]), textcoords='offset points',
                xytext=(20, 10), fontsize=10, arrowprops=dict(arrowstyle='-', color='gray', lw=0.8))

ax.grid(alpha=0.3)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.05)
plt.tight_layout()
fig.savefig('sharp_lr/allplots_notebook/PRC_E6.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

# --- E11, E14, E18, E24: each written out manually, matching E6's tick style ---
for enc, label in [("E11", "fig:E11"), ("E14", "fig:E14"), ("E18", "fig:E18"), ("E24", "fig:E24")]:
    cells.append(nbf.v4.new_markdown_cell(f"## {enc} ({label})"))
    cells.append(nbf.v4.new_code_cell(
f"""raw, huang_day, sharp_events, tau = load_and_predict('{enc}')
day_start, day_end = raw['Datetime'].min(), raw['Datetime'].max()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

ax1.plot(raw['Datetime'], raw['B_r'], color='gray', lw=0.7, alpha=0.6)
present_q = sorted(huang_day['Quality Flag'].dropna().astype(int).unique())
for _, row in huang_day.iterrows():
    seg = raw[(raw['Datetime'] >= max(row['LQP Start Time'], day_start)) & (raw['Datetime'] <= min(row['TQP End Time'], day_end))]
    q = int(row['Quality Flag']) if not pd.isna(row['Quality Flag']) else None
    ax1.plot(seg['Datetime'], seg['B_r'], color=QUALITY_COLORS.get(q, 'gray'), lw=1.3)
ax1.set_ylabel(r'$B_r$ [nT]')
ax1.set_title('{enc}: Huang et al. (2023) - LQP start to TQP end')
legend1 = [Line2D([0], [0], color='gray', lw=1, label='Full signal')] + [
    Line2D([0], [0], color=QUALITY_COLORS[q], lw=2, label=f'Quality {{q}}') for q in present_q if q in QUALITY_COLORS]
ax1.legend(handles=legend1, loc='upper right', ncols=2, fontsize=9, frameon=False)
ax1.grid(alpha=0.3)

ax2.plot(raw['Datetime'], raw['B_r'], color='gray', lw=0.7, alpha=0.6)
for _, row in sharp_events.iterrows():
    seg = raw[(raw['Datetime'] >= row['start_time']) & (raw['Datetime'] <= row['end_time'])]
    ax2.plot(seg['Datetime'], seg['B_r'], color='crimson', lw=1.5)
ax2.set_ylabel(r'$B_r$ [nT]')
ax2.set_title(f'SHARP prediction (frozen model, tau={{tau:.3f}}, N={{len(sharp_events)}})')
ax2.legend(handles=[Line2D([0], [0], color='crimson', lw=2, label='Predicted positive')], loc='upper right', fontsize=9, frameon=False)
ax2.grid(alpha=0.3)

day0, day1, ticks, ticklabels = daily_ticks(day_start)
for ax in (ax1, ax2):
    ax.set_xlim(day0, day1)
    ax.set_xticks(ticks)
ax2.set_xticklabels(ticklabels)
ax2.set_xlabel(str(day_start.date()))

plt.tight_layout()
fig.savefig('sharp_lr/allplots_notebook/{enc}_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

nb["cells"] = cells

with open("Figure.ipynb", "w") as f:
    nbf.write(nb, f)

print(f"wrote Figure.ipynb with {len(cells)} cells")
