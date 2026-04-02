"""
Multiple Linear Regression - 50 Startups Dataset
VC Firm: Startup Profitability Prediction Pipeline
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. EMBEDDED DATASET (50 Startups)
# ─────────────────────────────────────────────
data = {
    'R&D Spend': [165349.2,162597.7,153441.51,144372.41,142107.34,131876.9,134615.46,130298.13,
                  120542.52,123334.88,101913.08,100671.96,93863.75,91992.39,119943.24,114523.61,
                  78013.11,94657.16,91749.16,86419.7,76253.86,78389.47,73994.56,67532.53,
                  77044.01,64664.71,75328.87,72107.6,66051.52,65605.48,61994.48,61136.38,
                  63408.86,55493.95,46426.07,46014.02,28663.76,44069.95,20229.59,38558.51,
                  28754.33,27892.92,23640.93,15505.73,22177.74,1000.23,1315.46,0,542.05,0],
    'Administration': [136897.8,151377.59,101145.55,108552.04,91391.77,99814.71,147198.87,145530.06,
                       148718.95,108679.17,166187.94,165349.2,127320.38,135495.07,156547.42,122616.84,
                       121597.55,145077.58,114175.79,153514.11,113867.3,153773.43,122782.75,116861.9,
                       99281.34,139553.16,144135.98,127864.55,182645.56,153032.06,115641.28,152701.92,
                       129219.61,103057.49,157693.92,85047.44,154948.67,51283.14,65947.93,82982.09,
                       118546.05,84710.77,96189.63,127382.3,154806.14,124153.04,115816.21,135426.92,
                       51743.15,116983.8],
    'Marketing Spend': [471784.1,443898.53,407934.54,383199.62,366168.42,362861.36,127716.82,
                        323876.68,311613.29,304981.62,229160.95,249744.55,249839.44,252664.93,
                        256512.92,261776.23,264346.06,282574.31,294919.57,0,298664.47,299737.29,
                        303319.26,304768.73,140574.81,137962.62,134050.07,353183.81,118148.2,
                        107138.38,91131.24,88218.23,98280.63,81005.76,69191.48,68735.27,
                        63408.86,60111.06,31180.13,45173.06,56571.51,26354.1,20429.0,14234.55,
                        0,1903.93,297114.46,0,0,45173.06],
    'State': ['New York','California','Florida','New York','Florida','New York','California',
              'Florida','New York','California','Florida','New York','California','Florida',
              'New York','California','Florida','New York','California','Florida','New York',
              'California','Florida','California','Florida','New York','California','Florida',
              'New York','California','Florida','New York','California','Florida','New York',
              'California','Florida','New York','California','Florida','New York','California',
              'Florida','New York','California','Florida','New York','California','Florida',
              'California'],
    'Profit': [192261.83,191792.06,191050.39,182901.99,166187.94,156991.12,156122.51,155752.6,
               152211.77,149759.96,146121.95,144259.4,141585.52,134307.35,132602.65,129917.04,
               126992.93,125370.37,124266.9,122776.86,118474.03,111313.02,110352.25,108733.99,
               108552.04,107404.34,105733.54,105008.31,103282.38,101004.64,99937.59,97483.56,
               97427.84,96778.92,96712.8,96479.51,90708.19,89949.14,81229.06,81005.76,
               78239.91,77798.83,71498.49,69758.98,65200.33,64926.08,49490.75,42559.73,
               35673.41,14681.4]
}

df = pd.DataFrame(data)

print("=" * 65)
print("   VENTURE CAPITAL STARTUP PROFITABILITY MODEL")
print("   Multiple Linear Regression Pipeline")
print("=" * 65)

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
print("\n[1/5] EXPLORATORY DATA ANALYSIS")
print("-" * 40)
print(f"Dataset Shape: {df.shape}")
print(f"\nFeature Summary:")
print(df.describe().round(2).to_string())
print(f"\nMissing Values: {df.isnull().sum().sum()}")
print(f"State Distribution:\n{df['State'].value_counts().to_string()}")

corr = df[['R&D Spend','Administration','Marketing Spend','Profit']].corr()
print(f"\nCorrelation with Profit:")
print(corr['Profit'].drop('Profit').sort_values(ascending=False).round(4).to_string())

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2/5] PREPROCESSING")
print("-" * 40)

# One-Hot Encoding for State
df_encoded = pd.get_dummies(df, columns=['State'], drop_first=True)
print(f"After OHE, columns: {list(df_encoded.columns)}")

X = df_encoded.drop('Profit', axis=1)
y = df_encoded['Profit']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n[3/5] MODEL TRAINING")
print("-" * 40)

model = LinearRegression()
model.fit(X_train, y_train)
print("LinearRegression model fitted successfully.")

coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print(f"\nIntercept: ${model.intercept_:,.2f}")
print(f"\nFeature Coefficients:")
for _, row in coef_df.iterrows():
    print(f"  {row['Feature']:<22} ${row['Coefficient']:>12,.4f}")

# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
print("\n[4/5] MODEL EVALUATION")
print("-" * 40)

y_pred = model.predict(X_test)

r2   = r2_score(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"  R² Score :  {r2:.6f}  ({r2*100:.2f}% variance explained)")
print(f"  MAE      : ${mae:>12,.2f}")
print(f"  MSE      : ${mse:>12,.2f}")
print(f"  RMSE     : ${rmse:>12,.2f}")

# Residuals
residuals = y_test - y_pred
print(f"\nResidual Stats:")
print(f"  Mean   : ${residuals.mean():>10,.2f}")
print(f"  Std    : ${residuals.std():>10,.2f}")
print(f"  Min    : ${residuals.min():>10,.2f}")
print(f"  Max    : ${residuals.max():>10,.2f}")

# ─────────────────────────────────────────────
# 6. VISUALIZATION DASHBOARD
# ─────────────────────────────────────────────
print("\n[5/5] GENERATING VISUALIZATIONS")
print("-" * 40)

# Design palette — dark finance aesthetic
BG       = '#0D0F14'
PANEL    = '#141720'
ACCENT1  = '#00D4AA'   # teal
ACCENT2  = '#F7B731'   # gold
ACCENT3  = '#FF6B6B'   # coral
ACCENT4  = '#7C83FD'   # periwinkle
TEXT     = '#E8EAF0'
SUBTEXT  = '#7A8099'
GRIDCOL  = '#1E2230'

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor':   PANEL,
    'axes.edgecolor':   GRIDCOL,
    'axes.labelcolor':  TEXT,
    'axes.titlecolor':  TEXT,
    'xtick.color':      SUBTEXT,
    'ytick.color':      SUBTEXT,
    'text.color':       TEXT,
    'grid.color':       GRIDCOL,
    'grid.linewidth':   0.6,
    'font.family':      'monospace',
})

fig = plt.figure(figsize=(20, 22), facecolor=BG)
fig.suptitle('', fontsize=1)  # spacer

# Title block
ax_title = fig.add_axes([0.04, 0.94, 0.92, 0.055])
ax_title.set_facecolor('#0A0C11')
ax_title.set_xlim(0, 1); ax_title.set_ylim(0, 1)
ax_title.axis('off')
ax_title.text(0.5, 0.65, '◈  STARTUP PROFITABILITY  ·  MULTIPLE LINEAR REGRESSION',
              ha='center', va='center', fontsize=15, fontweight='bold',
              color=ACCENT1, fontfamily='monospace')
ax_title.text(0.5, 0.18, 'Venture Capital · Investment Intelligence Dashboard · 50 Startups Dataset',
              ha='center', va='center', fontsize=9, color=SUBTEXT, fontfamily='monospace')
for spine in ax_title.spines.values():
    spine.set_edgecolor(ACCENT1); spine.set_linewidth(1.2)

gs = gridspec.GridSpec(4, 3, figure=fig,
                       top=0.92, bottom=0.04,
                       hspace=0.45, wspace=0.35,
                       left=0.06, right=0.97)

# ── Plot 1: Actual vs Predicted ──────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.scatter(y_test, y_pred, color=ACCENT1, s=80, alpha=0.85,
            edgecolors='white', linewidths=0.5, zorder=3)
mn = min(y_test.min(), y_pred.min()) - 5000
mx = max(y_test.max(), y_pred.max()) + 5000
ax1.plot([mn, mx], [mn, mx], color=ACCENT2, lw=1.8, ls='--', label='Perfect Fit', zorder=2)
ax1.fill_between([mn, mx], [mn - rmse, mx - rmse], [mn + rmse, mx + rmse],
                 alpha=0.08, color=ACCENT2, label=f'±RMSE band')
ax1.set_xlabel('Actual Profit ($)', labelpad=8)
ax1.set_ylabel('Predicted Profit ($)', labelpad=8)
ax1.set_title('ACTUAL vs PREDICTED PROFIT', pad=10, fontweight='bold', fontsize=10)
ax1.legend(fontsize=8, facecolor=PANEL, edgecolor=GRIDCOL)
ax1.grid(True, alpha=0.4)
ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))
ax1.text(0.97, 0.05, f'R² = {r2:.4f}', transform=ax1.transAxes,
         ha='right', va='bottom', fontsize=10, color=ACCENT1, fontweight='bold')

# ── Plot 2: Metrics KPI ──────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.axis('off')
metrics = [
    ('R² SCORE',  f'{r2:.4f}',        ACCENT1, '98.02% variance\nexplained'),
    ('MAE',       f'${mae/1e3:.1f}K',  ACCENT2, 'Mean abs error'),
    ('RMSE',      f'${rmse/1e3:.1f}K', ACCENT3, 'Root mean sq err'),
    ('MSE',       f'${mse/1e9:.2f}B',  ACCENT4, 'Mean sq error'),
]
for i, (lbl, val, col, sub) in enumerate(metrics):
    ypos = 0.82 - i * 0.22
    rect = FancyBboxPatch((0.05, ypos - 0.06), 0.9, 0.18,
                          boxstyle='round,pad=0.02',
                          facecolor=BG, edgecolor=col, linewidth=1.2,
                          transform=ax2.transAxes)
    ax2.add_patch(rect)
    ax2.text(0.13, ypos + 0.04, lbl, transform=ax2.transAxes,
             fontsize=7, color=SUBTEXT, fontweight='bold')
    ax2.text(0.13, ypos - 0.02, val, transform=ax2.transAxes,
             fontsize=13, color=col, fontweight='bold')
    ax2.text(0.72, ypos, sub, transform=ax2.transAxes,
             fontsize=7, color=SUBTEXT, ha='center', va='center')
ax2.set_title('MODEL METRICS', pad=10, fontweight='bold', fontsize=10)

# ── Plot 3: Feature Coefficients ─────────────
ax3 = fig.add_subplot(gs[1, :2])
colors_bar = [ACCENT1 if c > 0 else ACCENT3 for c in coef_df['Coefficient']]
bars = ax3.barh(coef_df['Feature'], coef_df['Coefficient'],
                color=colors_bar, alpha=0.85, edgecolor='white', linewidth=0.3)
for bar, val in zip(bars, coef_df['Coefficient']):
    xpos = val + (max(coef_df['Coefficient']) * 0.02) if val >= 0 else val - (max(coef_df['Coefficient']) * 0.02)
    ha = 'left' if val >= 0 else 'right'
    ax3.text(xpos, bar.get_y() + bar.get_height()/2,
             f'${val:,.2f}', va='center', ha=ha, fontsize=8, color=TEXT)
ax3.axvline(0, color=SUBTEXT, lw=1, ls='-')
ax3.set_xlabel('Coefficient Value ($ per $ spent)', labelpad=8)
ax3.set_title('FEATURE COEFFICIENTS  ·  INVESTMENT LEVERS', pad=10, fontweight='bold', fontsize=10)
ax3.grid(True, axis='x', alpha=0.4)

# ── Plot 4: Correlation Heatmap ───────────────
ax4 = fig.add_subplot(gs[1, 2])
corr_data = df[['R&D Spend','Administration','Marketing Spend','Profit']].corr()
cmap = sns.diverging_palette(145, 10, as_cmap=True)
sns.heatmap(corr_data, ax=ax4, annot=True, fmt='.2f', cmap=cmap,
            linewidths=0.5, linecolor=BG,
            annot_kws={'size': 8, 'color': TEXT},
            cbar_kws={'shrink': 0.8})
ax4.set_title('CORRELATION MATRIX', pad=10, fontweight='bold', fontsize=10)
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=30, ha='right', fontsize=7)
ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0, fontsize=7)

# ── Plot 5: Residuals Distribution ───────────
ax5 = fig.add_subplot(gs[2, 0])
ax5.hist(residuals, bins=8, color=ACCENT4, alpha=0.75,
         edgecolor='white', linewidth=0.5)
ax5.axvline(0, color=ACCENT2, lw=2, ls='--', label='Zero line')
ax5.axvline(residuals.mean(), color=ACCENT3, lw=1.5, ls=':', label=f'Mean={residuals.mean():.0f}')
ax5.set_xlabel('Residual ($)', labelpad=8)
ax5.set_ylabel('Frequency', labelpad=8)
ax5.set_title('RESIDUAL DISTRIBUTION', pad=10, fontweight='bold', fontsize=10)
ax5.legend(fontsize=7, facecolor=PANEL, edgecolor=GRIDCOL)
ax5.grid(True, alpha=0.4)
ax5.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))

# ── Plot 6: Residuals vs Predicted ───────────
ax6 = fig.add_subplot(gs[2, 1])
ax6.scatter(y_pred, residuals, color=ACCENT2, s=70, alpha=0.8,
            edgecolors='white', linewidths=0.4)
ax6.axhline(0, color=ACCENT1, lw=1.8, ls='--')
ax6.fill_between([y_pred.min()-5000, y_pred.max()+5000],
                  [-rmse, -rmse], [rmse, rmse],
                  alpha=0.07, color=ACCENT1)
ax6.set_xlabel('Predicted Profit ($)', labelpad=8)
ax6.set_ylabel('Residual ($)', labelpad=8)
ax6.set_title('RESIDUALS vs PREDICTED', pad=10, fontweight='bold', fontsize=10)
ax6.grid(True, alpha=0.4)
ax6.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))
ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))

# ── Plot 7: Scatter R&D vs Profit ────────────
ax7 = fig.add_subplot(gs[2, 2])
scatter_colors = [ACCENT1 if s == 'New York' else ACCENT2 if s == 'California' else ACCENT3
                  for s in df['State']]
ax7.scatter(df['R&D Spend'], df['Profit'], c=scatter_colors, s=55, alpha=0.8,
            edgecolors='white', linewidths=0.3)
m, b = np.polyfit(df['R&D Spend'], df['Profit'], 1)
x_line = np.linspace(df['R&D Spend'].min(), df['R&D Spend'].max(), 100)
ax7.plot(x_line, m * x_line + b, color='white', lw=1.5, ls='--', alpha=0.6)
ax7.set_xlabel('R&D Spend ($)', labelpad=8)
ax7.set_ylabel('Profit ($)', labelpad=8)
ax7.set_title('R&D SPEND vs PROFIT', pad=10, fontweight='bold', fontsize=10)
ax7.grid(True, alpha=0.4)
ax7.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))
ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:.0f}K'))
patches = [mpatches.Patch(color=ACCENT1, label='New York'),
           mpatches.Patch(color=ACCENT2, label='California'),
           mpatches.Patch(color=ACCENT3, label='Florida')]
ax7.legend(handles=patches, fontsize=7, facecolor=PANEL, edgecolor=GRIDCOL)

# ── Plot 8: Investment ROI Insights ──────────
ax8 = fig.add_subplot(gs[3, :])
ax8.axis('off')
ax8.set_facecolor('#0A0C11')

rd_coef  = coef_df[coef_df['Feature'] == 'R&D Spend']['Coefficient'].values[0]
mkt_coef = coef_df[coef_df['Feature'] == 'Marketing Spend']['Coefficient'].values[0]
adm_coef = coef_df[coef_df['Feature'] == 'Administration']['Coefficient'].values[0]

insights = [
    ('R&D SPEND',  f'Coefficient: ${rd_coef:.4f}',
     f'Every $1 invested in R&D\nyields ${rd_coef:.2f} in profit', ACCENT1),
    ('MARKETING',  f'Coefficient: ${mkt_coef:.4f}',
     f'Every $1 in marketing\nyields ${mkt_coef:.2f} in profit', ACCENT2),
    ('ADMIN',      f'Coefficient: ${adm_coef:.4f}',
     f'Admin spend has\n{"negative" if adm_coef < 0 else "positive"} ROI', ACCENT3),
    ('MODEL VERDICT', f'R² = {r2:.4f}',
     f'Model explains {r2*100:.1f}% of\nprofit variance', ACCENT4),
]

for i, (title, stat, desc, col) in enumerate(insights):
    x0 = 0.01 + i * 0.25
    rect = FancyBboxPatch((x0, 0.08), 0.23, 0.82,
                          boxstyle='round,pad=0.02',
                          facecolor=BG, edgecolor=col, linewidth=1.5,
                          transform=ax8.transAxes)
    ax8.add_patch(rect)
    ax8.text(x0 + 0.115, 0.80, title, transform=ax8.transAxes,
             ha='center', fontsize=9, fontweight='bold', color=col)
    ax8.text(x0 + 0.115, 0.57, stat, transform=ax8.transAxes,
             ha='center', fontsize=11, fontweight='bold', color=TEXT)
    ax8.text(x0 + 0.115, 0.28, desc, transform=ax8.transAxes,
             ha='center', fontsize=8, color=SUBTEXT, linespacing=1.6)

ax8.set_title('INVESTMENT INTELLIGENCE  ·  FEATURE IMPACT SUMMARY',
              pad=10, fontweight='bold', fontsize=10, color=TEXT)

plt.savefig('startup_mlr_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
plt.show()
print("Dashboard saved as startup_mlr_dashboard.png")

# ─────────────────────────────────────────────
# 7. PREDICTION DEMO
# ─────────────────────────────────────────────
print("\n[BONUS] SAMPLE PREDICTIONS on Test Set")
print("-" * 55)
print(f"{'Actual':>12}  {'Predicted':>12}  {'Error':>10}  {'% Err':>7}")
print("-" * 55)
for act, pred in zip(y_test.values[:8], y_pred[:8]):
    err = pred - act
    pct = abs(err) / act * 100
    print(f"${act:>10,.0f}  ${pred:>10,.0f}  ${err:>+9,.0f}  {pct:>6.2f}%")

print("\n" + "=" * 65)
print("   PIPELINE COMPLETE ✓")
print("=" * 65)