import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD AND CLEAN THE DATA
# ==========================================
print("Loading data...")
df = pd.read_csv('kickstarter_data.csv')
df['creator_id'] = df['creator'].str.extract(r'"id":\s*(\d+)').astype(float)
df['launched_at'] = pd.to_datetime(df['launched_at'], unit='s')
df['deadline'] = pd.to_datetime(df['deadline'], unit='s')
df['funding_ratio'] = df['usd_pledged'] / df['goal']

# ==========================================
# 2. CALCULATE OPERATIONAL DELAY (Outcome Y)
# ==========================================
print("Calculating operational momentum...")
df = df.sort_values(by=['creator_id', 'launched_at'])
df['next_campaign_launch'] = df.groupby('creator_id')['launched_at'].shift(-1)
df['operational_delay_days'] = (df['next_campaign_launch'] - df['deadline']).dt.total_seconds() / (24 * 3600)
df_valid = df.dropna(subset=['operational_delay_days'])
df_valid = df_valid[df_valid['operational_delay_days'] > 0]

# ==========================================
# 3. SET UP THE REGRESSION DISCONTINUITY
# ==========================================
print("Structuring RD variables...")
bandwidth = 0.20
rd_sample = df_valid[(df_valid['funding_ratio'] >= 1.0 - bandwidth) & 
                     (df_valid['funding_ratio'] <= 1.0 + bandwidth)].copy()

rd_sample['X_centered'] = rd_sample['funding_ratio'] - 1.0
rd_sample['D'] = (rd_sample['funding_ratio'] >= 1.0).astype(int)

rd_sample['log_goal'] = np.log(rd_sample['goal'] + 1)

# ==========================================
# 4. RUN THE LOCAL LINEAR REGRESSIONS
# ==========================================
print("\n--- REGRESSION RESULTS ---")
model_1 = smf.ols('operational_delay_days ~ D + X_centered + D:X_centered', data=rd_sample).fit(
    cov_type='cluster', cov_kwds={'groups': rd_sample['creator_id']}
)
print("\nModel 1: Baseline (No Covariates)")
print(model_1.summary().tables[1])

model_2 = smf.ols('operational_delay_days ~ D + X_centered + D:X_centered + log_goal', data=rd_sample).fit(
    cov_type='cluster', cov_kwds={'groups': rd_sample['creator_id']}
)
print("\nModel 2: With Covariates (Log Goal)")
print(model_2.summary().tables[1])

# ==========================================
# 5. GENERATE APPENDIX FIGURES
# ==========================================
print("\nGenerating plots...")
sns.set_theme(style="whitegrid")

# Figure A1: RD Binned Scatter Plot
plt.figure(figsize=(10, 6))

rd_sample['bins'] = pd.cut(rd_sample['X_centered'], bins=40)
binned_data = rd_sample.groupby('bins')['operational_delay_days'].mean().reset_index()
binned_data['X_centered'] = binned_data['bins'].apply(lambda x: x.mid).astype(float)

sns.scatterplot(x='X_centered', y='operational_delay_days', data=binned_data, color='black', alpha=0.6)
sns.regplot(x='X_centered', y='operational_delay_days', 
            data=rd_sample[rd_sample['D'] == 0], 
            scatter=False, color='red', label='Barely Failed (Control)')

sns.regplot(x='X_centered', y='operational_delay_days', 
            data=rd_sample[rd_sample['D'] == 1], 
            scatter=False, color='blue', label='Barely Succeeded (Treatment)')

plt.axvline(x=0, color='black', linestyle='--', zorder=0)
plt.xlabel('Centered Funding Ratio (0 = Exactly 100% Funded)')
plt.ylabel('Days Until Next Campaign Launch')
plt.legend()
plt.tight_layout()
plt.savefig('Figure_A1_RD_Plot.png', dpi=300)

# Figure A2: Density Test (McCrary-style Histogram)
plt.figure(figsize=(10, 6))
sns.histplot(rd_sample['X_centered'], bins=50, kde=False, color='gray')
plt.axvline(x=0, color='black', linestyle='--', linewidth=2)
plt.xlabel('Centered Funding Ratio')
plt.ylabel('Number of Projects')
plt.tight_layout()
plt.savefig('Figure_A2_Density_Plot.png', dpi=300)

print("Analysis complete. Check the saved .png files for your appendix figures.")