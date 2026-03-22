import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
from gas_estimator import GasPriceEstimator

# Initialize estimator
estimator = GasPriceEstimator('Nat_Gas.csv')
df = estimator.df
last_date = estimator.last_date

# Generate forecast
future_dates = [last_date + timedelta(days=30*i) for i in range(1, 13)]
future_prices = [estimator.estimate_price(d) for d in future_dates]

# Create 4-panel visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Natural Gas Price Analysis & Forecasting', fontsize=16, fontweight='bold')

# ===== Panel 1: Historical + Forecast =====
ax1 = axes[0, 0]
ax1.plot(df['Dates'], df['Prices'], 'o-', label='Historical Data', 
         linewidth=2.5, markersize=7, color='#2E86AB', markerfacecolor='#A23B72')
ax1.plot(future_dates, future_prices, 's--', label='12-Month Forecast', 
         linewidth=2.5, markersize=7, color='#F18F01', markerfacecolor='#C73E1D')
ax1.axvline(x=last_date, color='gray', linestyle=':', linewidth=2, alpha=0.6)
ax1.fill_between(df['Dates'], df['Prices'], alpha=0.2, color='#2E86AB')
ax1.set_xlabel('Date', fontsize=11)
ax1.set_ylabel('Price ($)', fontsize=11)
ax1.set_title('Historical Prices & 12-Month Extrapolation', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# ===== Panel 2: Seasonal Pattern =====
ax2 = axes[0, 1]
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
seasonal = estimator.get_seasonal_pattern()
months = range(1, 13)
seasonal_prices = [seasonal.get(month_names[m-1], np.nan) for m in months]
summer_months = [6, 7, 8]
colors = ['#F18F01' if m in summer_months else '#2E86AB' for m in months]

bars = ax2.bar(months, seasonal_prices, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('Month', fontsize=11)
ax2.set_ylabel('Average Price ($)', fontsize=11)
ax2.set_title('Seasonal Pattern by Month', fontsize=12, fontweight='bold')
ax2.set_xticks(months)
ax2.set_xticklabels(month_names, rotation=45)
ax2.grid(True, alpha=0.3, axis='y')
ax2.axhline(y=estimator.mean_price, color='red', linestyle='--', linewidth=2, label='Annual Mean', alpha=0.7)
ax2.legend()

# ===== Panel 3: Price Distribution =====
ax3 = axes[1, 0]
ax3.hist(df['Prices'], bins=12, color='#2E86AB', alpha=0.7, edgecolor='black', linewidth=1.5)
mean_val = df['Prices'].mean()
median_val = df['Prices'].median()
ax3.axvline(mean_val, color='red', linestyle='--', linewidth=2.5, label=f'Mean: ${mean_val:.2f}')
ax3.axvline(median_val, color='green', linestyle='--', linewidth=2.5, label=f'Median: ${median_val:.2f}')
ax3.set_xlabel('Price ($)', fontsize=11)
ax3.set_ylabel('Frequency', fontsize=11)
ax3.set_title('Price Distribution', fontsize=12, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, axis='y')

# ===== Panel 4: Trend Analysis =====
ax4 = axes[1, 1]
# Plot actual data
ax4.scatter(df['Dates'], df['Prices'], s=50, alpha=0.6, color='#2E86AB', label='Actual Prices')

# Plot trend line extended into future
all_dates = list(df['Dates']) + future_dates
all_days = [(d - estimator.start_date).days for d in all_dates]
all_prices = list(df['Prices']) + future_prices
trend_line = estimator.trend_model.predict([[d] for d in all_days])
ax4.plot(all_dates, trend_line, 'r--', linewidth=2.5, label=f'Trend (+${estimator.trend_model.coef_[0]*365:.3f}/year)')

# Highlight forecast region
ax4.axvspan(last_date, future_dates[-1], alpha=0.1, color='orange', label='Forecast Period')
ax4.axvline(x=last_date, color='gray', linestyle=':', linewidth=2, alpha=0.6)

ax4.set_xlabel('Date', fontsize=11)
ax4.set_ylabel('Price ($)', fontsize=11)
ax4.set_title('Trend Analysis with Annual Slope', fontsize=12, fontweight='bold')
ax4.legend(loc='best', fontsize=10)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gas_price_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved as 'gas_price_analysis.png'")
plt.show()
