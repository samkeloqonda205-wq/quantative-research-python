import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('Nat_Gas.csv')
df['Dates'] = pd.to_datetime(df['Dates'])
df = df.sort_values('Dates').reset_index(drop=True)

print("=" * 60)
print("NATURAL GAS PRICE ANALYSIS")
print("=" * 60)
print(f"\nData Range: {df['Dates'].min().date()} to {df['Dates'].max().date()}")
print(f"Number of data points: {len(df)}")
print(f"\nPrice Statistics:")
print(f"  Min: ${df['Prices'].min():.2f}")
print(f"  Max: ${df['Prices'].max():.2f}")
print(f"  Mean: ${df['Prices'].mean():.2f}")
print(f"  Std Dev: ${df['Prices'].std():.2f}")

# Convert dates to numerical values for modeling (days since start)
start_date = df['Dates'].min()
df['Days'] = (df['Dates'] - start_date).dt.days
max_days = df['Days'].max()

# ==================== ANALYSIS ====================
print("\n" + "=" * 60)
print("SEASONAL & TREND ANALYSIS")
print("=" * 60)

# Extract month for seasonal analysis
df['Month'] = df['Dates'].dt.month
df['Month_Name'] = df['Dates'].dt.strftime('%B')

monthly_avg = df.groupby('Month')['Prices'].mean()
print("\nAverage Price by Month:")
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
for month in range(1, 13):
    if month in monthly_avg.index:
        print(f"  {month_names[month-1]:>3}: ${monthly_avg[month]:.2f}")

# Identify seasonal patterns
summer_months = [6, 7, 8]
winter_months = [12, 1, 2]
summer_avg = df[df['Month'].isin(summer_months)]['Prices'].mean()
winter_avg = df[df['Month'].isin(winter_months)]['Prices'].mean()
print(f"\nSeasonal Pattern:")
print(f"  Summer Avg (Jun-Aug):   ${summer_avg:.2f}")
print(f"  Winter Avg (Dec-Feb):   ${winter_avg:.2f}")
print(f"  Difference: {((winter_avg - summer_avg) / summer_avg * 100):.1f}% higher in winter")

# ==================== TREND ANALYSIS ====================
# Linear trend
X = df[['Days']].values
y = df['Prices'].values
trend_model = LinearRegression()
trend_model.fit(X, y)
slope = trend_model.coef_[0]
print(f"\nOverall Trend:")
print(f"  Slope: ${slope:.6f} per day ({slope*365:.4f} per year)")
if slope > 0:
    print(f"  Trend: UPWARD")
else:
    print(f"  Trend: DOWNWARD")

# ==================== INTERPOLATION & EXTRAPOLATION ====================
print("\n" + "=" * 60)
print("PRICE ESTIMATION & EXTRAPOLATION")
print("=" * 60)

# Cubic spline interpolation for smooth estimates
interp_func = interp1d(df['Days'], df['Prices'], kind='cubic', bounds_error=False, 
                        fill_value='extrapolate')

# Seasonal component (using monthly anomalies)
def get_seasonal_component(date):
    """Extract seasonal effect for a given month"""
    month = date.month
    if month in monthly_avg.index:
        return monthly_avg[month] - df['Prices'].mean()
    return 0

# Combined model: trend + seasonal adjustment
def estimate_price(target_date):
    """
    Estimate natural gas price for any date.
    
    Args:
        target_date: datetime object or string in format 'YYYY-MM-DD'
    
    Returns:
        Estimated price (float)
    """
    if isinstance(target_date, str):
        target_date = datetime.strptime(target_date, '%Y-%m-%d')
    
    days_since_start = (target_date - start_date).days
    
    # Base interpolation/trend
    if days_since_start <= max_days:
        # For historical data, use cubic interpolation
        base_price = float(interp_func(days_since_start))
    else:
        # For future dates, use linear trend + seasonal
        base_price = float(trend_model.predict([[days_since_start]])[0])
    
    # Add seasonal component
    seasonal_adj = get_seasonal_component(target_date)
    estimated_price = base_price + seasonal_adj
    
    return max(estimated_price, 0)  # Prices can't be negative

# ==================== TEST ESTIMATOR ====================
print("\nSample Price Estimates:")
test_dates = [
    datetime(2020, 10, 31),  # First data point
    datetime(2022, 1, 31),   # Historical
    datetime(2024, 9, 30),   # Last data point
    datetime(2024, 12, 31),  # Future
    datetime(2025, 6, 30),   # Future
    datetime(2025, 9, 30),  # 1 year extrapolation
]

for test_date in test_dates:
    est_price = estimate_price(test_date)
    actual = None
    matching = df[df['Dates'] == test_date]
    if not matching.empty:
        actual = matching['Prices'].values[0]
        print(f"  {test_date.date()}: ${est_price:.2f} (actual: ${actual:.2f})")
    else:
        print(f"  {test_date.date()}: ${est_price:.2f} (extrapolated)")

# ==================== GENERATE EXTRAPOLATION ====================
print("\n" + "=" * 60)
print("12-MONTH EXTRAPOLATION (from Oct 2024)")
print("=" * 60)

last_date = df['Dates'].max()
future_dates = [last_date + timedelta(days=30*i) for i in range(1, 13)]
future_prices = [estimate_price(d) for d in future_dates]

print("\nProjected Prices:")
for date, price in zip(future_dates, future_prices):
    print(f"  {date.date()}: ${price:.2f}")

# ==================== VISUALIZATION ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Historical prices with trend
ax1 = axes[0, 0]
ax1.plot(df['Dates'], df['Prices'], 'o-', label='Actual Prices', linewidth=2, markersize=6)
trend_line = trend_model.predict(X)
ax1.plot(df['Dates'], trend_line, 'r--', label='Trend Line', linewidth=2)
ax1.set_xlabel('Date')
ax1.set_ylabel('Price ($)')
ax1.set_title('Historical Prices & Linear Trend')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Historical + Extrapolation
ax2 = axes[0, 1]
ax2.plot(df['Dates'], df['Prices'], 'o-', label='Historical Data', linewidth=2, markersize=6)
ax2.plot(future_dates, future_prices, 's--', label='12-Month Forecast', linewidth=2, 
         markersize=6, color='red')
ax2.set_xlabel('Date')
ax2.set_ylabel('Price ($)')
ax2.set_title('Historical Prices & 12-Month Extrapolation')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.axvline(x=last_date, color='gray', linestyle=':', alpha=0.5)

# Plot 3: Seasonal Pattern
ax3 = axes[1, 0]
months = range(1, 13)
seasonal_prices = [monthly_avg.get(m, np.nan) for m in months]
colors = ['lightblue' if m in summer_months else 'lightcoral' for m in months]
ax3.bar(months, seasonal_prices, color=colors)
ax3.set_xlabel('Month')
ax3.set_ylabel('Average Price ($)')
ax3.set_title('Seasonal Pattern (Average Price by Month)')
ax3.set_xticks(months)
ax3.set_xticklabels(month_names)
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Price Distribution
ax4 = axes[1, 1]
ax4.hist(df['Prices'], bins=15, color='steelblue', edgecolor='black', alpha=0.7)
ax4.axvline(df['Prices'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: ${df["Prices"].mean():.2f}')
ax4.axvline(df['Prices'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: ${df["Prices"].median():.2f}')
ax4.set_xlabel('Price ($)')
ax4.set_ylabel('Frequency')
ax4.set_title('Price Distribution')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('gas_price_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved: gas_price_analysis.png")
plt.show()

# ==================== INTERACTIVE FUNCTION ====================
print("\n" + "=" * 60)
print("PRICE ESTIMATION FUNCTION")
print("=" * 60)
print("\nFunction signature:")
print("  estimate_price(target_date)")
print("\nUsage examples:")
print("  estimate_price(datetime(2025, 6, 30))")
print("  estimate_price('2025-06-30')")

print("\n✓ Analysis complete!")
