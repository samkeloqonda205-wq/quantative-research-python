import pandas as pd
import numpy as np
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

# Convert dates to numerical values for modeling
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
intercept = trend_model.intercept_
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

# Seasonal component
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
    datetime(2025, 9, 30),   # 1 year extrapolation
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

print("\n✓ Analysis complete!")
