"""
NATURAL GAS PRICE ESTIMATION - QUICK START GUIDE
=================================================

This script demonstrates how to use the GasPriceEstimator
to get price estimates for any date.
"""

from gas_estimator import GasPriceEstimator
from datetime import datetime

# Initialize the estimator (loads data from Nat_Gas.csv)
estimator = GasPriceEstimator('Nat_Gas.csv')

# Display summary statistics
stats = estimator.get_stats()
print("=" * 60)
print("PRICE STATISTICS")
print("=" * 60)
print(f"Data Range: {stats['date_range'][0].date()} to {stats['date_range'][1].date()}")
print(f"Min Price: ${stats['min_price']:.2f}")
print(f"Max Price: ${stats['max_price']:.2f}")
print(f"Mean Price: ${stats['mean_price']:.2f}")
print(f"Std Dev: ${stats['std_price']:.2f}")
print(f"Data Points: {stats['data_points']}")

# Get seasonal pattern
seasonal = estimator.get_seasonal_pattern()
print("\n" + "=" * 60)
print("SEASONAL PATTERN (Average Price by Month)")
print("=" * 60)
for month, price in seasonal.items():
    print(f"{month:>10}: ${price:.2f}")

# ===== PRICE ESTIMATION EXAMPLES =====
print("\n" + "=" * 60)
print("PRICE ESTIMATION EXAMPLES")
print("=" * 60)

test_cases = [
    ("Historical - Summer 2021", "2021-07-15"),
    ("Historical - Winter 2022", "2022-01-15"),
    ("Recent - Sep 2024", "2024-09-30"),
    ("Near Future - Dec 2024", "2024-12-31"),
    ("Mid Future - Jun 2025", "2025-06-30"),
    ("1-Year Forecast - Sep 2025", "2025-09-30"),
]

print("\n")
for description, date_str in test_cases:
    price = estimator.estimate_price(date_str)
    print(f"{description:<35} {date_str}: ${price:.2f}")

# ===== CUSTOM QUERIES =====
print("\n" + "=" * 60)
print("CUSTOM PRICE QUERIES")
print("=" * 60)

# Query using datetime object
price_1 = estimator.estimate_price(datetime(2025, 12, 15))
print(f"Christmas 2025: ${price_1:.2f}")

# Query using string format
price_2 = estimator.estimate_price("2026-02-14")
print(f"Valentine's Day 2026: ${price_2:.2f}")

# Find cheapest and most expensive estimated months (next 12 months)
from datetime import timedelta
next_12_months = []
current = datetime(2024, 10, 1)
for i in range(12):
    price = estimator.estimate_price(current)
    next_12_months.append((current, price))
    current += timedelta(days=30)

cheapest = min(next_12_months, key=lambda x: x[1])
expensive = max(next_12_months, key=lambda x: x[1])

print("\n" + "=" * 60)
print("FORECAST INSIGHTS (Next 12 Months)")
print("=" * 60)
print(f"Cheapest:  {cheapest[0].date()} @ ${cheapest[1]:.2f}")
print(f"Most Expensive: {expensive[0].date()} @ ${expensive[1]:.2f}")
print(f"Difference: ${expensive[1] - cheapest[1]:.2f} ({((expensive[1]/cheapest[1] - 1)*100):.1f}%)")

print("\n✓ Done!")
