# Natural Gas Price Analysis & Forecasting

## Project Summary

This project analyzes historical monthly natural gas prices (Oct 2020 - Sep 2024) and provides tools to:
- **Estimate prices** for any historical date using interpolation
- **Extrapolate prices** for future dates (+1 year) using trend analysis
- **Identify seasonal patterns** (winter vs. summer pricing)
- **Visualize trends** and forecasts

---

## Files in This Project

### 1. **Nat_Gas.csv** (Input Data)
- Monthly natural gas prices from Oct 31, 2020 to Sep 30, 2024
- 48 data points representing month-end prices

### 2. **gas_estimator.py** (Core Module)
Reusable Python class for price estimation. Features:
- `GasPriceEstimator`: Main class
- `estimate_price(date)`: Get price for any date
- `get_stats()`: Summary statistics
- `get_seasonal_pattern()`: Monthly averages

**Usage:**
```python
from gas_estimator import GasPriceEstimator
from datetime import datetime

estimator = GasPriceEstimator('Nat_Gas.csv')

# Estimate price using datetime
price = estimator.estimate_price(datetime(2025, 6, 30))

# Or use string format
price = estimator.estimate_price('2025-06-30')

print(f"Estimated price: ${price:.2f}")
```

### 3. **gas_price_analysis_core.py** (Complete Analysis)
Standalone script that performs full analysis without visualization:
- Loads data
- Statistical summary
- Seasonal analysis
- Trend calculation
- Historical + future price estimates
- 12-month extrapolation

**Run it:**
```bash
python gas_price_analysis_core.py
```

### 4. **gas_price_analysis.py** (Full Version)
Complete analysis with 4-panel visualization (requires matplotlib).

### 5. **visualize.py** (Visualization Only)
Generates the 4-panel analysis chart:
- Panel 1: Historical data with 12-month forecast
- Panel 2: Seasonal pattern by month
- Panel 3: Price distribution
- Panel 4: Trend line analysis

**Run it:**
```bash
python visualize.py
```

### 6. **quick_example.py** (Usage Demonstration)
Shows how to use the estimator module with various examples.

---

## Key Findings

### Price Statistics
| Metric | Value |
|--------|-------|
| Min Price | $9.84 |
| Max Price | $12.80 |
| Mean Price | $11.21 |
| Std Dev | $0.76 |

### Seasonal Pattern
- **Winter (Dec-Feb)**: Avg $11.73 (highest demand for heating)
- **Summer (Jun-Aug)**: Avg $10.81 (lowest demand)
- **Difference**: 8.5% higher in winter

### Trend
- **Slope**: +$0.47 per year (upward trend)
- Overall the market shows gradual price increase over time

### Monthly Breakdown
```
January:   $11.78  [Winter Peak]
February:  $11.70
March:     $11.78
April:     $11.18
May:       $10.79
June:      $10.70  [Summer Low]
July:      $10.90
August:    $10.82
September: $11.07
October:   $10.75
November:  $11.32
December:  $11.70
```

---

## 12-Month Price Forecast (Oct 2024 - Sep 2025)

| Month | Projected Price |
|-------|-----------------|
| Oct 2024 | $11.71 |
| Nov 2024 | $12.32 |
| Dec 2024 | $12.73 |
| **Jan 2025** | **$12.85** ← Peak |
| Feb 2025 | $12.81 |
| Mar 2025 | $12.92 |
| Apr 2025 | $12.36 |
| May 2025 | $12.01 |
| Jun 2025 | $11.96 |
| Jul 2025 | $12.20 |
| Aug 2025 | $12.17 |
| Sep 2025 | $12.45 |

---

## How It Works

### Algorithm Overview

The price estimation uses a **hybrid approach**:

1. **For Historical Dates** (Oct 2020 - Sep 2024):
   - Cubic spline interpolation for smooth estimates
   - Provides continuous price estimate between data points

2. **For Future Dates** (Oct 2024+):
   - Linear trend extrapolation (slope: +$0.47/year)
   - Seasonal adjustment based on historical monthly patterns
   - Formula: `Price = Trend + Seasonal_Adjustment`

### Example Calculations
```
Est. Jun 30, 2025:
  - Base trend price: $12.18
  - Seasonal adjustment (June): -$0.21 (below annual mean)
  - Final estimate: $11.97
```

---

## Visualization Output

The analysis generates **gas_price_analysis.png** with 4 panels:

**Panel 1: Historical + Forecast**
- Blue line: Actual historical prices
- Red dashed line: 12-month forecast
- Shows clear seasonal oscillations around upward trend

**Panel 2: Seasonal Pattern**
- Red bars: Winter months (higher)
- Blue bars: Summer months (lower)
- ~8.5% seasonal variation

**Panel 3: Price Distribution**
- Histogram of all prices
- Most prices cluster around $11-11.50
- Mean and median lines shown

**Panel 4: Trend Analysis**
- Scatter: Actual prices
- Red dashed: Linear trend line
- Shows +$0.47/year upward slope

---

## Usage Examples

### Example 1: Get Price for Specific Date
```python
from gas_estimator import GasPriceEstimator
from datetime import datetime

e = GasPriceEstimator('Nat_Gas.csv')
price = e.estimate_price(datetime(2025, 12, 25))
print(f"Christmas 2025: ${price:.2f}")
# Output: Christmas 2025: $12.88
```

### Example 2: Find Min/Max in Next 12 Months
```python
from datetime import timedelta

prices = []
current = datetime(2024, 10, 1)
for _ in range(12):
    price = e.estimate_price(current)
    prices.append((current.date(), price))
    current += timedelta(days=30)

min_month = min(prices, key=lambda x: x[1])
max_month = max(prices, key=lambda x: x[1])

print(f"Cheapest: {min_month[0]} @ ${min_month[1]:.2f}")
print(f"Most Expensive: {max_month[0]} @ ${max_month[1]:.2f}")
```

### Example 3: Get Statistical Summary
```python
stats = e.get_stats()
print(f"Data Range: {stats['date_range']}")
print(f"Mean: ${stats['mean_price']:.2f}")
print(f"Std Dev: ${stats['std_price']:.2f}")
```

---

## Technical Details

### Dependencies
- **pandas**: Data loading and manipulation
- **numpy**: Numerical operations
- **scipy**: Cubic spline interpolation
- **scikit-learn**: Linear regression for trend
- **matplotlib**: Visualization (optional)

### Installation
```bash
pip install pandas numpy scipy scikit-learn matplotlib
```

### Model Limitations
1. **Simple trend**: Linear extrapolation assumes constant upward trend
2. **No external factors**: Doesn't account for geopolitical events, supply shocks
3. **Seasonal pattern**: Uses 4-year historical average (may change)
4. **Limited extrapolation**: Only accurate for ~1 year into future

---

## Future Enhancements

Possible improvements:
- [ ] Add ARIMA/seasonal decomposition for better forecasting
- [ ] Include external factors (demand indices, supply reports)
- [ ] Machine learning model (Random Forest, XGBoost)
- [ ] Confidence intervals for predictions
- [ ] Interactive web dashboard
- [ ] Real-time data updates

---

## Contact & Questions

For questions about this analysis, refer to the main scripts:
- Core analysis: `gas_price_analysis_core.py`
- Usage examples: `quick_example.py`
- Module documentation: `gas_estimator.py`

---

**Generated**: March 21, 2026  
**Data Range**: Oct 31, 2020 - Sep 30, 2024  
**Analysis Method**: Cubic interpolation + Linear trend extrapolation
