"""
Natural Gas Price Estimation Module
Provides tools to estimate historical and future natural gas prices
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from datetime import datetime

class GasPriceEstimator:
    """Estimate natural gas prices for any date using interpolation and extrapolation"""
    
    def __init__(self, csv_file='Nat_Gas.csv'):
        """
        Initialize the estimator with historical data
        
        Args:
            csv_file: Path to CSV file with columns 'Dates' and 'Prices'
        """
        self.df = pd.read_csv(csv_file)
        self.df['Dates'] = pd.to_datetime(self.df['Dates'])
        self.df = self.df.sort_values('Dates').reset_index(drop=True)
        
        # Setup for modeling
        self.start_date = self.df['Dates'].min()
        self.df['Days'] = (self.df['Dates'] - self.start_date).dt.days
        self.max_days = self.df['Days'].max()
        self.last_date = self.df['Dates'].max()
        
        # Extract month info for seasonal analysis
        self.df['Month'] = self.df['Dates'].dt.month
        self.monthly_avg = self.df.groupby('Month')['Prices'].mean()
        
        # Fit trend model
        X = self.df[['Days']].values
        y = self.df['Prices'].values
        self.trend_model = LinearRegression()
        self.trend_model.fit(X, y)
        
        # Create interpolation function
        self.interp_func = interp1d(
            self.df['Days'], self.df['Prices'],
            kind='cubic', bounds_error=False, fill_value='extrapolate'
        )
        
        # Store statistics
        self.mean_price = self.df['Prices'].mean()
    
    def estimate_price(self, target_date):
        """
        Estimate gas price for a given date
        
        Args:
            target_date: datetime object or string in format 'YYYY-MM-DD'
        
        Returns:
            float: Estimated price
        """
        if isinstance(target_date, str):
            target_date = datetime.strptime(target_date, '%Y-%m-%d')
        
        days_since_start = (target_date - self.start_date).days
        
        # Interpolation for historical data
        if days_since_start <= self.max_days:
            base_price = float(self.interp_func(days_since_start))
        else:
            # Trend extrapolation for future data
            base_price = float(self.trend_model.predict([[days_since_start]])[0])
        
        # Apply seasonal adjustment
        month = target_date.month
        seasonal_adj = 0
        if month in self.monthly_avg.index:
            seasonal_adj = self.monthly_avg[month] - self.mean_price
        
        estimated_price = base_price + seasonal_adj
        return max(estimated_price, 0)
    
    def get_stats(self):
        """Return summary statistics"""
        return {
            'date_range': (self.df['Dates'].min(), self.df['Dates'].max()),
            'min_price': self.df['Prices'].min(),
            'max_price': self.df['Prices'].max(),
            'mean_price': self.df['Prices'].mean(),
            'std_price': self.df['Prices'].std(),
            'data_points': len(self.df)
        }
    
    def get_seasonal_pattern(self):
        """Return average price by month"""
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        return {month_names[m-1]: self.monthly_avg.get(m, None) 
                for m in range(1, 13) if m in self.monthly_avg.index}


# Example usage
if __name__ == "__main__":
    estimator = GasPriceEstimator('Nat_Gas.csv')
    
    # Test estimates
    print("Example price estimates:")
    test_dates = ['2022-06-30', '2023-12-31', '2025-06-30', '2025-12-31']
    for date_str in test_dates:
        price = estimator.estimate_price(date_str)
        print(f"  {date_str}: ${price:.2f}")
