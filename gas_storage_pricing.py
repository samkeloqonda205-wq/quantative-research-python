"""
Gas Storage Contract Pricing Model
===================================

This module provides a prototype pricing model for natural gas storage contracts.
The model calculates the net present value (NPV) of cash flows for a storage contract
with multiple injection and withdrawal dates.

Assumptions:
- No interest rates (NPV = sum of cash flows)
- No transport delays
- No market holidays/weekends/bank holidays
- Storage costs are per unit volume per day
- Contract is feasible (sufficient inventory for withdrawals)
"""

import pandas as pd
from datetime import datetime, timedelta
from typing import List, Union

def price_gas_storage_contract(
    injection_dates: List[Union[str, datetime]],
    withdrawal_dates: List[Union[str, datetime]],
    injection_prices: List[float],
    withdrawal_prices: List[float],
    injection_rate: float,
    withdrawal_rate: float,
    max_volume: float,
    storage_cost_per_unit_per_day: float
) -> float:
    """
    Calculate the value of a gas storage contract.

    Args:
        injection_dates: List of dates for gas injections (YYYY-MM-DD strings or datetime objects)
        withdrawal_dates: List of dates for gas withdrawals (YYYY-MM-DD strings or datetime objects)
        injection_prices: Purchase prices for gas on injection dates ($/unit)
        withdrawal_prices: Sale prices for gas on withdrawal dates ($/unit)
        injection_rate: Volume of gas injected per injection operation (units)
        withdrawal_rate: Volume of gas withdrawn per withdrawal operation (units)
        max_volume: Maximum storage capacity (units)
        storage_cost_per_unit_per_day: Daily storage cost per unit volume ($/unit/day)

    Returns:
        float: Net value of the contract (positive = profitable)

    Raises:
        ValueError: If input lists have mismatched lengths or invalid dates
    """

    # Validate inputs
    if len(injection_dates) != len(injection_prices):
        raise ValueError("injection_dates and injection_prices must have the same length")
    if len(withdrawal_dates) != len(withdrawal_prices):
        raise ValueError("withdrawal_dates and withdrawal_prices must have the same length")

    # Convert dates to datetime objects
    def to_datetime(d):
        if isinstance(d, str):
            return datetime.strptime(d, '%Y-%m-%d')
        return d

    injection_dates = [to_datetime(d) for d in injection_dates]
    withdrawal_dates = [to_datetime(d) for d in withdrawal_dates]

    # Create events list: (date, type, price, rate)
    # type: 'injection' or 'withdrawal'
    events = []
    for date, price in zip(injection_dates, injection_prices):
        events.append((date, 'injection', price, injection_rate))
    for date, price in zip(withdrawal_dates, withdrawal_prices):
        events.append((date, 'withdrawal', price, withdrawal_rate))

    # Sort events by date
    events.sort(key=lambda x: x[0])

    # Initialize
    inventory = 0.0
    total_value = 0.0
    last_date = None

    for date, event_type, price, rate in events:
        if last_date is not None:
            # Calculate storage costs between events
            days_between = (date - last_date).days
            if days_between > 0:
                storage_cost = storage_cost_per_unit_per_day * inventory * days_between
                total_value -= storage_cost

        if event_type == 'injection':
            # Inject gas (up to max capacity)
            volume_to_inject = min(rate, max_volume - inventory)
            if volume_to_inject > 0:
                inventory += volume_to_inject
                cost = price * volume_to_inject  # Cost to buy gas
                total_value -= cost
        elif event_type == 'withdrawal':
            # Withdraw gas (up to available inventory)
            volume_to_withdraw = min(rate, inventory)
            if volume_to_withdraw > 0:
                inventory -= volume_to_withdraw
                revenue = price * volume_to_withdraw  # Revenue from selling gas
                total_value += revenue

        last_date = date

    return total_value

# ==================== TEST CASES ====================

if __name__ == "__main__":
    print("=" * 70)
    print("GAS STORAGE CONTRACT PRICING MODEL - TEST CASES")
    print("=" * 70)

    # Test Case 1: Simple buy low, sell high
    print("\nTest Case 1: Buy in summer (low price), sell in winter (high price)")
    value1 = price_gas_storage_contract(
        injection_dates=['2024-07-01'],
        withdrawal_dates=['2024-12-01'],
        injection_prices=[3.0],  # Buy at $3/unit
        withdrawal_prices=[8.0],  # Sell at $8/unit
        injection_rate=1000,
        withdrawal_rate=1000,
        max_volume=2000,
        storage_cost_per_unit_per_day=0.01  # $0.01 per unit per day
    )
    print(f"Contract value: ${value1:.2f}")
    # Test Case 2: Multiple injections and withdrawals
    print("\nTest Case 2: Multiple operations")
    value2 = price_gas_storage_contract(
        injection_dates=['2024-06-01', '2024-07-01'],
        withdrawal_dates=['2024-11-01', '2024-12-01'],
        injection_prices=[2.8, 3.0],
        withdrawal_prices=[7.5, 8.2],
        injection_rate=800,
        withdrawal_rate=800,
        max_volume=2000,
        storage_cost_per_unit_per_day=0.005
    )
    print(f"Contract value: ${value2:.2f}")
    # Test Case 3: Unprofitable contract (high storage costs)
    print("\nTest Case 3: High storage costs make contract unprofitable")
    value3 = price_gas_storage_contract(
        injection_dates=['2024-07-01'],
        withdrawal_dates=['2024-12-01'],
        injection_prices=[4.0],
        withdrawal_prices=[4.5],
        injection_rate=1000,
        withdrawal_rate=1000,
        max_volume=2000,
        storage_cost_per_unit_per_day=0.1  # High storage cost
    )
    print(f"Contract value: ${value3:.2f}")
    # Test Case 4: Capacity constraint
    print("\nTest Case 4: Storage capacity limits injections")
    value4 = price_gas_storage_contract(
        injection_dates=['2024-06-01', '2024-07-01'],
        withdrawal_dates=['2024-12-01'],
        injection_prices=[3.0, 3.0],
        withdrawal_prices=[8.0],
        injection_rate=1500,  # Try to inject 1500 each time
        withdrawal_rate=2500,  # Withdraw 2500
        max_volume=2000,  # But max capacity is 2000
        storage_cost_per_unit_per_day=0.01
    )
    print(f"Contract value: ${value4:.2f}")
    print("\nNote: In test case 4, only 2000 units can be stored, so second injection is limited.")