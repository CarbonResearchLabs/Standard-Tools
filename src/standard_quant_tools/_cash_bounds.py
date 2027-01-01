"""Shared input limits for dated cash flows and interest rate derivatives."""

#: The largest amount taken, a quadrillion in any currency. A larger one
#: is a unit mistake, and its square in a convexity sum would overflow.
MAX_ABS_AMOUNT = 1e15
#: A rate is a decimal, so 10 is 1,000%. A larger one is a percentage
#: passed where a decimal was meant.
MAX_ABS_RATE = 10.0
