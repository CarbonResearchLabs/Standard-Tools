# Standard Quant Tools

A Python library for quantitative research, portfolio construction and backtesting.
Analyze price series, compute indicators, model returns and risk, and test
strategies across equities, options and futures. Optional C++ kernels accelerate
numerical work. NumPy and Numba provide fallbacks.

## Installation

Use Python 3.10 or later in a virtual environment.

```bash
python -m pip install standard-quant-tools
```

## Try a moving average

This example runs locally without credentials or market data services.

```python
import pandas as pd
from standard_quant_tools.indicators import sma

close = pd.Series([100.0, 102.0, 101.0, 105.0, 106.0])
average = sma(close, period=3)
print(average.iloc[-1])  # 104.0
```

To inspect the selected numerical backend, run
`python -c "import standard_quant_tools as sqt; print(sqt.native_build_status())"`.
Use `sqt --help` to explore audit and replay commands.

## Optional integrations

- `python -m pip install "standard-quant-tools[databento]"` installs the Databento client.
  Live requests require an API key and the corresponding data entitlements.
- `python -m pip install "standard-quant-tools[polars]"` enables Polars interoperability.
- `python -m pip install "standard-quant-tools[mcp]"` installs the SDK for `sqt-mcp`.
  Use the `mcp-http` extra for the HTTP transport.

[Documentation](https://github.com/CarbonResearchLabs/Standard-Tools/tree/main/Documentation)
· [Source](https://github.com/CarbonResearchLabs/Standard-Tools)
· [Release notes](https://github.com/CarbonResearchLabs/Standard-Tools/blob/main/CHANGELOG.md)
· [Issues](https://github.com/CarbonResearchLabs/Standard-Tools/issues)
