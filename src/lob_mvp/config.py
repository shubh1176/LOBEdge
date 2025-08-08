from pathlib import Path

# Default configuration values for the MVP
DEFAULT_SYMBOL = "BTC/USDT"
DEFAULT_EXCHANGE_ID = "binance"
DEFAULT_DEPTH_LEVELS = 10
DEFAULT_FETCH_INTERVAL_S = 0.5
DEFAULT_DURATION_S = 120

OUTPUT_DIR = Path("outputs/lob_mvp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Feature/label defaults
DEFAULT_K_AHEAD = 5
DEFAULT_SHORT_ROLL_WINDOW = 20  # in snapshots

# Simulation defaults
DEFAULT_SLIPPAGE_BPS = 1.5
DEFAULT_FEE_BPS = 1.0
