# -*- coding: utf-8 -*-
"""
Market parameters, company DCF inputs, and repository paths.
Author: Bartosz Drobisz (WUEB / Hossa ProCapital)
"""
import pathlib

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"
DENSITY_DIR = FIGURES_DIR / "density"

for directory in (DATA_DIR, OUTPUTS_DIR, FIGURES_DIR, DENSITY_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Four GPW-listed companies across distinct sectors (Koyfin consensus & GPW filings as of 2026-09-04)
COMPANIES = {
    "LPP": {
        "name": "LPP S.A.",
        "ticker": "LPP",
        "yahoo_ticker": "LPP.WA",
        "shares_out": 1_858_708,
        "net_debt_m": 4_500.0,  # Net debt incl. IFRS 16 leases (PLN mn)
        "fcf_forecast_m": [1594.0, 2393.0, 3156.0, 3039.0, 3100.0],  # 2026E-2030E
        "terminal_g": 0.025,
        "tax_rate": 0.2107,
        "cost_of_debt": 0.065,
        "equity_weight": 0.80,
        "debt_weight": 0.20,
    },
    "CLN": {
        "name": "Celon Pharma S.A.",
        "ticker": "CLN",
        "yahoo_ticker": "CLN.WA",
        "shares_out": 53_911_500,
        "net_debt_m": 20.0,
        "fcf_forecast_m": [25.0, 45.0, 60.0, 75.0, 85.0],  # R&D commercialization path
        "terminal_g": 0.025,
        "tax_rate": 0.1900,
        "cost_of_debt": 0.065,
        "equity_weight": 0.95,
        "debt_weight": 0.05,
    },
    "CDR": {
        "name": "CD Projekt S.A.",
        "ticker": "CDR",
        "yahoo_ticker": "CDR.WA",
        "shares_out": 99_910_510,
        "net_debt_m": -1_100.0,  # Net cash position (PLN mn)
        "fcf_forecast_m": [-115.0, 123.0, 1788.0, 1791.0, 3642.0],  # Release cycle
        "terminal_g": 0.025,
        "tax_rate": 0.1000,  # IP Box effective tax rate
        "cost_of_debt": 0.060,
        "equity_weight": 0.95,
        "debt_weight": 0.05,
    },
    "KGH": {
        "name": "KGHM Polska Miedz S.A.",
        "ticker": "KGH",
        "yahoo_ticker": "KGH.WA",
        "shares_out": 200_000_000,
        "net_debt_m": 1_927.0,
        "fcf_forecast_m": [3868.0, 4265.0, 4277.0, 3716.0, 3612.0],
        "terminal_g": 0.025,
        "tax_rate": 0.2320,  # CIT + copper extraction tax impact
        "cost_of_debt": 0.065,
        "equity_weight": 0.80,
        "debt_weight": 0.20,
    },
}

# Market proxy: Beta ETF WIG20 TR (total return)
MARKET_TICKER = "ETFBW20TR.WA"

# Polish capital market inputs as of 2026-09-04
RISK_FREE_RATE = 0.06092       # Polish 10Y Treasury yield (10YPLY.B on Stooq = 6.092%)
EQUITY_RISK_PREMIUM = 0.0455   # Implied market risk premium (market-risk-premia.com = 4.55%)

# Monte Carlo simulation settings
MC_ITERATIONS = 10_000
RANDOM_SEED = 42
BOOTSTRAP_REPS = 250
