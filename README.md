# Beta residual distribution and DCF valuation uncertainty on the Warsaw Stock Exchange

Replication package for the research paper **"Wpływ postaci rozkładu reszt w estymacji współczynnika beta na niepewność wyceny DCF wybranych spółek z GPW"** (*Impact of residual distribution assumptions in CAPM beta estimation on DCF valuation uncertainty for selected Warsaw Stock Exchange equities*).

- **Author:** Bartosz Drobisz (Wroclaw University of Economics and Business) - ORCID: [0009-0008-2296-9791](https://orcid.org/0009-0008-2296-9791)
- **Publication status:** Submitted / forthcoming in *Debiuty Studenckie* (Wroclaw University of Economics and Business Publishing House, Open Access CC BY-SA 4.0 upon publication). Full paper link and DOI will be added once published.

> **Disclaimer:** Educational and analytical research project only. Nothing in this repository constitutes investment advice or a financial recommendation.

## Research question

Standard CAPM beta estimation relies on OLS, where a handful of extreme sessions can distort the slope estimate under heavy-tailed (leptokurtic) equity returns. This project measures how switching from Gaussian OLS (**Variant A**) to Student-t Maximum Likelihood Estimation (**Variant B**) shifts both the median implied share price and the dispersion (IQR and 90% interval) in a 10,000-iteration Monte Carlo FCFF DCF model across four GPW companies from distinct sectors: **LPP**, **Celon Pharma (CLN)**, **CD Projekt (CDR)**, and **KGHM (KGH)**.

## Key empirical results

Sample: 5 years of daily log-returns (`2021-09-06` to `2026-09-04`, 1,251 sessions, Stooq CSV) against the total-return market proxy `ETFBW20TR.WA`. Market inputs as of `2026-09-04`: `Rf = 6.092%` (Polish 10Y Treasury), `ERP = 4.55%` (implied MRP), terminal growth `g = 2.50%`.

### Econometric estimation (OLS vs Student-t MLE)

| Ticker | Beta OLS | SE OLS | SE OLS (HC3) | Beta MLE (t) | SE MLE (t) | df (nu) | Kurtosis | JB p-value | LR p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LPP** | 1.1350 | 0.0502 | 0.0992 | 0.9580 | 0.0354 | 2.75 | 66.00 | < 0.001 | < 0.001 |
| **CLN** | 0.4114 | 0.0515 | 0.0664 | 0.3326 | 0.0395 | 2.49 | 32.39 | < 0.001 | < 0.001 |
| **CDR** | 0.7239 | 0.0454 | 0.0493 | 0.6775 | 0.0396 | 3.62 | 6.49 | < 0.001 | < 0.001 |
| **KGH** | 1.1807 | 0.0429 | 0.0570 | 1.1585 | 0.0422 | 5.47 | 4.64 | < 0.001 | < 0.001 |

### Monte Carlo DCF valuation (10,000 iterations, seed = 42)

| Ticker | Median A (PLN) | Median B (PLN) | Median shift | IQR A (PLN) | IQR B (PLN) | IQR shift | 90% interval B (PLN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LPP** | 16,921.80 | 18,787.01 | +11.02% | 653.04 | 555.70 | -14.91% | [18,129.86; 19,473.92] |
| **CLN** | 24.58 | 26.38 | +7.33% | 1.50 | 1.32 | -11.67% | [24.86; 28.06] |
| **CDR** | 420.98 | 435.68 | +3.49% | 19.08 | 17.85 | -6.44% | [414.84; 458.04] |
| **KGH** | 213.95 | 216.15 | +1.03% | 5.88 | 5.95 | +1.28% | [209.13; 223.53] |

Across all four equities, normality of residuals is rejected (`JB p < 0.001`) and the Student-t specification improves fit (`LR p < 0.001`, lower AIC/BIC). The valuation shift scales with tail heaviness: LPP (`nu = 2.75`, kurtosis `66.00`) shows a `+11.02%` median increase and a `-14.91%` IQR compression, whereas KGHM (`nu = 5.47`, kurtosis `4.64`) acts as a near-symmetric control case (`+1.03%` median shift). Extended diagnostics in `outputs/diagnostics_extended.csv` also report ADF stationarity, ARCH-LM, Durbin-Watson, Dimson(-1..+1) nontrading bias checks, weekly/monthly interval regressions, and HC3 robust standard error sensitivity.

## Visual comparison

<p align="center">
  <img src="figures/boxplot_summary.png" width="850" alt="DCF valuation dispersion across all four GPW companies">
</p>

<p align="center">
  <img src="figures/density/density_lpp.png" width="48%" alt="LPP DCF valuation density">
  <img src="figures/density/density_cln.png" width="48%" alt="Celon Pharma DCF valuation density">
</p>
<p align="center">
  <img src="figures/density/density_cdr.png" width="48%" alt="CD Projekt DCF valuation density">
  <img src="figures/density/density_kgh.png" width="48%" alt="KGHM DCF valuation density">
</p>

## Repository layout

```text
.
├── data/                        # Local Stooq daily CSV files (2021-09-06 to 2026-09-04)
├── src/
│   ├── config.py                # Market parameters, DCF inputs, and directory paths
│   ├── data_loader.py           # Stooq CSV reader with Yahoo Finance API fallback
│   ├── econometrics.py          # OLS, Student-t MLE (L-BFGS-B + Hessian SE), JB, LR, ARCH-LM, ADF, Dimson, bootstrap
│   ├── dcf_simulation.py        # WACC, FCFF DCF formula, and 10,000-draw Monte Carlo engine
│   ├── visualizer.py            # 300 DPI monochrome KDE density and boxplot generators
│   └── main.py                  # Full end-to-end replication pipeline
├── outputs/
│   ├── dcf_valuation_model.xlsx # 6-sheet Excel model (CAPM inputs, 4 FCFF cascades, Monte Carlo summary)
│   ├── results_summary.csv      # Main regression and DCF summary table
│   └── diagnostics_extended.csv # ADF, ARCH-LM, Dimson, weekly/monthly intervals, and HC3 sensitivity
├── figures/
│   ├── boxplot_summary.png      # Combined dispersion plot (Variant A vs Variant B)
│   └── density/                 # Individual KDE valuation density plots per ticker
├── requirements.txt             # Python dependencies (numpy, pandas, scipy, statsmodels, matplotlib)
└── .gitignore
```

## How to reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python src/main.py
```

The script loads the local CSV files from `data/` (no internet connection needed), runs all regressions, diagnostics, and 10,000 Monte Carlo draws per company (`seed = 42`), regenerates all figures under `figures/`, and exports the CSV tables under `outputs/` (including the full 40,000-row `outputs/dcf_simulation_samples.csv` file, which is excluded from Git to keep the repository lightweight). Measured runtime on a local Windows machine is 79 seconds (dominated by paired MLE bootstrap replications).
