# -*- coding: utf-8 -*-
"""
Main replication pipeline: data loading, OLS vs Student-t MLE beta estimation,
residual diagnostics, Monte Carlo DCF valuation, chart generation, and CSV export.
Author: Bartosz Drobisz (WUEB / Hossa ProCapital)
"""
import pathlib
import sys
from typing import Dict, Any
import pandas as pd
from scipy import stats

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import (
    BOOTSTRAP_REPS,
    COMPANIES,
    DENSITY_DIR,
    FIGURES_DIR,
    MARKET_TICKER,
    OUTPUTS_DIR,
    RANDOM_SEED,
)
from data_loader import prepare_market_dataset
from econometrics import (
    analyze_return_intervals,
    compute_dimson_beta,
    fit_ols_market_model,
    fit_student_t_mle,
    paired_bootstrap_delta_beta,
    run_adf_stationarity,
    run_normality_tests,
    run_residual_diagnostics,
)
from dcf_simulation import run_monte_carlo_dcf
from visualizer import plot_all_boxplots, plot_density_comparison


def evaluate_company(comp_key: str, comp_info: Dict[str, Any]) -> Dict[str, Any]:
    """Run econometric estimation, diagnostics, and Monte Carlo DCF for one company."""
    print(f"\n--- {comp_info['name']} ({comp_key}) ---")
    df = prepare_market_dataset(comp_info["yahoo_ticker"], MARKET_TICKER, years=5)
    r_comp = df["R_comp"].values
    r_mkt = df["R_mkt"].values
    print(f"  Daily log-return observations: {len(df)}")

    ols_res = fit_ols_market_model(r_comp, r_mkt)
    mle_res = fit_student_t_mle(r_comp, r_mkt)
    norm_tests = run_normality_tests(ols_res["residuals"])
    sim_res = run_monte_carlo_dcf(ols_res, mle_res, comp_info)

    # Boundary LR test (1/nu = 0 uses 0.5 * chi2(0) + 0.5 * chi2(1) mixture)
    lr_stat = 2.0 * (mle_res["log_likelihood"] - ols_res["log_likelihood"])
    lr_pvalue = float(0.5 * stats.chi2.sf(lr_stat, df=1))
    delta_aic = mle_res["aic"] - ols_res["aic"]
    delta_bic = mle_res["bic"] - ols_res["bic"]

    mle_init = [mle_res["alpha"], mle_res["beta"], mle_res["scale"], mle_res["df_nu"]]
    boot_res = paired_bootstrap_delta_beta(
        r_comp, r_mkt, mle_init=mle_init, n_boot=BOOTSTRAP_REPS, seed=RANDOM_SEED
    )

    diag_ols = run_residual_diagnostics(ols_res["residuals"], arch_lags=5)
    diag_mle = run_residual_diagnostics(mle_res["residuals"], arch_lags=5)
    adf_comp = run_adf_stationarity(r_comp)
    adf_mkt = run_adf_stationarity(r_mkt)
    dimson_beta = compute_dimson_beta(r_comp, r_mkt, lags=1, leads=1)
    interval_res = analyze_return_intervals(df.sort_index())

    sim_hc3 = run_monte_carlo_dcf(
        ols_res, mle_res, comp_info, se_norm_override=ols_res["se_beta_hc3"]
    )

    sum_norm = sim_res["summary_norm"]
    sum_stud = sim_res["summary_stud"]
    med_chg_pct = ((sum_stud["median_q50"] - sum_norm["median_q50"]) / sum_norm["median_q50"]) * 100.0
    iqr_chg_pct = ((sum_stud["iqr"] - sum_norm["iqr"]) / sum_norm["iqr"]) * 100.0
    range90_chg_pct = ((sum_stud["range_90pct"] - sum_norm["range_90pct"]) / sum_norm["range_90pct"]) * 100.0
    iqr_hc3_norm = sim_hc3["summary_norm"]["iqr"]
    iqr_hc3_chg_pct = ((sum_stud["iqr"] - iqr_hc3_norm) / iqr_hc3_norm) * 100.0

    print(
        f"  Beta OLS={ols_res['beta']:.4f} (SE={ols_res['se_beta']:.4f}) | "
        f"Beta MLE={mle_res['beta']:.4f} (SE={mle_res['se_beta']:.4f}, nu={mle_res['df_nu']:.2f})"
    )
    print(
        f"  DCF Median: A={sum_norm['median_q50']:.2f} PLN -> B={sum_stud['median_q50']:.2f} PLN ({med_chg_pct:+.2f}%), "
        f"IQR={iqr_chg_pct:+.2f}%"
    )

    summary_row = {
        "Ticker": comp_info["ticker"],
        "Company": comp_info["name"],
        "Beta_OLS": round(ols_res["beta"], 4),
        "SE_Beta_OLS": round(ols_res["se_beta"], 4),
        "SE_Beta_OLS_HC3": round(ols_res["se_beta_hc3"], 4),
        "Beta_MLE": round(mle_res["beta"], 4),
        "SE_Beta_MLE": round(mle_res["se_beta"], 4),
        "Delta_Beta": round(boot_res["delta_beta"], 4),
        "Boot_SE_Delta_Beta": round(boot_res["se_boot"], 4),
        "Boot_z_Delta_Beta": round(boot_res["z_boot"], 2),
        "Boot_p_Delta_Beta": round(boot_res["p_boot"], 4),
        "LR_stat": round(lr_stat, 1),
        "LR_pvalue": lr_pvalue,
        "Delta_AIC": round(delta_aic, 1),
        "Delta_BIC": round(delta_bic, 1),
        "df_nu": round(mle_res["df_nu"], 2),
        "Kurtosis": round(norm_tests["kurtosis"], 2),
        "JB_pvalue": norm_tests["jb_pvalue"],
        "DW_OLS": round(diag_ols["durbin_watson"], 2),
        "ARCH_LM_OLS": round(diag_ols["arch_lm"], 2),
        "ARCH_p_OLS": diag_ols["arch_pvalue"],
        "ARCH_LM_MLE": round(diag_mle["arch_lm"], 2),
        "ARCH_p_MLE": diag_mle["arch_pvalue"],
        "Median_Norm": round(sum_norm["median_q50"], 2),
        "Median_Stud": round(sum_stud["median_q50"], 2),
        "Median_Change_pct": round(med_chg_pct, 2),
        "IQR_Norm": round(sum_norm["iqr"], 2),
        "IQR_Stud": round(sum_stud["iqr"], 2),
        "IQR_Change_pct": round(iqr_chg_pct, 2),
        "Q5_Norm": round(sum_norm["q5"], 2),
        "Q5_Stud": round(sum_stud["q5"], 2),
        "Q95_Norm": round(sum_norm["q95"], 2),
        "Q95_Stud": round(sum_stud["q95"], 2),
        "Range90_Change_pct": round(range90_chg_pct, 2),
    }

    diag_row = {
        "Ticker": comp_info["ticker"],
        "ADF_stat_comp": round(adf_comp["adf_stat"], 2),
        "ADF_p_comp": adf_comp["adf_pvalue"],
        "ADF_stat_mkt": round(adf_mkt["adf_stat"], 2),
        "Zero_return_sessions_pct": round(interval_res["zero_return_pct"], 2),
        "AC1_comp": round(interval_res["ac1_comp"], 4),
        "AC1_mkt": round(interval_res["ac1_mkt"], 4),
        "Beta_Dimson_daily": round(dimson_beta, 4),
        "Beta_OLS_weekly": round(interval_res["beta_ols_weekly"], 4),
        "SE_OLS_weekly": round(interval_res["se_ols_weekly"], 4),
        "Beta_MLE_weekly": round(interval_res["beta_mle_weekly"], 4),
        "Kurtosis_weekly": round(interval_res["kurtosis_weekly"], 2),
        "Beta_OLS_monthly": round(interval_res["beta_ols_monthly"], 4),
        "SE_OLS_monthly": round(interval_res["se_ols_monthly"], 4),
        "Beta_MLE_monthly": round(interval_res["beta_mle_monthly"], 4),
        "nu_monthly": round(interval_res["nu_monthly"], 2),
        "Kurtosis_monthly": round(interval_res["kurtosis_monthly"], 2),
        "JB_p_monthly": round(interval_res["jb_pvalue_monthly"], 4),
        "IQR_Norm_HC3": round(iqr_hc3_norm, 2),
        "IQR_Change_HC3_pct": round(iqr_hc3_chg_pct, 2),
    }

    return {
        "info": comp_info,
        "sim": sim_res,
        "summary_row": summary_row,
        "diag_row": diag_row,
    }


def run_research_pipeline() -> Dict[str, Dict[str, Any]]:
    """Execute the full replication pipeline and export tables and figures."""
    print("=================================================================")
    print("Beta Residual Distribution & DCF Valuation Uncertainty (GPW)")
    print("=================================================================")

    all_results = {}
    summary_rows = []
    diag_rows = []
    sample_records = []

    for comp_key, comp_info in COMPANIES.items():
        res = evaluate_company(comp_key, comp_info)
        all_results[comp_key] = res
        summary_rows.append(res["summary_row"])
        diag_rows.append(res["diag_row"])

        sim = res["sim"]
        for i in range(len(sim["prices_norm"])):
            sample_records.append({
                "Iteration": i + 1,
                "Ticker": comp_info["ticker"],
                "Company": comp_info["name"],
                "Beta_Normal": sim["beta_samples_norm"][i],
                "Beta_Student_t": sim["beta_samples_stud"][i],
                "Valuation_Normal_PLN": sim["prices_norm"][i],
                "Valuation_Student_t_PLN": sim["prices_stud"][i],
            })

        plot_path = DENSITY_DIR / f"density_{comp_key.lower()}.png"
        plot_density_comparison(sim, comp_key, comp_info["name"], plot_path)

    plot_all_boxplots(all_results, FIGURES_DIR / "boxplot_summary.png")

    pd.DataFrame(summary_rows).to_csv(OUTPUTS_DIR / "results_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(diag_rows).to_csv(OUTPUTS_DIR / "diagnostics_extended.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sample_records).to_csv(
        OUTPUTS_DIR / "dcf_simulation_samples.csv", index=False, encoding="utf-8-sig"
    )

    print(f"\nExported tables to: {OUTPUTS_DIR}")
    print(f"Exported figures to: {FIGURES_DIR}")
    return all_results


if __name__ == "__main__":
    run_research_pipeline()
