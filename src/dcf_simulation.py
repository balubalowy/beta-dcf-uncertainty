# -*- coding: utf-8 -*-
"""
Moduł wyceny DCF i symulacji Monte Carlo (10 000 powtórzeń).
"""
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy import stats
try:
    from config import RISK_FREE_RATE, EQUITY_RISK_PREMIUM, MC_ITERATIONS, RANDOM_SEED
except ImportError:
    from .config import RISK_FREE_RATE, EQUITY_RISK_PREMIUM, MC_ITERATIONS, RANDOM_SEED


def calculate_wacc(beta_val: float, company_info: Dict[str, Any]) -> float:
    """
    Oblicza stopę WACC na podstawie zadanego parametru beta i struktury kapitału.
    r_e = Rf + beta * ERP
    WACC = (E/V) * r_e + (D/V) * Kd * (1 - T)
    """
    r_e = RISK_FREE_RATE + beta_val * EQUITY_RISK_PREMIUM
    cost_debt_after_tax = company_info["cost_of_debt"] * (1.0 - company_info["tax_rate"])
    
    wacc = (company_info["equity_weight"] * r_e + 
            company_info["debt_weight"] * cost_debt_after_tax)
    return wacc


def calculate_dcf_value(wacc_val: float, company_info: Dict[str, Any]) -> float:
    """
    Oblicza cenę jednej akcji metodą DCF FCFF przy zadanej stopie WACC.
    """
    g = company_info["terminal_g"]
    if wacc_val <= g + 0.005:
        # Zabezpieczenie numeryczne przed dzieleniem przez zero
        wacc_val = g + 0.005
        
    if "fcf_forecast_m" in company_info:
        fcf_list = company_info["fcf_forecast_m"]
        pv_fcff = sum(fcf / ((1.0 + wacc_val) ** t) for t, fcf in enumerate(fcf_list, start=1))
        last_fcf = fcf_list[-1]
        n_years = len(fcf_list)
    else:
        base_fcff = company_info["base_fcff_m"]
        growth_rates = company_info["growth_rates"]
        pv_fcff = 0.0
        current_fcff = base_fcff
        for t, rate in enumerate(growth_rates, start=1):
            current_fcff *= (1.0 + rate)
            pv_fcff += current_fcff / ((1.0 + wacc_val) ** t)
        last_fcf = current_fcff
        n_years = len(growth_rates)
        
    # 2. Wartość rezydualna (Terminal Value)
    tv = (last_fcf * (1.0 + g)) / (wacc_val - g)
    pv_tv = tv / ((1.0 + wacc_val) ** n_years)
    
    # 3. Wartość przedsiębiorstwa (EV) i wycena 1 akcji
    ev = pv_fcff + pv_tv
    equity_value_m = ev - company_info["net_debt_m"]
    
    # Cena na 1 akcję w PLN
    share_price = (equity_value_m * 1_000_000.0) / company_info["shares_out"]
    return float(max(share_price, 0.01))


def run_monte_carlo_dcf(
    ols_res: Dict[str, Any], 
    mle_res: Dict[str, Any], 
    company_info: Dict[str, Any], 
    n_sim: int = MC_ITERATIONS,
    seed: int = RANDOM_SEED,
    se_norm_override: float | None = None
) -> Dict[str, Any]:
    """
    Uruchamia 10 000 iteracji symulacji Monte Carlo dla Wariantu A (Normalny) i B (t-Student).
    """
    np.random.seed(seed)
    se_norm = ols_res["se_beta"] if se_norm_override is None else se_norm_override
    
    # Wariant A: losowanie beta z rozkładu normalnego
    beta_samples_norm = np.random.normal(
        loc=ols_res["beta"], 
        scale=se_norm, 
        size=n_sim
    )
    
    # Wariant B: losowanie beta z asymptotycznego rozkładu normalnego MLE
    # Zgodnie z asymptotyczną teorią estymacji największej wiarygodności:
    # beta_MLE ~ N(beta, SE(beta_MLE)^2)
    beta_samples_stud = np.random.normal(
        loc=mle_res["beta"], 
        scale=mle_res["se_beta"], 
        size=n_sim
    )
    
    # Wycena dla każdego wylosowanego scenariusza beta
    prices_norm = np.array([
        calculate_dcf_value(calculate_wacc(b, company_info), company_info) 
        for b in beta_samples_norm
    ])
    
    prices_stud = np.array([
        calculate_dcf_value(calculate_wacc(b, company_info), company_info) 
        for b in beta_samples_stud
    ])
    
    def summarize_vector(arr: np.ndarray) -> Dict[str, float]:
        q5, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median_q50": float(q50),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "q5": float(q5),
            "q95": float(q95),
            "range_90pct": float(q95 - q5)
        }
        
    return {
        "beta_samples_norm": beta_samples_norm,
        "beta_samples_stud": beta_samples_stud,
        "prices_norm": prices_norm,
        "prices_stud": prices_stud,
        "summary_norm": summarize_vector(prices_norm),
        "summary_stud": summarize_vector(prices_stud)
    }
