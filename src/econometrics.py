# -*- coding: utf-8 -*-
"""
Moduł ekonometryczny: estymacja OLS, estymacja MLE rozkładu t-Studenta, testy normalności i diagnostyka reszt.
"""
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


def fit_ols_market_model(r_comp: np.ndarray, r_mkt: np.ndarray) -> Dict[str, Any]:
    """
    Estymuje klasyczny model rynku metodą najmniejszych kwadratów (OLS/KMNK).
    Zwraca punktowe oszacowanie beta, alfa, błąd standardowy SE(beta) oraz reszty.
    """
    n = len(r_comp)
    x_mean = np.mean(r_mkt)
    y_mean = np.mean(r_comp)
    
    # Formuły analityczne MNK
    cov_xy = np.sum((r_mkt - x_mean) * (r_comp - y_mean))
    var_x = np.sum((r_mkt - x_mean) ** 2)
    
    beta_ols = cov_xy / var_x
    alpha_ols = y_mean - beta_ols * x_mean
    
    # Obliczenie reszt i błędu standardowego
    residuals = r_comp - (alpha_ols + beta_ols * r_mkt)
    s2 = np.sum(residuals ** 2) / (n - 2)
    se_beta = np.sqrt(s2 / var_x)
    r_squared = (cov_xy ** 2) / (var_x * np.sum((r_comp - y_mean) ** 2))
    
    sigma_ols = np.std(residuals)
    log_likelihood_ols = float(np.sum(stats.norm.logpdf(residuals, loc=0, scale=sigma_ols)))

    # Błąd odporny White'a (HC3) dla weryfikacji wrażliwości przy efekcie ARCH
    x_mat = np.column_stack([np.ones(n), r_mkt])
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    leverage = np.sum((x_mat @ xtx_inv) * x_mat, axis=1)
    scaled_e2 = (residuals / np.maximum(1.0 - leverage, 1e-8)) ** 2
    cov_hc3 = xtx_inv @ ((x_mat.T * scaled_e2) @ x_mat) @ xtx_inv
    se_beta_hc3 = float(np.sqrt(cov_hc3[1, 1]))

    # Kryteria informacyjne dla 3 parametrów (alpha, beta, sigma)
    aic = float(2 * 3 - 2.0 * log_likelihood_ols)
    bic = float(3 * np.log(n) - 2.0 * log_likelihood_ols)

    return {
        "alpha": alpha_ols,
        "beta": beta_ols,
        "se_beta": se_beta,
        "se_beta_hc3": se_beta_hc3,
        "residuals": residuals,
        "r_squared": r_squared,
        "log_likelihood": log_likelihood_ols,
        "aic": aic,
        "bic": bic,
        "n_obs": n
    }


def numeric_hessian(func, params: np.ndarray, rel_step: float = 1e-4) -> np.ndarray:
    """
    Hesjan funkcji skalarnej liczony różnicami centralnymi.
    """
    k = len(params)
    steps = np.maximum(np.abs(params) * rel_step, 1e-6)
    hess = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            shifts = []
            for si, sj in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                p = params.copy()
                p[i] += si * steps[i]
                p[j] += sj * steps[j]
                shifts.append(func(p))
            hess[i, j] = (shifts[0] - shifts[1] - shifts[2] + shifts[3]) / (4.0 * steps[i] * steps[j])
    return hess


def fit_student_t_mle(r_comp: np.ndarray, r_mkt: np.ndarray) -> Dict[str, Any]:
    """
    Estymuje model rynku z zaburzeniami t-Studenta metodą największej wiarygodności (MNW/MLE).
    Szacuje wektor parametrów [alpha, beta, scale (sigma), df (nu)].
    Błąd standardowy beta wyznaczany jest z odwróconego hesjanu ujemnej log-wiarygodności (informacja Fishera).
    """
    ols_res = fit_ols_market_model(r_comp, r_mkt)
    init_params = [ols_res["alpha"], ols_res["beta"], np.std(ols_res["residuals"]), 5.0]
    
    # Funkcja ujemnej log-wiarygodności
    def neg_log_likelihood(params):
        alpha, beta, scale, nu = params
        if scale <= 1e-6 or nu <= 2.01 or nu > 100.0:
            return 1e10
        res = r_comp - (alpha + beta * r_mkt)
        log_lik = np.sum(stats.t.logpdf(res / scale, df=nu) - np.log(scale))
        return -log_lik

    bounds = [(None, None), (None, None), (1e-5, None), (2.05, 100.0)]
    opt = minimize(neg_log_likelihood, init_params, bounds=bounds, method="L-BFGS-B")
    # Dopracowanie optymalizacji metodą Neldera-Meada eliminuje zatrzymanie L-BFGS-B przy starcie nu
    opt = minimize(neg_log_likelihood, opt.x, method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})
    
    alpha_mle, beta_mle, scale_mle, nu_mle = opt.x
    
    # Macierz kowariancji estymatorów MNW = odwrotność hesjanu ujemnej log-wiarygodności
    cov_mle = np.linalg.inv(numeric_hessian(neg_log_likelihood, np.array(opt.x)))
    se_beta_mle = float(np.sqrt(max(cov_mle[1, 1], 1e-8)))
    
    residuals_mle = r_comp - (alpha_mle + beta_mle * r_mkt)
    log_lik = -float(opt.fun)
    n = len(r_comp)
    # Kryteria informacyjne dla 4 parametrów (alpha, beta, scale, nu)
    aic = float(2 * 4 - 2.0 * log_lik)
    bic = float(4 * np.log(n) - 2.0 * log_lik)

    return {
        "alpha": alpha_mle,
        "beta": beta_mle,
        "se_beta": se_beta_mle,
        "scale": scale_mle,
        "df_nu": nu_mle,
        "residuals": residuals_mle,
        "log_likelihood": log_lik,
        "aic": aic,
        "bic": bic
    }


def run_normality_tests(residuals: np.ndarray) -> Dict[str, Any]:
    """
    Wykonuje testy Jarque-Bera i Shapiro-Wilka weryfikujące normalność rozkładu reszt.
    """
    jb_stat, jb_pvalue = stats.jarque_bera(residuals)
    sw_stat, sw_pvalue = stats.shapiro(residuals[:min(len(residuals), 5000)])
    skewness = stats.skew(residuals)
    kurtosis = stats.kurtosis(residuals, fisher=False) # Pearson kurtosis (normal = 3)
    
    return {
        "skewness": skewness,
        "kurtosis": kurtosis,
        "jb_stat": jb_stat,
        "jb_pvalue": jb_pvalue,
        "sw_stat": sw_stat,
        "sw_pvalue": sw_pvalue,
        "is_normal_rejected": bool(jb_pvalue < 0.05 or sw_pvalue < 0.05)
    }


def run_residual_diagnostics(residuals: np.ndarray, arch_lags: int = 5) -> Dict[str, float]:
    """
    Test Durbina-Watsona (autokorelacja I rzędu) oraz test ARCH-LM Engle'a
    (regresja pomocnicza e_t^2 na q opóźnień e_{t-l}^2, LM = n * R^2 ~ chi2(q)).
    """
    dw = float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2))
    
    e2 = residuals ** 2
    y_aux = e2[arch_lags:]
    lagged = [e2[arch_lags - lag:-lag] for lag in range(1, arch_lags + 1)]
    x_aux = np.column_stack([np.ones(len(y_aux))] + lagged)
    coef, *_ = np.linalg.lstsq(x_aux, y_aux, rcond=None)
    ss_res = np.sum((y_aux - x_aux @ coef) ** 2)
    r2_aux = 1.0 - ss_res / np.sum((y_aux - y_aux.mean()) ** 2)
    arch_lm = float(len(y_aux) * r2_aux)
    
    return {
        "durbin_watson": dw,
        "arch_lm": arch_lm,
        "arch_pvalue": float(stats.chi2.sf(arch_lm, arch_lags)),
        "arch_lags": arch_lags
    }


def run_adf_stationarity(series: np.ndarray) -> Dict[str, float]:
    """
    Weryfikuje stacjonarność szeregu zwrotów rozszerzonym testem Dickeya-Fullera (ADF).
    """
    import warnings
    from statsmodels.tsa.stattools import adfuller

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        adf_stat, adf_pvalue, used_lag, *_ = adfuller(series, regression="c")

    return {
        "adf_stat": float(adf_stat),
        "adf_pvalue": float(adf_pvalue),
        "used_lag": int(used_lag)
    }


def compute_dimson_beta(r_comp: np.ndarray, r_mkt: np.ndarray, lags: int = 1, leads: int = 1) -> float:
    """
    Oblicza współczynnik beta Dimsona (1979) sumujący nachylenia dla opóźnień i wyprzedzeń rynku.
    Koryguje obciążenie niesynchronicznego handlu (nontrading bias) na danych dziennych.
    """
    n = len(r_comp)
    end = n - leads
    y = r_comp[lags:end]
    cols = [np.ones(len(y))] + [r_mkt[lags + k:end + k] for k in range(-lags, leads + 1)]
    x_mat = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(x_mat, y, rcond=None)
    return float(np.sum(coef[1:]))


def paired_bootstrap_delta_beta(
    r_comp: np.ndarray,
    r_mkt: np.ndarray,
    mle_init: list[float],
    n_boot: int = 250,
    seed: int = 42
) -> Dict[str, float]:
    """
    Sparowany bootstrap dla różnicy estymatorów (beta_OLS - beta_MLE) na tej samej próbie.
    Zastępuje wadliwy w obecności ARCH klasyczny test Hausmana.
    """
    rng = np.random.default_rng(seed)
    n = len(r_comp)
    bounds = [(None, None), (None, None), (1e-5, None), (2.05, 100.0)]

    def fast_t_beta(rc_b: np.ndarray, rm_b: np.ndarray) -> float:
        def nll(params):
            a, b, s, nu = params
            if s <= 1e-6 or nu <= 2.01 or nu > 100.0:
                return 1e10
            res = rc_b - (a + b * rm_b)
            return float(-np.sum(stats.t.logpdf(res / s, df=nu) - np.log(s)))
        opt = minimize(nll, mle_init, bounds=bounds, method="L-BFGS-B")
        return float(opt.x[1])

    deltas = np.empty(n_boot)
    for b_idx in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rc_b = r_comp[idx]
        rm_b = r_mkt[idx]
        rm_c = rm_b - rm_b.mean()
        b_ols = float(np.dot(rm_c, rc_b - rc_b.mean()) / np.dot(rm_c, rm_c))
        deltas[b_idx] = b_ols - fast_t_beta(rc_b, rm_b)

    se_delta = float(np.std(deltas, ddof=1))
    delta_obs = float(fit_ols_market_model(r_comp, r_mkt)["beta"] - mle_init[1])
    z_stat = delta_obs / se_delta
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return {"delta_beta": delta_obs, "se_boot": se_delta, "z_boot": z_stat, "p_boot": p_val}


def analyze_return_intervals(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Porównuje estymatory beta i kurtozę reszt dla stóp dziennych, tygodniowych (W-FRI) i miesięcznych (ME).
    """
    rc = df["R_comp"].values
    rm = df["R_mkt"].values
    df_w = df[["R_comp", "R_mkt"]].resample("W-FRI").sum().dropna()
    df_m = df[["R_comp", "R_mkt"]].resample("ME").sum().dropna()

    ols_w = fit_ols_market_model(df_w["R_comp"].values, df_w["R_mkt"].values)
    mle_w = fit_student_t_mle(df_w["R_comp"].values, df_w["R_mkt"].values)
    nt_w = run_normality_tests(ols_w["residuals"])

    ols_m = fit_ols_market_model(df_m["R_comp"].values, df_m["R_mkt"].values)
    mle_m = fit_student_t_mle(df_m["R_comp"].values, df_m["R_mkt"].values)
    nt_m = run_normality_tests(ols_m["residuals"])

    return {
        "zero_return_pct": float(np.mean(rc == 0.0) * 100.0),
        "ac1_comp": float(np.corrcoef(rc[1:], rc[:-1])[0, 1]),
        "ac1_mkt": float(np.corrcoef(rm[1:], rm[:-1])[0, 1]),
        "n_weekly": int(len(df_w)),
        "beta_ols_weekly": float(ols_w["beta"]),
        "se_ols_weekly": float(ols_w["se_beta"]),
        "beta_mle_weekly": float(mle_w["beta"]),
        "kurtosis_weekly": float(nt_w["kurtosis"]),
        "n_monthly": int(len(df_m)),
        "beta_ols_monthly": float(ols_m["beta"]),
        "se_ols_monthly": float(ols_m["se_beta"]),
        "beta_mle_monthly": float(mle_m["beta"]),
        "nu_monthly": float(mle_m["df_nu"]),
        "kurtosis_monthly": float(nt_m["kurtosis"]),
        "jb_pvalue_monthly": float(nt_m["jb_pvalue"])
    }
