"""
Time-Based Regression (TBR) Analysis for Causal Inference.

This module provides a comprehensive implementation of Time-Based Regression
methodology for measuring causal effects in treatment/control experiments.
TBR enables rigorous statistical analysis of intervention effects in time
series data with proper uncertainty quantification and credible intervals.

The implementation is domain-agnostic and suitable for any field requiring
causal inference from time series experiments: marketing campaigns, medical
trials, product launches, policy interventions, and A/B testing.

Key Features
------------
- Causal inference: Measure treatment effects with statistical rigor
- Domain-agnostic: Works with any time series treatment/control data
- Uncertainty quantification: Proper variance estimation and credible intervals
- Flexible time handling: Supports datetime, integer, and float time columns
- Complete methodology: Full mathematical implementation of TBR formulas

Examples
--------
>>> import pandas as pd
>>> import numpy as np
>>> from tbr.functional.tbr_functions import perform_tbr_analysis
>>>
>>> # Create time series data (control vs test groups)
>>> rng = np.random.default_rng(42)
>>> data = pd.DataFrame({
...     'date': pd.date_range('2023-01-01', periods=90),
...     'control': rng.normal(1000, 50, 90),  # Control group metric
...     'test': rng.normal(1020, 55, 90)      # Test group metric
... })
>>>
>>> # Analyze treatment effect (returns a single TBRResults object)
>>> results = perform_tbr_analysis(
...     data=data,
...     time_col='date',
...     control_col='control',
...     test_col='test',
...     pretest_start=pd.Timestamp('2023-01-01'),
...     test_start=pd.Timestamp('2023-02-15'),
...     test_end=pd.Timestamp('2023-03-01'),
...     level=0.80,
...     threshold=0.0
... )
>>>
>>> # Get treatment effect and credible interval
>>> print(f"Effect: {results.estimate:.2f}")
>>> print(f"80% CI: [{results.conf_int_lower:.2f}, {results.conf_int_upper:.2f}]")

Notes
-----
TBR fits a linear model on pre-treatment data: test = alpha + beta * control + epsilon
Then generates counterfactual predictions for the treatment period to estimate
causal effects with proper statistical uncertainty.

See perform_tbr_analysis() for detailed usage and additional examples.
"""

from typing import Dict, Union

import numpy as np
import pandas as pd

from tbr.core.results import TBRResults
from tbr.utils.preprocessing import split_time_series_by_periods
from tbr.utils.validation import (
    validate_column_distinctness,
    validate_metric_columns,
    validate_no_nulls,
    validate_no_reserved_column_conflicts,
    validate_period_data,
    validate_required_columns,
    validate_time_boundaries_type,
    validate_time_column_type,
    validate_time_periods,
)

# Export list for clean imports
__all__ = [
    "perform_tbr_analysis",
    "safe_int_conversion",
    "fit_tbr_regression_model",
    "calculate_sum_x_squared_deviations",
    "extract_sum_x_squared_deviations",
    "calculate_model_variance",
    "calculate_prediction_variance",
    "generate_counterfactual_predictions",
    "calculate_cumulative_standard_deviation",
    "compute_interval_estimate_and_ci",
    "create_tbr_summary",
    "create_incremental_tbr_summaries",
]


def calculate_sum_x_squared_deviations(x: np.ndarray) -> float:
    """
    Calculate sum of squared deviations from the mean.

    This function provides a wrapper around the core mathematical implementation
    for calculating sum of squared deviations, maintaining backward compatibility
    while following clean architecture principles.

    Parameters
    ----------
    x : np.ndarray
        Input array of values

    Returns
    -------
    float
        Sum of squared deviations from the mean

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> calculate_sum_x_squared_deviations(x)
    10.0
    """
    from tbr.core.regression import calculate_sum_squared_deviations

    return calculate_sum_squared_deviations(x)


def extract_sum_x_squared_deviations(var_beta: float, sigma: float) -> float:
    """
    Extract sum of squared deviations from regression variance parameters.

    This function provides a wrapper around the core mathematical implementation
    for extracting sum of squared deviations from model parameters, maintaining
    backward compatibility while following clean architecture principles.

    Parameters
    ----------
    var_beta : float
        Variance of the slope coefficient (β) from regression model
    sigma : float
        Residual standard deviation from regression model

    Returns
    -------
    float
        Sum of squared deviations: Σ(xi - x̄)²
    """
    from tbr.core.regression import extract_sum_squared_deviations_from_model

    return extract_sum_squared_deviations_from_model(var_beta, sigma)


def safe_int_conversion(value: float, param_name: str) -> int:
    """
    Safely convert float to int with validation for statistical parameters.

    This function provides a wrapper around the core mathematical implementation
    for safe integer conversion, maintaining backward compatibility while
    following clean architecture principles.

    Parameters
    ----------
    value : float
        Value to convert (should be very close to an integer)
    param_name : str
        Parameter name for error messages

    Returns
    -------
    int
        Rounded integer value

    Raises
    ------
    ValueError
        If value is not close to an integer (tolerance > 0.01)

    Examples
    --------
    >>> safe_int_conversion(43.0, "degrees_freedom")
    43
    >>> safe_int_conversion(43.999999999999, "degrees_freedom")
    44
    >>> safe_int_conversion(43.5, "degrees_freedom")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ValueError: degrees_freedom should be an integer, got 43.5...
    """
    from tbr.core.regression import convert_to_integer

    return convert_to_integer(value, param_name)


def fit_tbr_regression_model(
    learning_data: pd.DataFrame,
    control_col: str,
    test_col: str,
) -> Dict[str, float]:
    """
    Fit TBR regression model using OLS on pretest period.

    This function provides a wrapper around the core regression implementation,
    maintaining backward compatibility while following clean architecture principles.
    The model is trained exclusively on the pretest period to avoid contamination
    from treatment effects.

    Parameters
    ----------
    learning_data : pd.DataFrame
        Learning set data used for training the regression model
    control_col : str
        Name of the control group metric column
    test_col : str
        Name of the test group metric column

    Returns
    -------
    Dict[str, float]
        Dictionary containing regression parameters:
        - 'alpha': Intercept (α)
        - 'beta': Slope coefficient (β)
        - 'sigma': Residual standard deviation (σ)
        - 'var_alpha': Variance of intercept estimate
        - 'var_beta': Variance of slope estimate
        - 'cov_alpha_beta': Covariance between α and β estimates
        - 'degrees_freedom': Residual degrees of freedom
        - 'n_pretest': Number of pretest observations
        - 'pretest_x_mean': Mean of control values from pretest period (x̄)

    Raises
    ------
    ValueError
        If insufficient data, constant control values, or invalid regression results

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> # Example with learning data
    >>> learning_data = pd.DataFrame({
    ...     'control': np.random.normal(1000, 50, 30),
    ...     'test': np.random.normal(1020, 55, 30)
    ... })
    >>> model = fit_tbr_regression_model(learning_data, 'control', 'test')
    >>> print(f"Beta coefficient: {model['beta']:.3f}")
    """
    from tbr.core.regression import fit_regression_model

    return fit_regression_model(learning_data, control_col, test_col)


def calculate_model_variance(
    x_values: np.ndarray,
    pretest_x_mean: float,
    sigma: float,
    n_pretest: int,
    pretest_sum_x_squared_deviations: float,
) -> np.ndarray:
    """
    Calculate model variance for fitted values using TBR formula.

    Implements the TBR model variance formula for MODEL UNCERTAINTY ONLY:
    V[ŷ*] = σ² · (1/n + (x* - x̄)²/Σ(xi - x̄)²)

    This captures only the uncertainty in the fitted model, not the residual noise.
    For prediction variance which includes residual noise, use calculate_prediction_variance().

    Parameters
    ----------
    x_values : np.ndarray
        Control values (predictor variable x) from the test period (prediction targets)
    pretest_x_mean : float
        Mean of control values from pretest period (x̄)
    sigma : float
        Residual standard deviation from the model prediction over the pretest period (σ)
    n_pretest : int
        Number of observations in pretest period
    pretest_sum_x_squared_deviations : float
        Sum of squared deviations from pretest period: Σ(xi - x̄)²

    Returns
    -------
    np.ndarray
        Model variances for each x value (model uncertainty only)

    Examples
    --------
    >>> import numpy as np
    >>> # Calculate sum of squared deviations directly for maximum precision
    >>> x_vals = np.array([100, 110, 120])
    >>> sum_sq_dev = calculate_sum_x_squared_deviations(x_vals)
    >>> variances = calculate_model_variance(
    ...     x_vals, pretest_x_mean=110, sigma=10, n_pretest=30,
    ...     pretest_sum_x_squared_deviations=sum_sq_dev
    ... )
    >>> print(f"Model variances: {variances}")
    """
    from tbr.core.regression import (
        calculate_model_variance as _calculate_model_variance,
    )

    return _calculate_model_variance(
        x_values=x_values,
        pretest_x_mean=pretest_x_mean,
        sigma=sigma,
        n_pretest=n_pretest,
        pretest_sum_x_squared_deviations=pretest_sum_x_squared_deviations,
    )


def calculate_prediction_variance(
    model_variances: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """
    Calculate prediction variance by adding residual noise to model uncertainty.

    Implements the TBR prediction variance formula:
    V[y*] = σ² + V[ŷ*]

    This function adds the residual variance (σ²) to the model variances
    to get the total prediction variance including both model uncertainty
    and residual noise.

    Parameters
    ----------
    model_variances : np.ndarray
        Model variances from calculate_model_variance() (model uncertainty only)
    sigma : float
        Residual standard deviation from the model prediction over the learning set (σ)

    Returns
    -------
    np.ndarray
        Prediction variances (model uncertainty + residual noise)

    Examples
    --------
    >>> import numpy as np
    >>> # First calculate model variances
    >>> x_vals = np.array([100, 110, 120])
    >>> sum_sq_dev = calculate_sum_x_squared_deviations(x_vals)
    >>> model_vars = calculate_model_variance(
    ...     x_vals, pretest_x_mean=110, sigma=10, n_pretest=30,
    ...     pretest_sum_x_squared_deviations=sum_sq_dev
    ... )
    >>> # Then add residual variance
    >>> pred_vars = calculate_prediction_variance(model_vars, sigma=10)
    >>> print(f"Prediction variances: {pred_vars}")
    """
    from tbr.core.regression import (
        calculate_prediction_variance as _calculate_prediction_variance,
    )

    return _calculate_prediction_variance(
        model_variances=model_variances,
        sigma=sigma,
    )


def generate_counterfactual_predictions(
    alpha: float,
    beta: float,
    sigma: float,
    pretest_x_mean: float,
    n_pretest: int,
    pretest_sum_x_squared_deviations: float,
    test_period_data: pd.DataFrame,
    control_col: str,
    time_col: str,
) -> pd.DataFrame:
    r"""
    Generate counterfactual predictions and prediction uncertainties for TBR test period.

    This function provides a wrapper around the core prediction implementation,
    maintaining backward compatibility while following clean architecture principles.
    Creates counterfactual predictions using the fitted regression model and calculates
    their prediction standard deviations.

    Parameters
    ----------
    alpha : float
        Regression intercept coefficient (α)
    beta : float
        Regression slope coefficient (β)
    sigma : float
        Residual standard deviation from the model prediction over the pretest period (σ)
    pretest_x_mean : float
        Mean of control values from pretest period (x̄)
    n_pretest : int
        Number of observations in pretest period
    pretest_sum_x_squared_deviations : float
        Sum of squared deviations from pretest period: Σ(xi - x̄)²
        Must be calculated from the same pretest data used to fit the regression model.
    test_period_data : pd.DataFrame
        Test period data containing control values and time column
    control_col : str
        Name of control column
    time_col : str
        Name of the time column

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: time column, control, pred, predsd where:
        - pred: counterfactual predictions (ŷ*)
        - predsd: prediction standard deviations including model uncertainty and residual noise

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> test_data = pd.DataFrame({
    ...     'date': pd.date_range('2023-02-15', periods=14),
    ...     'control': np.random.normal(1000, 50, 14)
    ... })
    >>> # Calculate sum_x_squared_deviations from pretest data
    >>> pretest_control = np.random.normal(1000, 50, 45)
    >>> sum_sq_dev = calculate_sum_x_squared_deviations(pretest_control)
    >>> predictions = generate_counterfactual_predictions(
    ...     alpha=50, beta=0.95, sigma=25, pretest_x_mean=1000, n_pretest=45,
    ...     pretest_sum_x_squared_deviations=sum_sq_dev,
    ...     test_period_data=test_data, control_col='control', time_col='date'
    ... )
    >>> print(f"Predictions shape: {predictions.shape}")
    """
    from tbr.core.prediction import (
        generate_counterfactual_predictions as _generate_counterfactual_predictions,
    )

    return _generate_counterfactual_predictions(
        alpha=alpha,
        beta=beta,
        sigma=sigma,
        pretest_x_mean=pretest_x_mean,
        n_pretest=n_pretest,
        pretest_sum_x_squared_deviations=pretest_sum_x_squared_deviations,
        test_period_data=test_period_data,
        control_col=control_col,
        time_col=time_col,
    )


def calculate_cumulative_standard_deviation(
    test_x_values: np.ndarray,
    sigma: float,
    var_alpha: float,
    var_beta: float,
    cov_alpha_beta: float,
) -> np.ndarray:
    """
    Calculate standard deviation of cumulative causal effect for TBR test period.

    Implements the TBR formula for cumulative effect variance:
    V[Δr(T)] = T · σ² + T² · v
    where v = Var(α̂) + 2·x̄_T·Cov(α̂,β̂) + x̄_T²·Var(β̂)

    This calculates the uncertainty in cumulative treatment effects as they
    accumulate over time during the test period.

    Parameters
    ----------
    test_x_values : np.ndarray
        Control values during test period
    sigma : float
        Residual standard deviation from the model prediction over the learning set (σ)
    var_alpha : float
        Variance of intercept estimate (α)
    var_beta : float
        Variance of slope estimate (β)
    cov_alpha_beta : float
        Covariance between intercept and slope estimates

    Returns
    -------
    np.ndarray
        Cumulative standard deviations for each time point in test period

    Examples
    --------
    >>> import numpy as np
    >>> x_vals = np.array([1000, 1020, 1010, 1030])
    >>> cumsd = calculate_cumulative_standard_deviation(
    ...     x_vals, sigma=25, var_alpha=100, var_beta=0.001,
    ...     cov_alpha_beta=-0.05
    ... )
    >>> print(f"Cumulative std devs: {cumsd}")
    """
    from tbr.core.prediction import (
        calculate_cumulative_standard_deviation as _calculate_cumulative_standard_deviation,
    )

    return _calculate_cumulative_standard_deviation(
        test_x_values=test_x_values,
        sigma=sigma,
        var_alpha=var_alpha,
        var_beta=var_beta,
        cov_alpha_beta=cov_alpha_beta,
    )


def compute_interval_estimate_and_ci(
    tbr_df: pd.DataFrame,
    tbr_summary: pd.DataFrame,
    start_position: int,
    end_position: int,
    ci_level: float,
) -> Dict[str, float]:
    r"""
    Compute a subinterval effect estimate and credible interval.

    Bounds are inclusive one-based positions among rows with ``period == 1``.

    Parameters
    ----------
    tbr_df : pd.DataFrame
        TBR output containing ``period``, ``y``, ``x``, and ``pred``.
        Test rows must already be in the intended observation order.
    tbr_summary : pd.DataFrame
        Non-empty summary containing ``sigma``, ``t_dist_df`` (Student-t
        regression degrees of freedom :math:`\nu`), ``var_alpha``,
        ``var_beta``, and ``alpha_beta_cov`` (covariance of the intercept and
        slope estimates); values are read from its last row.
    start_position : int
        Requested one-based start :math:`a`; not validated by this helper.
    end_position : int
        Requested inclusive one-based end :math:`b`; not validated by this
        helper.
    ci_level : float
        Credibility level. This direct helper does not validate its range.

    Returns
    -------
    Dict[str, float]
        Mapping with these stable keys:

        ``estimate`` : floating-point scalar
            Cumulative effect :math:`\Delta(a,b)`.
        ``se`` : floating-point scalar
            Standard error :math:`\sqrt{\mathbb{V}[\Delta(a,b)]}`.
        ``precision`` : floating-point scalar
            Credible-interval half-width.
        ``lower`` : floating-point scalar
            Lower credible bound.
        ``upper`` : floating-point scalar
            Upper credible bound.

    Raises
    ------
    KeyError
        If a required input column is absent.
    IndexError
        If ``tbr_summary`` has no rows.

    Examples
    --------
    >>> import pandas as pd
    >>> from tbr import compute_interval_estimate_and_ci
    >>> tbr_df = pd.DataFrame(
    ...     {
    ...         "period": [1, 1],
    ...         "y": [110.0, 115.0],
    ...         "x": [100.0, 103.0],
    ...         "pred": [105.0, 108.0],
    ...     }
    ... )
    >>> tbr_summary = pd.DataFrame(
    ...     {
    ...         "sigma": [3.0],
    ...         "t_dist_df": [20],
    ...         "var_alpha": [4.0],
    ...         "var_beta": [0.0004],
    ...         "alpha_beta_cov": [-0.03],
    ...     }
    ... )
    >>> result = compute_interval_estimate_and_ci(
    ...     tbr_df, tbr_summary,
    ...     start_position=1, end_position=2, ci_level=0.80
    ... )
    >>> print(f"Effect estimate: {result['estimate']:.2f}")
    >>> print(f"80% credible interval: [{result['lower']:.2f}, {result['upper']:.2f}]")
    """
    from tbr.core.prediction import (
        compute_interval_estimate_and_ci as _compute_interval_estimate_and_ci,
    )

    return _compute_interval_estimate_and_ci(
        tbr_df=tbr_df,
        tbr_summary=tbr_summary,
        start_position=start_position,
        end_position=end_position,
        ci_level=ci_level,
    )


def create_tbr_summary(
    tbr_dataframe: pd.DataFrame,
    alpha: float,
    beta: float,
    sigma: float,
    var_alpha: float,
    var_beta: float,
    cov_alpha_beta: float,
    degrees_freedom: int,
    level: float,
    threshold: float,
) -> pd.DataFrame:
    r"""
    Create a single-row TBR summary.

    Parameters
    ----------
    tbr_dataframe : pd.DataFrame
        TBR output containing ``period``, ``cumdif``, and ``cumsd``. The last
        row with ``period == 1`` supplies the cumulative estimate and its
        standard error (Student-t scale).
    alpha : float
        Regression intercept, mapped to mathematical :math:`\beta_0`.
    beta : float
        Regression slope, mapped to mathematical :math:`\beta_1`.
    sigma : float
        Positive residual standard deviation :math:`\sigma`.
    var_alpha : float
        Variance of the intercept estimate.
    var_beta : float
        Variance of the slope estimate.
    cov_alpha_beta : float
        Covariance between intercept and slope estimates.
    degrees_freedom : int
        Positive regression degrees of freedom :math:`\nu`.
    level : float
        Credibility level in ``[0, 1]``.
    threshold : float
        Effect threshold for the posterior exceedance probability.

    Returns
    -------
    pd.DataFrame
        One row with these ``float64`` columns:

        ``estimate`` : ``float64``
            Final cumulative-effect estimate.
        ``precision`` : ``float64``
            Credible-interval half-width.
        ``lower`` : ``float64``
            Lower credible bound.
        ``upper`` : ``float64``
            Upper credible bound.
        ``se`` : ``float64``
            Final ``cumsd`` Student-t scale used as the standard error of the
            cumulative-effect estimate.
        ``level`` : ``float64``
            Credibility level.
        ``thres`` : ``float64``
            Effect threshold :math:`\theta` in
            :math:`P(\Delta(T)>\theta\mid\mathrm{data})`; equals input
            ``threshold``.
        ``prob`` : ``float64``
            Posterior threshold-exceedance probability.
        ``alpha`` : ``float64``
            Regression intercept :math:`\beta_0`.
        ``beta`` : ``float64``
            Regression slope :math:`\beta_1`.
        ``alpha_beta_cov`` : ``float64``
            Covariance of the intercept and slope estimates,
            :math:`\operatorname{Cov}(\hat{\beta}_0,\hat{\beta}_1)`; equals
            input ``cov_alpha_beta``.
        ``var_alpha`` : ``float64``
            Intercept-estimate variance.
        ``var_beta`` : ``float64``
            Slope-estimate variance.
        ``sigma`` : ``float64``
            Residual standard deviation.
        ``t_dist_df`` : ``float64``
            Student-t regression degrees of freedom :math:`\nu`; equals input
            ``degrees_freedom``.

    Raises
    ------
    ValueError
        If ``tbr_dataframe`` is empty or lacks ``period``, ``cumdif``, or
        ``cumsd``; ``level`` is outside ``[0, 1]``; ``degrees_freedom`` or
        ``sigma`` is not positive; no row has ``period == 1``; the final
        ``cumdif``, the final ``cumsd``, or ``threshold`` is not finite; or the
        final ``cumsd`` is negative.

    Examples
    --------
    >>> import pandas as pd
    >>> from tbr import create_tbr_summary
    >>> tbr_dataframe = pd.DataFrame(
    ...     {"period": [1, 1], "cumdif": [5.0, 8.0], "cumsd": [2.0, 3.0]}
    ... )
    >>> summary = create_tbr_summary(
    ...     tbr_dataframe, alpha=50, beta=0.95, sigma=25,
    ...     var_alpha=100, var_beta=0.001, cov_alpha_beta=-0.05,
    ...     degrees_freedom=43, level=0.80, threshold=0.0
    ... )
    >>> print(f"Effect estimate: {summary['estimate'].iloc[0]:.2f}")
    """
    from tbr.core.effects import create_tbr_summary as _create_tbr_summary

    return _create_tbr_summary(
        tbr_dataframe=tbr_dataframe,
        alpha=alpha,
        beta=beta,
        sigma=sigma,
        var_alpha=var_alpha,
        var_beta=var_beta,
        cov_alpha_beta=cov_alpha_beta,
        degrees_freedom=degrees_freedom,
        level=level,
        threshold=threshold,
    )


def create_incremental_tbr_summaries(
    tbr_dataframe: pd.DataFrame,
    alpha: float,
    beta: float,
    sigma: float,
    var_alpha: float,
    var_beta: float,
    cov_alpha_beta: float,
    degrees_freedom: int,
    level: float,
    threshold: float,
) -> pd.DataFrame:
    r"""
    Create one cumulative TBR summary per test observation.

    Test rows are consumed in input order. The helper reports cumulative
    estimates, intervals, and posterior probabilities; it does not define a
    stopping rule or a universal significance threshold.

    Parameters
    ----------
    tbr_dataframe : pd.DataFrame
        TBR output containing ``period``, ``cumdif``, and ``cumsd``.
    alpha : float
        Regression intercept :math:`\beta_0`.
    beta : float
        Regression slope :math:`\beta_1`.
    sigma : float
        Positive residual standard deviation :math:`\sigma`.
    var_alpha : float
        Variance of the intercept estimate.
    var_beta : float
        Variance of the slope estimate.
    cov_alpha_beta : float
        Covariance between intercept and slope estimates.
    degrees_freedom : int
        Positive regression degrees of freedom :math:`\nu`.
    level : float
        Credibility level in ``[0, 1]``.
    threshold : float
        Effect threshold for the posterior exceedance probability.

    Returns
    -------
    pd.DataFrame
        One row per cumulative test observation, with columns in the order
        below.

        ``test_position`` : integer
            One-based cumulative test-observation position, typically
            ``int64``.
        ``estimate`` : ``float64``
            Cumulative-effect estimate :math:`\hat{\Delta}(T)`.
        ``precision`` : ``float64``
            Credible-interval half-width.
        ``lower`` : ``float64``
            Lower credible bound.
        ``upper`` : ``float64``
            Upper credible bound.
        ``se`` : ``float64``
            Student-t scale used as the standard error of the cumulative-effect
            estimate.
        ``level`` : ``float64``
            Credibility level.
        ``thres`` : ``float64``
            Effect threshold :math:`\theta` in
            :math:`P(\Delta(T)>\theta\mid\mathrm{data})`; equals input
            ``threshold``.
        ``prob`` : ``float64``
            Posterior threshold-exceedance probability.
        ``alpha`` : ``float64``
            Regression intercept :math:`\beta_0`.
        ``beta`` : ``float64``
            Regression slope :math:`\beta_1`.
        ``alpha_beta_cov`` : ``float64``
            Covariance of the intercept and slope estimates,
            :math:`\operatorname{Cov}(\hat{\beta}_0,\hat{\beta}_1)`; equals
            input ``cov_alpha_beta``.
        ``var_alpha`` : ``float64``
            Intercept-estimate variance.
        ``var_beta`` : ``float64``
            Slope-estimate variance.
        ``sigma`` : ``float64``
            Residual standard deviation.
        ``t_dist_df`` : ``float64``
            Student-t regression degrees of freedom :math:`\nu`; equals input
            ``degrees_freedom``.

    Raises
    ------
    ValueError
        If ``tbr_dataframe`` is empty or lacks ``period``, ``cumdif``, or
        ``cumsd``; ``level`` is outside ``[0, 1]``; ``degrees_freedom`` or
        ``sigma`` is not positive; or no row has ``period == 1``.

    Examples
    --------
    >>> import pandas as pd
    >>> from tbr import create_incremental_tbr_summaries
    >>> tbr_dataframe = pd.DataFrame(
    ...     {"period": [1, 1, 1], "cumdif": [5.0, 8.0, 11.0], "cumsd": [2.0, 3.0, 4.0]}
    ... )
    >>> incremental_summaries = create_incremental_tbr_summaries(
    ...     tbr_dataframe, alpha=50, beta=0.95, sigma=25,
    ...     var_alpha=100, var_beta=0.001, cov_alpha_beta=-0.05,
    ...     degrees_freedom=43, level=0.80, threshold=0.0
    ... )
    >>> print(f"Position 1 effect: {incremental_summaries.iloc[0]['estimate']:.2f}")
    """
    from tbr.core.effects import (
        create_incremental_tbr_summaries as _create_incremental_tbr_summaries,
    )

    return _create_incremental_tbr_summaries(
        tbr_dataframe=tbr_dataframe,
        alpha=alpha,
        beta=beta,
        sigma=sigma,
        var_alpha=var_alpha,
        var_beta=var_beta,
        cov_alpha_beta=cov_alpha_beta,
        degrees_freedom=degrees_freedom,
        level=level,
        threshold=threshold,
    )


def perform_tbr_analysis(
    data: pd.DataFrame,
    time_col: str,
    control_col: str,
    test_col: str,
    pretest_start: Union[pd.Timestamp, int, float],
    test_start: Union[pd.Timestamp, int, float],
    test_end: Union[pd.Timestamp, int, float],
    level: float,
    threshold: float,
    test_end_inclusive: bool = False,
) -> TBRResults:
    r"""
    Execute the complete Time-Based Regression analysis pipeline.

    This is the main function that orchestrates the entire TBR analysis process
    for any treatment/control time series experiment. The input should be
    pre-aggregated time series data with control and test group metrics.

    Parameters
    ----------
    data : pd.DataFrame
        Non-empty pre-aggregated time-series data containing distinct time,
        control, and treatment/test columns. Required columns must be numeric
        where applicable and contain no nulls.
    time_col : str
        Name of the time column. Supported pandas-native dtypes are
        ``datetime64[ns]`` (including timezone-aware datetime), ``int64``, and
        ``float64``. Object dtypes, including Python date and datetime objects,
        are unsupported; convert date/time data with ``pd.to_datetime()``.
    control_col : str
        Name of the numeric control metric column containing :math:`x_t`.
    test_col : str
        Name of the numeric treatment/test metric column containing
        :math:`y_t`.
    pretest_start : Union[pd.Timestamp, int, float]
        Inclusive pretest start, with scalar type matching ``time_col``.
    test_start : Union[pd.Timestamp, int, float]
        Inclusive test start, with scalar type matching ``time_col``.
    test_end : Union[pd.Timestamp, int, float]
        Test end, with scalar type matching ``time_col``. Inclusivity is
        controlled by ``test_end_inclusive``.
    level : float
        Credibility level used for the returned credible intervals. The live
        functional path accepts values in the closed interval ``[0, 1]``;
        endpoints can produce degenerate or unbounded intervals.
    threshold : float
        Effect threshold :math:`\theta` used for
        :math:`P(\Delta(T)>\theta\mid\mathrm{data})`, where :math:`\Delta(T)`
        is the running cumulative sum through the first :math:`T` entries of
        the ordered test-row/time-point sequence and :math:`T` is one-based.
        The value is converted to ``float`` when summaries are built. It has no
        range restriction but must be finite.
    test_end_inclusive : bool, default False
        Whether to include the ``test_end`` boundary in the test period.
        ``False`` uses ``data < test_end``; ``True`` uses
        ``data <= test_end``. Use ``True`` when equal start and end boundary
        values should include that observation, and ``False`` for an exclusive
        end boundary. The behavior is consistent for ``datetime64[ns]``,
        ``int64``, and ``float64`` time columns.

    Returns
    -------
    TBRResults
        Comprehensive analysis output. See
        :class:`tbr.core.results.TBRResults`.

    Raises
    ------
    TypeError
        If ``level`` cannot be compared with numeric interval bounds or
        ``threshold`` does not support the numeric posterior calculation.
    ValueError
        If data is empty; required columns are missing, duplicated by role, or
        use reserved output names; the time dtype or boundary types are
        unsupported; boundaries are misordered; required values are null;
        metric columns are nonnumeric; pretest or test periods are empty;
        ``level`` is outside ``[0, 1]``; ``threshold`` is non-finite; or
        pretest data cannot support a finite, nondegenerate regression.

    Notes
    -----
    This pipeline follows the methodology described in the
    :doc:`mathematical methodology guide </mathematical_methodology>`: fit the
    pretest-period regression model, generate counterfactual predictions for
    the test period, estimate cumulative treatment effects, and compute
    Student's :math:`t` credible intervals and posterior probabilities.

    Selected result interfaces are:

    ``estimate`` : float
        Final cumulative effect.
    ``conf_int_lower`` : float
        Lower credible bound.
    ``conf_int_upper`` : float
        Upper credible bound.
    ``pvalue`` : float
        Posterior probability :math:`P(\Delta(T)>\theta\mid\mathrm{data})` that
        the cumulative effect exceeds the threshold :math:`\theta`. Despite its
        name, this is not a frequentist p-value.
    ``predictions`` : pd.Series
        Time-indexed counterfactual predictions.
    ``effects`` : pd.Series
        Time-indexed pointwise effects.
    ``cumulative_effect`` : pd.Series
        Time-indexed :math:`\Delta(T)`, the running cumulative sum through the
        first :math:`T` ordered test rows or time points, with :math:`T`
        counted from one.
    ``summary()`` : pd.DataFrame
        Incremental summary copy with the complete schema documented on
        :class:`tbr.core.results.TBRResults`.
    ``tbr_dataframe()`` : pd.DataFrame
        Comprehensive TBR-output copy.
    ``conf_int()`` : pd.DataFrame
        Single-row credible-interval copy.

    Examples
    --------
    Basic usage with marketing campaign data:

    >>> import pandas as pd
    >>> import numpy as np
    >>> from tbr import perform_tbr_analysis
    >>>
    >>> # Create sample time series data with datetime64[ns] (pandas native)
    >>> rng = np.random.default_rng(42)
    >>> dates = pd.date_range('2023-01-01', periods=90)
    >>> data = pd.DataFrame({
    ...     'date': dates,
    ...     'control': rng.normal(1000, 50, 90),
    ...     'test': rng.normal(1020, 55, 90)
    ... })
    >>>
    >>> # Run TBR analysis - returns TBRResults object
    >>> results = perform_tbr_analysis(
    ...     data=data,
    ...     time_col='date',
    ...     control_col='control',
    ...     test_col='test',
    ...     pretest_start=pd.Timestamp('2023-01-01'),
    ...     test_start=pd.Timestamp('2023-02-15'),
    ...     test_end=pd.Timestamp('2023-03-01'),
    ...     test_end_inclusive=False,  # Exclusive: up to but not including 2023-03-01
    ...     level=0.80,
    ...     threshold=0.0
    ... )
    >>>
    >>> # Access results via clean property interface
    >>> print(f"Effect: {results.estimate:.2f}")
    >>> print(
    ...     f"80% credible interval: "
    ...     f"[{results.conf_int_lower:.2f}, {results.conf_int_upper:.2f}]"
    ... )
    >>> print(f"Posterior prob > threshold: {results.pvalue:.3f}")
    >>>
    >>> # Check whether the credible interval is entirely above zero
    >>> interval_positive = results.conf_int_lower > 0
    >>> print(f"Credible interval entirely positive: {interval_positive}")
    >>>
    >>> # Access time series (all indexed by date)
    >>> results.cumulative_effect.plot(title='Cumulative Treatment Effect')  # doctest: +SKIP
    >>> print(results.effects.describe())
    >>>
    >>> # Get incremental summary table
    >>> incremental_summary = results.summary()
    >>> print(incremental_summary.tail())
    >>>
    >>> # Get comprehensive TBR dataframe
    >>> tbr_df = results.tbr_dataframe()
    >>> tbr_df.to_csv('tbr_results.csv', index=False)  # doctest: +SKIP

    Integer time example (hours since start):

    >>> # Integer time column example
    >>> rng = np.random.default_rng(123)
    >>> hourly_data = pd.DataFrame({
    ...     'hour': range(1, 49),  # Hours 1-48
    ...     'control': rng.normal(500, 25, 48),
    ...     'test': rng.normal(520, 30, 48)
    ... })
    >>>
    >>> results = perform_tbr_analysis(
    ...     data=hourly_data,
    ...     time_col='hour',
    ...     control_col='control',
    ...     test_col='test',
    ...     pretest_start=1,
    ...     test_start=25,
    ...     test_end=25,  # Same-hour analysis
    ...     test_end_inclusive=True,  # Include hour 25
    ...     level=0.80,
    ...     threshold=0.0
    ... )
    >>> print(f"Hourly effect: {results.estimate:.2f}")

    Medical trial example:

    >>> # Medical trial data with integer time (days since start)
    >>> rng = np.random.default_rng(456)
    >>> medical_data = pd.DataFrame({
    ...     'day': range(1, 121),  # Days 1-120
    ...     'control_recovery_rate': rng.normal(0.75, 0.05, 120),
    ...     'treatment_recovery_rate': rng.normal(0.82, 0.06, 120)
    ... })
    >>>
    >>> results = perform_tbr_analysis(
    ...     data=medical_data,
    ...     time_col='day',
    ...     control_col='control_recovery_rate',
    ...     test_col='treatment_recovery_rate',
    ...     pretest_start=1,
    ...     test_start=60,
    ...     test_end=90,
    ...     test_end_inclusive=False,  # Days 60-89 (exclusive end)
    ...     level=0.95,
    ...     threshold=0.05  # 5% improvement threshold
    ... )
    >>> print(f"Treatment improvement: {results.estimate:.3f}")
    """
    # Input validation
    if data.empty:
        raise ValueError("Input data cannot be empty")

    required_cols = [time_col, control_col, test_col]
    validate_required_columns(data, required_cols, "data")

    # NEW: Validate column distinctness (prevent same column used for multiple purposes)
    validate_column_distinctness(time_col, control_col, test_col)

    # NEW: Validate no conflicts with reserved output column names
    validate_no_reserved_column_conflicts(data, time_col, control_col, test_col)

    validate_time_column_type(data, time_col, "data")

    validate_time_boundaries_type(
        pretest_start, test_start, test_end, data[time_col].dtype
    )

    validate_time_periods(pretest_start, test_start, test_end, test_end_inclusive)

    validate_no_nulls(data, required_cols, "data")

    validate_metric_columns(data, control_col, test_col)

    # Step 1: Split data by periods
    (
        baseline_data,
        pretest_data,
        test_data,
        cooldown_data,
    ) = split_time_series_by_periods(
        aggregated_data=data,
        time_col=time_col,
        pretest_start=pretest_start,
        test_start=test_start,
        test_end=test_end,
        test_end_inclusive=test_end_inclusive,
    )

    validate_period_data(pretest_data, test_data)

    # Step 2: Fit the TBR regression model on learning data
    model_params = fit_tbr_regression_model(
        learning_data=pretest_data,
        control_col=control_col,
        test_col=test_col,
    )

    # Step 3: Create and return TBRResults object
    # TBRResults encapsulates all analysis outputs with clean property-based access
    return TBRResults(
        _data=data,
        time_col=time_col,
        control_col=control_col,
        test_col=test_col,
        model_params=model_params,
        periods={
            "baseline": baseline_data,
            "pretest": pretest_data,
            "test": test_data,
            "cooldown": cooldown_data,
        },
        level=level,
        threshold=threshold,
    )
