"""
Unit tests for TBR Analysis Subinterval Module.

This module provides unit tests for the subinterval analysis functionality,
ensuring mathematical accuracy and proper error handling.

Test Categories:
- Basic subinterval functionality and mathematical accuracy
- Multiple subinterval analysis capabilities
- Subinterval summary generation and formatting
- Input validation and error handling
- Edge cases and boundary conditions
- Backward compatibility with core implementations
- Integration with lazy loading system
- Module organization

The tests maintain 100% coverage and validate against the core
implementation to ensure mathematical consistency.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tbr import TBRAnalysis

# Import the module under test
from tbr.analysis.subinterval import (
    analyze_multiple_subintervals,
    compute_interval_estimate_and_ci,
    create_subinterval_summary,
    validate_subinterval_parameters,
)

# Import core implementation for cross-validation
from tbr.core.effects import compute_interval_estimate_and_ci as core_compute_interval


class TestComputeIntervalEstimateAndCI:
    """Test suite for compute_interval_estimate_and_ci function."""

    @pytest.fixture
    def sample_tbr_dataframe(self):
        """Create sample TBR dataframe for testing."""
        return pd.DataFrame(
            {
                "period": [0, 0, 0, 1, 1, 1, 1, 1],
                "y": [100, 105, 102, 110, 115, 108, 120, 125],
                "x": [93, 98, 95, 100, 105, 98, 110, 114],
                "pred": [98, 103, 100, 105, 110, 103, 115, 120],
                "estsd": [2.0, 2.1, 1.9, 2.5, 2.6, 2.3, 2.8, 2.9],
            }
        )

    @pytest.fixture
    def sample_tbr_summary(self):
        """Create sample TBR summary for testing."""
        return pd.DataFrame(
            {
                "sigma": [5.0],
                "t_dist_df": [20],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

    def test_basic_functionality(self, sample_tbr_dataframe, sample_tbr_summary):
        """Test basic subinterval analysis functionality."""
        result = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position=2,
            end_position=4,
            ci_level=0.80,
        )

        # Verify result structure
        expected_keys = {"estimate", "se", "precision", "lower", "upper"}
        assert set(result.keys()) == expected_keys

        # Verify result types
        for key in expected_keys:
            assert isinstance(result[key], (int, float, np.integer, np.floating))

        # Verify mathematical properties
        assert result["precision"] > 0
        assert result["lower"] < result["upper"]
        assert result["lower"] < result["estimate"] < result["upper"]

    def test_mathematical_accuracy_cross_validation(
        self, sample_tbr_dataframe, sample_tbr_summary
    ):
        """Test mathematical accuracy against core implementation."""
        # Test parameters
        start_position, end_position, ci_level = 1, 3, 0.90

        # Get results from both implementations
        analysis_result = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position,
            end_position,
            ci_level,
        )
        core_result = core_compute_interval(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position,
            end_position,
            ci_level,
        )

        # Verify identical results (exact match)
        for key in ["estimate", "se", "precision", "lower", "upper"]:
            assert analysis_result[key] == pytest.approx(core_result[key], rel=1e-15)

    def test_single_observation_analysis(
        self, sample_tbr_dataframe, sample_tbr_summary
    ):
        """Test subinterval analysis for a single observation."""
        result = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position=3,
            end_position=3,
            ci_level=0.95,
        )

        # A single-observation estimate should equal y - pred for that row
        test_data = sample_tbr_dataframe[sample_tbr_dataframe["period"] == 1]
        expected_estimate = test_data.iloc[2]["y"] - test_data.iloc[2]["pred"]

        assert result["estimate"] == pytest.approx(expected_estimate, rel=1e-10)
        assert result["precision"] > 0

    def test_full_period_analysis(self, sample_tbr_dataframe, sample_tbr_summary):
        """Test subinterval analysis for full test period."""
        test_data = sample_tbr_dataframe[sample_tbr_dataframe["period"] == 1]
        max_position = len(test_data)

        result = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position=1,
            end_position=max_position,
            ci_level=0.80,
        )

        # Full period estimate should be sum of all differences
        expected_estimate = (test_data["y"] - test_data["pred"]).sum()
        assert result["estimate"] == pytest.approx(expected_estimate, rel=1e-10)

    def test_input_validation_invalid_positions(
        self, sample_tbr_dataframe, sample_tbr_summary
    ):
        """Test input validation for invalid position parameters."""
        # Note: The core functional implementation doesn't validate parameters,
        # so we test the validation function directly

        # start_position > end_position
        with pytest.raises(ValueError, match="end_position.*must be.*start_position"):
            validate_subinterval_parameters(
                sample_tbr_dataframe,
                sample_tbr_summary,
                start_position=5,
                end_position=3,
                ci_level=0.80,
            )

        # start_position < 1
        with pytest.raises(ValueError, match="start_position must be.*1"):
            validate_subinterval_parameters(
                sample_tbr_dataframe,
                sample_tbr_summary,
                start_position=0,
                end_position=3,
                ci_level=0.80,
            )

    def test_input_validation_invalid_ci_level(
        self, sample_tbr_dataframe, sample_tbr_summary
    ):
        """Test input validation for invalid confidence level."""
        # Note: The core functional implementation doesn't validate parameters,
        # so we test the validation function directly

        # ci_level > 1
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            validate_subinterval_parameters(
                sample_tbr_dataframe,
                sample_tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=1.5,
            )

        # ci_level <= 0
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            validate_subinterval_parameters(
                sample_tbr_dataframe,
                sample_tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=0.0,
            )

    def test_different_confidence_levels(
        self, sample_tbr_dataframe, sample_tbr_summary
    ):
        """Test subinterval analysis with different confidence levels."""
        # Test with 80% confidence
        result_80 = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position=1,
            end_position=5,
            ci_level=0.80,
        )

        # Test with 95% confidence
        result_95 = compute_interval_estimate_and_ci(
            sample_tbr_dataframe,
            sample_tbr_summary,
            start_position=1,
            end_position=5,
            ci_level=0.95,
        )

        # Same estimate, different precision
        assert result_80["estimate"] == pytest.approx(result_95["estimate"], rel=1e-10)
        assert (
            result_95["precision"] > result_80["precision"]
        )  # Wider interval for higher confidence


class TestAnalyzeMultipleSubintervals:
    """Test suite for analyze_multiple_subintervals function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for multiple subinterval testing."""
        tbr_df = pd.DataFrame(
            {
                "period": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                "y": [100, 105, 110, 115, 108, 120, 125, 118, 130, 135],
                "x": [93, 98, 100, 105, 98, 110, 114, 108, 119, 124],
                "pred": [98, 103, 105, 110, 103, 115, 120, 113, 125, 130],
                "estsd": [2.0, 2.1, 2.5, 2.6, 2.3, 2.8, 2.9, 2.4, 3.0, 3.1],
            }
        )

        tbr_summary = pd.DataFrame(
            {
                "sigma": [5.0],
                "t_dist_df": [25],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

        return tbr_df, tbr_summary

    def test_basic_multiple_analysis(self, sample_data):
        """Test basic multiple subinterval analysis."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 3), (4, 6), (7, 8)]

        results = analyze_multiple_subintervals(
            tbr_df, tbr_summary, intervals, ci_level=0.80
        )

        # Should return one result per interval
        assert len(results) == len(intervals)

        # Each result should have correct structure
        for result in results:
            expected_keys = {"estimate", "se", "precision", "lower", "upper"}
            assert set(result.keys()) == expected_keys

    def test_mathematical_consistency_multiple(self, sample_data):
        """Test mathematical consistency with individual analyses."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 2), (3, 5)]

        # Multiple analysis
        multiple_results = analyze_multiple_subintervals(
            tbr_df, tbr_summary, intervals, ci_level=0.85
        )

        # Individual analyses
        individual_results = []
        for start_position, end_position in intervals:
            result = compute_interval_estimate_and_ci(
                tbr_df,
                tbr_summary,
                start_position,
                end_position,
                ci_level=0.85,
            )
            individual_results.append(result)

        # Results should be identical
        for _i, (multiple_result, individual_result) in enumerate(
            zip(multiple_results, individual_results, strict=True)
        ):
            for key in ["estimate", "se", "precision", "lower", "upper"]:
                assert multiple_result[key] == pytest.approx(
                    individual_result[key], rel=1e-15
                )

    def test_overlapping_intervals(self, sample_data):
        """Test analysis with overlapping intervals."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 4), (3, 6), (5, 8)]  # Overlapping intervals

        results = analyze_multiple_subintervals(
            tbr_df, tbr_summary, intervals, ci_level=0.90
        )

        assert len(results) == 3
        # All results should be valid
        for result in results:
            assert result["precision"] > 0
            assert result["lower"] < result["upper"]

    def test_input_validation_empty_intervals(self, sample_data):
        """Test input validation for empty intervals list."""
        tbr_df, tbr_summary = sample_data

        with pytest.raises(ValueError, match="Intervals list cannot be empty"):
            analyze_multiple_subintervals(tbr_df, tbr_summary, [], ci_level=0.80)

    def test_input_validation_invalid_intervals(self, sample_data):
        """Test input validation for invalid interval specifications."""
        tbr_df, tbr_summary = sample_data

        # Invalid interval: start > end
        with pytest.raises(
            ValueError,
            match="start_position.*cannot be greater than.*end_position",
        ):
            analyze_multiple_subintervals(
                tbr_df, tbr_summary, [(1, 3), (5, 2)], ci_level=0.80
            )

        # Invalid interval: start < 1
        with pytest.raises(ValueError, match="start_position must be.*1"):
            analyze_multiple_subintervals(tbr_df, tbr_summary, [(0, 3)], ci_level=0.80)

    def test_different_interval_lengths(self, sample_data):
        """Test analysis with intervals of different lengths."""
        tbr_df, tbr_summary = sample_data
        # One-, three-, and four-observation intervals
        intervals = [(1, 1), (2, 4), (5, 8)]

        results = analyze_multiple_subintervals(
            tbr_df, tbr_summary, intervals, ci_level=0.80
        )

        # Longer intervals should generally have larger estimates (more cumulative effect)
        # and larger precision (more uncertainty)
        assert len(results) == 3
        for result in results:
            assert result["precision"] > 0

    def test_input_validation_invalid_ci_level_multiple(self, sample_data):
        """Test input validation for invalid ci_level in analyze_multiple_subintervals."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 2)]

        # Test ci_level = 0 (boundary case - line 274)
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            analyze_multiple_subintervals(tbr_df, tbr_summary, intervals, ci_level=0.0)

        # Test ci_level = 1 (boundary case - line 274)
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            analyze_multiple_subintervals(tbr_df, tbr_summary, intervals, ci_level=1.0)

        # Test ci_level > 1 (line 274)
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            analyze_multiple_subintervals(tbr_df, tbr_summary, intervals, ci_level=1.5)


class TestCreateSubintervalSummary:
    """Test suite for create_subinterval_summary function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for summary testing."""
        tbr_df = pd.DataFrame(
            {
                "period": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "y": [100, 105, 110, 115, 108, 120, 125, 118, 130, 135, 128, 140],
                "x": [93, 98, 100, 105, 98, 110, 114, 108, 119, 124, 117, 129],
                "pred": [98, 103, 105, 110, 103, 115, 120, 113, 125, 130, 123, 135],
                "estsd": [2.0, 2.1, 2.5, 2.6, 2.3, 2.8, 2.9, 2.4, 3.0, 3.1, 2.7, 3.2],
            }
        )

        tbr_summary = pd.DataFrame(
            {
                "sigma": [4.5],
                "t_dist_df": [30],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

        return tbr_df, tbr_summary

    def test_basic_summary_creation(self, sample_data):
        """Test basic subinterval summary creation."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 5), (6, 10)]

        summary = create_subinterval_summary(
            tbr_df, tbr_summary, intervals, ci_level=0.80
        )

        # Verify DataFrame structure
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == len(intervals)

        # Verify required columns
        expected_columns = [
            "interval",
            "start_position",
            "end_position",
            "n_observations",
            "estimate",
            "se",
            "precision",
            "lower",
            "upper",
            "interval_excludes_threshold",
            "average_effect_per_observation",
            "ci_level",
        ]
        assert list(summary.columns) == expected_columns

    def test_summary_mathematical_properties(self, sample_data):
        """Test mathematical properties of summary results."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 3), (4, 7), (8, 10)]

        summary = create_subinterval_summary(
            tbr_df, tbr_summary, intervals, ci_level=0.85
        )

        for _, row in summary.iterrows():
            # Basic mathematical properties
            assert (
                row["n_observations"] == row["end_position"] - row["start_position"] + 1
            )
            assert row["average_effect_per_observation"] == pytest.approx(
                row["estimate"] / row["n_observations"], rel=1e-10
            )
            assert row["precision"] > 0
            assert row["lower"] < row["upper"]
            assert row["ci_level"] == 0.85

    @pytest.mark.parametrize("threshold", [0.0, 10.0])
    def test_interval_excludes_threshold_determination(self, sample_data, threshold):
        """Test that the flag is set when the interval excludes the threshold."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 5), (6, 10)]

        summary = create_subinterval_summary(
            tbr_df, tbr_summary, intervals, threshold=threshold
        )

        for _i, row in summary.iterrows():
            expected = row["lower"] > threshold or row["upper"] < threshold
            assert row["interval_excludes_threshold"] == expected

    def test_default_threshold_is_zero(self, sample_data):
        """Test that the default threshold is zero."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 5), (6, 10)]

        default = create_subinterval_summary(tbr_df, tbr_summary, intervals)
        zero = create_subinterval_summary(tbr_df, tbr_summary, intervals, threshold=0.0)

        assert (
            default["interval_excludes_threshold"].tolist()
            == zero["interval_excludes_threshold"].tolist()
        )

    def test_interval_string_uses_unit_neutral_positions(self, sample_data):
        """Test unit-neutral inclusive interval labels."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 1), (2, 5), (6, 10)]

        summary = create_subinterval_summary(tbr_df, tbr_summary, intervals)

        expected_strings = [
            "Test-period observation 1",
            "Test-period observations 2 through 5 (inclusive)",
            "Test-period observations 6 through 10 (inclusive)",
        ]
        for i, expected_string in enumerate(expected_strings):
            assert summary.iloc[i]["interval"] == expected_string

    def test_threshold_outside_interval_in_either_direction(self, sample_data):
        """Test that thresholds above and below the interval are both excluded."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 10)]

        row = create_subinterval_summary(tbr_df, tbr_summary, intervals).iloc[0]
        above = row["upper"] + 1.0
        below = row["lower"] - 1.0

        for threshold in (above, below):
            flag = create_subinterval_summary(
                tbr_df, tbr_summary, intervals, threshold=threshold
            ).iloc[0]["interval_excludes_threshold"]
            assert isinstance(flag, (bool, np.bool_))
            assert flag

    def test_threshold_inside_or_on_interval_is_not_excluded(self, sample_data):
        """Test that a threshold inside the interval or on a bound is not excluded."""
        tbr_df, tbr_summary = sample_data
        intervals = [(1, 10)]

        row = create_subinterval_summary(tbr_df, tbr_summary, intervals).iloc[0]

        for threshold in (row["estimate"], row["lower"], row["upper"]):
            flag = create_subinterval_summary(
                tbr_df, tbr_summary, intervals, threshold=threshold
            ).iloc[0]["interval_excludes_threshold"]
            assert not flag


class TestValidateSubintervalParameters:
    """Test suite for validate_subinterval_parameters function."""

    @pytest.fixture
    def valid_data(self):
        """Create valid data for validation testing."""
        tbr_df = pd.DataFrame(
            {
                "period": [0, 0, 1, 1, 1],
                "y": [100, 105, 110, 115, 108],
                "x": [93, 98, 100, 105, 98],
                "pred": [98, 103, 105, 110, 103],
            }
        )

        tbr_summary = pd.DataFrame(
            {
                "sigma": [5.0],
                "t_dist_df": [20],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

        return tbr_df, tbr_summary

    def test_valid_parameters(self, valid_data):
        """Test validation with valid parameters."""
        tbr_df, tbr_summary = valid_data

        # Should not raise any exception
        validate_subinterval_parameters(
            tbr_df,
            tbr_summary,
            start_position=1,
            end_position=3,
            ci_level=0.80,
        )

    def test_accepts_fitted_model_output(self):
        """Test validation accepts the daily output and summaries of a fitted model."""
        rng = np.random.default_rng(0)
        control = rng.normal(1000, 50, size=44)
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=44),
                "control": control,
                "test": 1.05 * control + rng.normal(0, 10, size=44),
            }
        )
        model = TBRAnalysis(level=0.80)
        model.fit(
            data,
            "date",
            "control",
            "test",
            pretest_start=pd.Timestamp("2023-01-01"),
            test_start=pd.Timestamp("2023-01-31"),
            test_end=pd.Timestamp("2023-02-14"),
        )
        n_test_observations = int((model.results_["period"] == 1).sum())

        # Should not raise any exception
        validate_subinterval_parameters(
            model.results_,
            model.summaries_,
            start_position=1,
            end_position=n_test_observations,
            ci_level=0.80,
        )

    def test_invalid_dataframe_types(self, valid_data):
        """Test validation with invalid DataFrame types."""
        tbr_df, tbr_summary = valid_data

        # Test invalid tbr_df type
        with pytest.raises(TypeError, match="tbr_df must be a pandas DataFrame"):
            validate_subinterval_parameters(
                "not_a_dataframe",
                tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

        # Test invalid tbr_summary type (line 498)
        with pytest.raises(TypeError, match="tbr_summary must be a pandas DataFrame"):
            validate_subinterval_parameters(
                tbr_df,
                "not_a_dataframe",
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

    @pytest.mark.parametrize("column", ["y", "x", "pred", "period"])
    def test_missing_tbr_column(self, valid_data, column):
        """Test validation with a missing required tbr_df column."""
        tbr_df, tbr_summary = valid_data

        invalid_tbr_df = tbr_df.drop(columns=[column])
        with pytest.raises(ValueError, match="tbr_df missing required columns"):
            validate_subinterval_parameters(
                invalid_tbr_df,
                tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

    @pytest.mark.parametrize(
        "column", ["sigma", "t_dist_df", "var_alpha", "var_beta", "alpha_beta_cov"]
    )
    def test_missing_summary_column(self, valid_data, column):
        """Test validation with a missing required tbr_summary column."""
        tbr_df, tbr_summary = valid_data

        invalid_summary = tbr_summary.drop(columns=[column])
        with pytest.raises(ValueError, match="tbr_summary missing required columns"):
            validate_subinterval_parameters(
                tbr_df,
                invalid_summary,
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

    def test_empty_summary(self, valid_data):
        """Test validation with a summary that has the required columns but no rows."""
        tbr_df, tbr_summary = valid_data

        with pytest.raises(ValueError, match="tbr_summary cannot be empty"):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary.iloc[0:0],
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

    def test_no_test_period_data(self, valid_data):
        """Test validation when no test period data exists."""
        _, tbr_summary = valid_data

        # Only learning period data
        no_test_df = pd.DataFrame(
            {
                "period": [0, 0, 0],
                "y": [100, 105, 102],
                "x": [93, 98, 95],
                "pred": [98, 103, 100],
            }
        )

        with pytest.raises(ValueError, match="No test period data found"):
            validate_subinterval_parameters(
                no_test_df,
                tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=0.80,
            )

    def test_invalid_position_parameters(self, valid_data):
        """Test validation with invalid position parameters."""
        tbr_df, tbr_summary = valid_data

        # Non-integer positions
        with pytest.raises(
            TypeError,
            match="start_position and end_position must be integers",
        ):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=1.5,
                end_position=3,
                ci_level=0.80,
            )

        # start_position < 1
        with pytest.raises(ValueError, match="start_position must be.*1"):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=0,
                end_position=3,
                ci_level=0.80,
            )

        # end_position < start_position
        with pytest.raises(ValueError, match="end_position.*must be.*start_position"):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=5,
                end_position=3,
                ci_level=0.80,
            )

    def test_position_exceeds_available_data(self, valid_data):
        """Test validation when a position exceeds available test observations."""
        tbr_df, tbr_summary = valid_data
        n_test_observations = len(tbr_df[tbr_df["period"] == 1])

        with pytest.raises(
            ValueError,
            match="end_position.*exceeds the number of test observations",
        ):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=1,
                end_position=n_test_observations + 1,
                ci_level=0.80,
            )

    def test_invalid_confidence_level(self, valid_data):
        """Test validation with invalid confidence level."""
        tbr_df, tbr_summary = valid_data

        # Non-numeric ci_level
        with pytest.raises(TypeError, match="ci_level must be a number"):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=1,
                end_position=3,
                ci_level="0.80",
            )

        # ci_level out of bounds
        with pytest.raises(ValueError, match="ci_level must be between 0 and 1"):
            validate_subinterval_parameters(
                tbr_df,
                tbr_summary,
                start_position=1,
                end_position=3,
                ci_level=1.5,
            )

    def test_accepts_numpy_scalars(self, valid_data):
        """Test validation accepts NumPy integer positions and NumPy float levels."""
        tbr_df, tbr_summary = valid_data

        # Should not raise any exception
        validate_subinterval_parameters(
            tbr_df,
            tbr_summary,
            start_position=np.int64(1),
            end_position=np.int32(3),
            ci_level=np.float32(0.80),
        )


class TestSubintervalInputValidation:
    """Test that the public subinterval functions validate their inputs."""

    @pytest.fixture
    def valid_data(self):
        """Create valid data with three test observations."""
        tbr_df = pd.DataFrame(
            {
                "period": [0, 1, 1, 1],
                "y": [100, 110, 115, 108],
                "x": [93, 100, 105, 98],
                "pred": [98, 105, 110, 103],
            }
        )
        tbr_summary = pd.DataFrame(
            {
                "sigma": [5.0],
                "t_dist_df": [20],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )
        return tbr_df, tbr_summary

    @pytest.mark.parametrize(
        "call",
        [
            lambda df, s, end: compute_interval_estimate_and_ci(df, s, 1, end, 0.80),
            lambda df, s, end: analyze_multiple_subintervals(df, s, [(1, end)]),
            lambda df, s, end: create_subinterval_summary(df, s, [(1, end)]),
        ],
        ids=["compute", "analyze_multiple", "create_summary"],
    )
    def test_missing_column_raises_clear_error(self, valid_data, call):
        """Test that a missing required column raises a descriptive ValueError."""
        tbr_df, tbr_summary = valid_data

        with pytest.raises(ValueError, match=r"tbr_df missing required columns.*x"):
            call(tbr_df.drop(columns=["x"]), tbr_summary, 3)

    @pytest.mark.parametrize(
        "call",
        [
            lambda df, s, end: compute_interval_estimate_and_ci(df, s, 1, end, 0.80),
            lambda df, s, end: analyze_multiple_subintervals(df, s, [(1, end)]),
            lambda df, s, end: create_subinterval_summary(df, s, [(1, end)]),
        ],
        ids=["compute", "analyze_multiple", "create_summary"],
    )
    def test_end_position_beyond_test_rows_raises(self, valid_data, call):
        """Test that an end position beyond the test rows is rejected."""
        tbr_df, tbr_summary = valid_data

        with pytest.raises(
            ValueError,
            match="exceeds the number of test observations",
        ):
            call(tbr_df, tbr_summary, 4)

    @pytest.mark.parametrize(
        "call",
        [
            lambda df, s, end: compute_interval_estimate_and_ci(df, s, 1, end, 0.80),
            lambda df, s, end: analyze_multiple_subintervals(df, s, [(1, end)]),
            lambda df, s, end: create_subinterval_summary(df, s, [(1, end)]),
        ],
        ids=["compute", "analyze_multiple", "create_summary"],
    )
    def test_empty_summary_raises_clear_error(self, valid_data, call):
        """Test that an empty summary raises a descriptive ValueError."""
        tbr_df, tbr_summary = valid_data

        with pytest.raises(ValueError, match="tbr_summary cannot be empty"):
            call(tbr_df, tbr_summary.iloc[0:0], 3)

    def test_numpy_integer_positions_match_python_integers(self, valid_data):
        """Test that NumPy integer positions match Python integers."""
        tbr_df, tbr_summary = valid_data

        expected = compute_interval_estimate_and_ci(tbr_df, tbr_summary, 1, 3, 0.80)
        result = compute_interval_estimate_and_ci(
            tbr_df, tbr_summary, np.int64(1), np.int64(3), 0.80
        )

        assert result == expected


class TestSubintervalModuleIntegration:
    """Test suite for subinterval module integration and standards."""

    def test_lazy_loading_integration(self):
        """Test integration with lazy loading system."""
        # Test direct import from analysis module
        # Test import from main package
        from tbr import compute_interval_estimate_and_ci as main_func
        from tbr.analysis import compute_interval_estimate_and_ci as analysis_func

        # Should be the same function
        assert analysis_func is main_func

        # Test specific module import
        from tbr.analysis.subinterval import (
            compute_interval_estimate_and_ci as subinterval_func,
        )

        # Should be the same function
        assert subinterval_func is main_func

    def test_backward_compatibility_imports(self):
        """Test backward compatibility with existing import patterns."""
        # Test that all import patterns work and reference the same functions
        from tbr import analyze_multiple_subintervals as main_analyze
        from tbr import compute_interval_estimate_and_ci as main_compute
        from tbr.analysis import analyze_multiple_subintervals as analysis_analyze
        from tbr.analysis import compute_interval_estimate_and_ci as analysis_compute
        from tbr.analysis.subinterval import (
            analyze_multiple_subintervals as direct_analyze,
        )
        from tbr.analysis.subinterval import (
            compute_interval_estimate_and_ci as direct_compute,
        )

        # Verify they are the same functions (backward compatibility)
        assert main_analyze is analysis_analyze is direct_analyze
        assert main_compute is analysis_compute is direct_compute

    def test_module_organization_standards(self):
        """Test module organization standards."""
        # Test module has proper docstring
        from tbr.analysis import subinterval

        assert subinterval.__doc__ is not None
        assert len(subinterval.__doc__) > 100  # Substantial documentation

        # Test functions have comprehensive docstrings
        assert compute_interval_estimate_and_ci.__doc__ is not None
        assert "Parameters" in compute_interval_estimate_and_ci.__doc__
        assert "Returns" in compute_interval_estimate_and_ci.__doc__
        assert "Examples" in compute_interval_estimate_and_ci.__doc__

    def test_functional_wrapper_pattern(self):
        """Test that functions properly wrap core implementations."""
        # Create sample data
        tbr_df = pd.DataFrame(
            {
                "period": [0, 1, 1, 1],
                "y": [100, 110, 115, 108],
                "x": [93, 100, 105, 98],
                "pred": [98, 105, 110, 103],
                "estsd": [2.0, 2.5, 2.6, 2.3],
            }
        )

        tbr_summary = pd.DataFrame(
            {
                "sigma": [5.0],
                "t_dist_df": [20],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

        # Mock the core implementation to verify it's called
        with patch("tbr.analysis.subinterval.core_compute_interval") as mock_core:
            # Set up mock return value
            expected_result = {
                "estimate": 10.0,
                "precision": 5.0,
                "lower": 5.0,
                "upper": 15.0,
            }
            mock_core.return_value = expected_result

            # Call the wrapper function
            result = compute_interval_estimate_and_ci(
                tbr_df,
                tbr_summary,
                start_position=1,
                end_position=2,
                ci_level=0.80,
            )

            # Verify the core implementation was called with correct arguments
            mock_core.assert_called_once_with(
                tbr_df=tbr_df,
                tbr_summary=tbr_summary,
                start_position=1,
                end_position=2,
                ci_level=0.80,
            )

            # Verify the result is returned unchanged
            assert result == expected_result

    def test_edge_case_extreme_values(self):
        """Test subinterval analysis with extreme parameter values."""
        # Create dataframe with large cumulative differences
        extreme_df = pd.DataFrame(
            {
                "period": [0, 0, 1, 1, 1],
                "y": [1000, 1050, 2000, 2500, 1800],
                "x": [933, 981, 1429, 1905, 1238],
                "pred": [980, 1030, 1500, 2000, 1300],
                "estsd": [50.0, 52.0, 75.0, 80.0, 60.0],
            }
        )

        extreme_summary = pd.DataFrame(
            {
                "sigma": [100.0],
                "t_dist_df": [50],
                "var_alpha": [4.0],
                "var_beta": [0.0004],
                "alpha_beta_cov": [-0.03],
            }
        )

        result = compute_interval_estimate_and_ci(
            extreme_df,
            extreme_summary,
            start_position=1,
            end_position=3,
            ci_level=0.95,
        )

        # Should handle extreme values without errors
        assert all(
            np.isfinite(
                [
                    result["estimate"],
                    result["precision"],
                    result["lower"],
                    result["upper"],
                ]
            )
        )
        assert result["precision"] > 0
        assert result["lower"] < result["upper"]
