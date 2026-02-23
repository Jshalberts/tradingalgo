"""
Cointegration analysis for pairs selection.
Engle-Granger and Johansen tests to identify statistically valid pairs.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from typing import Dict, List, Optional, Tuple
from loguru import logger

from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen


class CointegrationAnalyser:
    """Identifies cointegrated pairs from a universe of price series.

    Uses Engle-Granger and optionally Johansen tests to detect pairs
    with long-run equilibrium relationships suitable for pairs trading.

    Args:
        test (str): 'engle-granger' | 'johansen'.
        confidence (float): Significance level (e.g. 0.05 = 95%).
        max_lag (int): Maximum lag for cointegration test.
    """

    CRITICAL_VALUES = {0.10: 0, 0.05: 1, 0.01: 2}  # Johansen index mapping

    def __init__(self,
                 test: str = "engle-granger",
                 confidence: float = 0.05,
                 max_lag: int = 5):
        self.test = test.lower()
        self.confidence = confidence
        self.max_lag = max_lag
        self.pairs_: List[Tuple[str, str]] = []
        self.results_: Dict = {}

    def fit(self, prices: pd.DataFrame) -> "CointegrationAnalyser":
        """Screen all pairs in a price DataFrame for cointegration.

        Args:
            prices: DataFrame where each column is a price series.

        Returns:
            self
        """
        columns = prices.columns.tolist()
        self.pairs_ = []
        self.results_ = {}

        for sym_a, sym_b in combinations(columns, 2):
            series_a = prices[sym_a].dropna()
            series_b = prices[sym_b].dropna()

            # Align on common index
            combined = pd.concat([series_a, series_b], axis=1).dropna()
            if len(combined) < 60:
                continue

            a = combined.iloc[:, 0].values
            b = combined.iloc[:, 1].values

            try:
                if self.test == "engle-granger":
                    result = self._engle_granger(a, b)
                else:
                    result = self._johansen(combined.values)

                self.results_[(sym_a, sym_b)] = result
                if result["cointegrated"]:
                    self.pairs_.append((sym_a, sym_b))
                    logger.info(f"Cointegrated pair found: {sym_a} ↔ {sym_b} "
                                f"(p={result.get('pvalue', 'N/A'):.4f})")

            except Exception as e:
                logger.warning(f"Test failed for {sym_a}/{sym_b}: {e}")

        logger.info(f"Found {len(self.pairs_)} cointegrated pairs "
                    f"out of {len(list(combinations(columns, 2)))} tested.")
        return self

    def _engle_granger(self, series_a: np.ndarray,
                       series_b: np.ndarray) -> Dict:
        """Run Engle-Granger two-step cointegration test."""
        # Test A ~ B
        score_ab, pvalue_ab, _ = coint(series_a, series_b, maxlag=self.max_lag)
        # Test B ~ A (symmetric check)
        score_ba, pvalue_ba, _ = coint(series_b, series_a, maxlag=self.max_lag)

        # Take the more significant direction
        pvalue = min(pvalue_ab, pvalue_ba)
        best_direction = "ab" if pvalue_ab <= pvalue_ba else "ba"

        # Compute hedge ratio via OLS
        from numpy.linalg import lstsq
        X = np.column_stack([series_b, np.ones(len(series_b))])
        beta, _, _, _ = lstsq(X, series_a, rcond=None)
        hedge_ratio = beta[0]
        spread = series_a - (hedge_ratio * series_b + beta[1])

        # Check stationarity of spread
        adf_result = adfuller(spread, maxlag=self.max_lag)
        spread_stationary = adf_result[1] < self.confidence

        return {
            "cointegrated": pvalue < self.confidence and spread_stationary,
            "pvalue": pvalue,
            "score": min(score_ab, score_ba),
            "hedge_ratio": hedge_ratio,
            "intercept": beta[1],
            "spread_adf_pvalue": adf_result[1],
            "direction": best_direction,
        }

    def _johansen(self, data: np.ndarray) -> Dict:
        """Run Johansen cointegration test."""
        result = coint_johansen(data, det_order=0, k_ar_diff=self.max_lag)
        cv_idx = self.CRITICAL_VALUES.get(self.confidence, 1)

        trace_stat = result.lr1[0]
        trace_cv = result.cvt[0, cv_idx]
        cointegrated = trace_stat > trace_cv

        return {
            "cointegrated": cointegrated,
            "trace_stat": trace_stat,
            "trace_cv": trace_cv,
            "eigenvectors": result.evec,
            "pvalue": None,  # Johansen uses critical values, not p-values
        }

    def get_top_pairs(self, n: int = 5) -> List[Tuple[str, str]]:
        """Return the n most cointegrated pairs sorted by p-value.

        Args:
            n: Number of pairs to return.

        Returns:
            List of (sym_A, sym_B) tuples.
        """
        sorted_pairs = sorted(
            [(pair, res) for pair, res in self.results_.items() if res["cointegrated"]],
            key=lambda x: x[1].get("pvalue") or 0.0,
        )
        return [p[0] for p in sorted_pairs[:n]]

    def get_spread(self, prices: pd.DataFrame,
                   pair: Tuple[str, str]) -> pd.Series:
        """Compute the spread for a specific pair.

        Args:
            prices: Price DataFrame.
            pair: (sym_A, sym_B) tuple.

        Returns:
            pd.Series: Spread = A − β·B − α
        """
        result = self.results_.get(pair)
        if result is None:
            raise ValueError(f"Pair {pair} not found in results.")

        beta = result["hedge_ratio"]
        alpha = result.get("intercept", 0.0)
        sym_a, sym_b = pair
        spread = prices[sym_a] - beta * prices[sym_b] - alpha
        return spread.rename(f"spread_{sym_a}_{sym_b}")
