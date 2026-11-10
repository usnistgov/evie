"""Tests for Plots.plot_witness — witness function visualizations."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Force non-interactive backend before any matplotlib import
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.plots.plot_witness import plot_witness_shapes, plot_witness_hist


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_sst(N=10, n_re=50, with_approx=True):
    """Build a minimal SSTResult-like namespace for testing."""
    from types import SimpleNamespace

    sst = SimpleNamespace(
        Xre=np.random.randn(n_re, 2, N),
        Xapprx=np.random.randn(n_re, 2, N) if with_approx else None,
        evals=np.abs(np.random.randn(N, 2)) + 0.1,
    )
    return sst


def _make_wit(N, n_tests=1):
    """Build a synthetic witness array with mixed signs."""
    return np.random.randn(N, n_tests)


# ---------------------------------------------------------------------------
# plot_witness_shapes
# ---------------------------------------------------------------------------

class TestPlotWitnessShapes:
    def test_single_test_gr(self):
        SST1, SST2 = _make_sst(8), _make_sst(12)
        wit1, wit2 = _make_wit(8, 1), _make_wit(12, 1)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='gr')
        assert figs is not None
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_single_test_spd(self):
        SST1, SST2 = _make_sst(8), _make_sst(12)
        wit1, wit2 = _make_wit(8, 1), _make_wit(12, 1)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='spd')
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_both_tests(self):
        SST1, SST2 = _make_sst(8), _make_sst(12)
        wit1, wit2 = _make_wit(8, 2), _make_wit(12, 2)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='both')
        assert len(figs) == 2
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_none_witnesses_returns_none(self):
        SST1, SST2 = _make_sst(5), _make_sst(5)
        assert plot_witness_shapes(SST1, SST2, None, None) is None
        assert plot_witness_shapes(SST1, SST2, _make_wit(5, 1), None) is None

    def test_missing_xapprx_raises(self):
        SST1 = _make_sst(5, with_approx=False)
        SST2 = _make_sst(5)
        with pytest.raises(ValueError, match="sst_approx"):
            plot_witness_shapes(SST1, SST2,
                                _make_wit(5, 1), _make_wit(5, 1), test='gr')

    def test_custom_labels(self):
        SST1, SST2 = _make_sst(5), _make_sst(5)
        wit1, wit2 = _make_wit(5, 1), _make_wit(5, 1)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2,
                                   test='gr', lbl=('new', 'old'))
        assert 'new' in figs[0].axes[0].get_title()
        assert 'old' in figs[0].axes[1].get_title()
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_outline_mode(self):
        SST1, SST2 = _make_sst(5), _make_sst(5)
        wit1, wit2 = _make_wit(5, 1), _make_wit(5, 1)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2,
                                   test='gr', fill=False)
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_all_positive_witnesses(self):
        """Edge case: all witness values positive — norm should still work."""
        SST1, SST2 = _make_sst(5), _make_sst(5)
        wit1 = np.abs(_make_wit(5, 1)) + 0.1
        wit2 = np.abs(_make_wit(5, 1)) + 0.1
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='gr')
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_dict_sst_input(self):
        sst1 = {
            'Xre': np.random.randn(20, 2, 5),
            'Xapprx': np.random.randn(20, 2, 5),
            'evals': np.abs(np.random.randn(5, 2)) + 0.1,
        }
        sst2 = dict(sst1)  # same shape
        wit1, wit2 = _make_wit(5, 1), _make_wit(5, 1)
        figs = plot_witness_shapes(sst1, sst2, wit1, wit2, test='gr')
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_four_panel_layout(self):
        """Each figure has the 2x2 grid plus a shared colorbar axes."""
        SST1, SST2 = _make_sst(8), _make_sst(12)
        wit1, wit2 = _make_wit(8, 1), _make_wit(12, 1)
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='gr')
        # 4 subplot axes + 1 colorbar axes = 5
        assert len(figs[0].axes) == 5
        # Top row should carry ensemble titles
        assert figs[0].axes[0].get_title() != ''
        assert figs[0].axes[1].get_title() != ''
        # Bottom row should not (titles only on top row)
        assert figs[0].axes[2].get_title() == ''
        assert figs[0].axes[3].get_title() == ''
        # Row labels: w > 0 on top-left, w < 0 on bottom-left
        assert 'w >' in figs[0].axes[0].get_ylabel()
        assert 'w <' in figs[0].axes[2].get_ylabel()
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_global_normalization_symmetric(self):
        """Witness colorbar uses symmetric [-1, 1] normalization."""
        SST1, SST2 = _make_sst(6), _make_sst(6)
        # Asymmetric witnesses — positives much larger than negatives
        wit1 = np.array([[5.0], [4.0], [3.0], [-0.1], [-0.2], [-0.3]])
        wit2 = np.array([[2.0], [1.0], [0.5], [-0.05], [-0.1], [-0.15]])
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='gr')
        # Colorbar axes is the last one
        cbar_ax = figs[0].axes[-1]
        ymin, ymax = cbar_ax.get_ylim()
        assert abs(ymin - (-1.0)) < 1e-9
        assert abs(ymax - 1.0) < 1e-9
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_all_negative_witnesses(self):
        """Edge case: all witnesses negative — top row panels should be empty
        but the figure should still build without error."""
        SST1, SST2 = _make_sst(5), _make_sst(5)
        wit1 = -np.abs(_make_wit(5, 1)) - 0.1
        wit2 = -np.abs(_make_wit(5, 1)) - 0.1
        figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test='gr')
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_witness_hist
# ---------------------------------------------------------------------------

class TestPlotWitnessHist:
    def test_single_test(self):
        wit1, wit2 = _make_wit(20, 1), _make_wit(30, 1)
        figs = plot_witness_hist(wit1, wit2, test='gr')
        assert len(figs) == 1
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_both_tests(self):
        wit1, wit2 = _make_wit(20, 2), _make_wit(30, 2)
        figs = plot_witness_hist(wit1, wit2, test='both')
        assert len(figs) == 2
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_none_returns_none(self):
        assert plot_witness_hist(None, None) is None
        assert plot_witness_hist(_make_wit(5, 1), None) is None

    def test_custom_labels_and_bins(self):
        wit1, wit2 = _make_wit(50, 1), _make_wit(50, 1)
        figs = plot_witness_hist(wit1, wit2, test='gr',
                                 lbl=('A', 'B'), bins=10)
        ax = figs[0].axes[0]
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'A' in legend_texts
        assert 'B' in legend_texts
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_has_zero_line(self):
        wit1, wit2 = _make_wit(20, 1), _make_wit(20, 1)
        figs = plot_witness_hist(wit1, wit2, test='gr')
        ax = figs[0].axes[0]
        # Check for vertical line at x=0
        vlines = [line for line in ax.get_lines()
                  if len(line.get_xdata()) == 2 and line.get_xdata()[0] == 0]
        assert len(vlines) > 0
        import matplotlib.pyplot as plt
        plt.close('all')
