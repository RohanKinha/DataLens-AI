import unittest

import pandas as pd

from modules import visualizer as charts
from modules.dashboard import sample_data
from modules.data_profiler import full_profile


class ChartTests(unittest.TestCase):
    def test_category_colors_and_counts(self):
        data = sample_data()
        _, fig = charts.plot_categorical_bar_charts(data, ["Category"])[0]
        trace = fig.data[0]
        self.assertEqual(len(set(trace.marker.color)), data.Category.nunique())
        self.assertEqual(sum(trace.y), len(data))

    def test_histogram_preserves_counts(self):
        for values in [[1], [1, 3, 6, 8, None, 0]]:
            df = pd.DataFrame({"amount": values})
            _, fig = charts.plot_distribution_histograms(df, ["amount"])[0]
            bars = fig.data[1]
            self.assertEqual(sum(bars.y), df.amount.count())
            if len(bars.y) > 1:
                self.assertGreater(len(set(bars.marker.color)), 1)

    def test_overview_uses_row_order_and_distinct_lines(self):
        line, average = charts.trend(sample_data().Revenue).data
        self.assertEqual(line.x[0], 1)
        self.assertNotEqual(line.line.color, average.line.color)

    def test_relationships_without_categories(self):
        df = sample_data()[["Revenue", "Orders"]]
        profile = full_profile(df)
        fig = charts.plot_correlation_heatmap(profile["corr_matrix"])
        self.assertEqual((fig.data[0].zmin, fig.data[0].zmax), (-1, 1))
        _, scatter = charts.plot_scatter_high_correlation(df, profile["top_correlations"])[0]
        self.assertEqual(len(scatter.data[0].marker.color), len(df))
        self.assertIsNotNone(charts.plot_pairplot_matrix(df, list(df)))

    def test_outlier_highlights_follow_custom_bounds(self):
        df = pd.DataFrame({"score": [-1, 2, 3, 10]})
        _, fig = charts.plot_outlier_boxplots(df, {"score": (0, 5)}, ["score"])[0]
        _, lower, upper = fig.data
        self.assertEqual(list(lower.y), [-1])
        self.assertEqual(list(upper.y), [10])
        self.assertNotEqual(lower.marker.color, upper.marker.color)
