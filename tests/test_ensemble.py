import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ensemble_periodic import MEMBERS, analyze, backtest, combine, read_metadata, score
from ensemble_report import render_report
from predict_periodic import forecast_at
from pv_pipeline_periodic import TARGET_NODE, WEATHER_COLUMNS, history_timestamps


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        origin = pd.Timestamp("2025-02-19 13:00")
        self.frame = pd.DataFrame({
            "origin": origin, "target_time": pd.date_range("2025-02-19 14:00", periods=4, freq="h"),
            "horizon": [1, 2, 3, 4], "actual": [100., 20., 5., 0.], "yesterday": [80., 12., 5., 1.],
            "seed42": [120., 10., 0., 2.], "seed43": [80., 30., 10., 0.], "seed44": [100., 20., 5., 1.],
        })

    def test_average_predictions_before_scoring(self):
        result = combine(self.frame)
        np.testing.assert_allclose(result.ensemble, [100, 20, 5, 1])
        tables = analyze(result, 100)
        comp = tables["comparison"].set_index("model")
        self.assertAlmostEqual(comp.at["ensemble", "MAE"], .25)
        self.assertGreater(comp.at["member_mean", "MAE"], .25)
        self.assertEqual(comp.at["ensemble", "MAPE_N"], 3)
        self.assertEqual(comp.at["ensemble", "MAPE"], 0)
        self.assertAlmostEqual(comp.at["ensemble", "WAPE"], .8)
        self.assertEqual(comp.at["ensemble", "bias"], .25)
        self.assertTrue(np.isnan(tables["predictions"].iloc[-1].ape_pct))
        self.assertEqual(tables["largest_errors"].iloc[0].horizon, 4)
        for key in ("by_date", "by_horizon", "by_hour", "by_power_band"):
            self.assertEqual(tables[key].groupby("model").n.sum().to_dict(), {"ensemble": 4, "yesterday": 4})
        bands = tables["by_power_band"].query("model == 'ensemble'").set_index("power_band")
        self.assertEqual(bands.n.to_dict(), {"low": 1, "medium": 1, "high": 2})
        html = render_report(tables, {"weather_file": "raw&test.xlsx", "pv_scale": [100]})
        self.assertIn("raw&amp;test.xlsx", html)
        self.assertNotIn("nan%", html)

    def test_zero_power_denominators(self):
        row = score(self.frame.iloc[-1:], "seed42")
        self.assertEqual(row["MAE"], 2)
        for metric in ("R2", "MAPE", "WAPE"):
            self.assertTrue(np.isnan(row[metric]))

    def test_reject_partial_forecasts(self):
        for value in (np.nan, np.inf, -1):
            self.frame.loc[1, "seed43"] = value
            with self.assertRaisesRegex(ValueError, "停止集成"):
                combine(self.frame)

    def test_require_all_seeds_and_matching_preprocessing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (42, 43, 44):
                folder = root / f"seed{seed}"
                folder.mkdir()
                path = folder / "preprocess.json"
                path.write_text(json.dumps(dict(seed=seed, weather_mean=[1.])), encoding="utf-8")
            self.assertEqual(read_metadata(root)["weather_mean"], [1.])
            path.write_text(json.dumps(dict(seed=44, weather_mean=[2.])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "weather_mean"):
                read_metadata(root)
            path.write_text(json.dumps(dict(seed=43, weather_mean=[1.])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "随机种子"):
                read_metadata(root)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "seed44"):
                read_metadata(root)

    def test_backtest_and_history_only_agree_for_overlapping_windows(self):
        day = pd.Timestamp("2025-02-19")
        times = pd.date_range(day + pd.Timedelta(hours=7), periods=11, freq="h")
        for hour in [13, 14]:
            times = times.union(history_timestamps(day + pd.Timedelta(hours=hour)))
        data = pd.DataFrame(0., index=times, columns=[TARGET_NODE, *WEATHER_COLUMNS])
        data[TARGET_NODE] = np.arange(1, len(data)+1, dtype=float)
        meta = dict(nodes=[TARGET_NODE], pv_scale=[100.], weather_mean=[0.]*4, weather_std=[1.]*4,
                    weather_median=dict.fromkeys(WEATHER_COLUMNS, 0.),
                    splits={"train": {"start": "2025-01-01"},
                            "test": {"start": "2025-02-19", "end": "2025-02-19", "windows": 2}})
        models = {name: (lambda x, m, i=i: x[:, :4, 0] + i) for i, name in enumerate(MEMBERS)}
        batch = backtest(data, meta, models, "cpu")
        self.assertEqual(len(batch), 8)
        self.assertEqual(batch.target_time.nunique(), 5)
        expected = data.loc[batch.target_time - pd.Timedelta(days=1), TARGET_NODE]
        np.testing.assert_allclose(batch.yesterday, expected)
        for origin, group in batch.groupby("origin"):
            one = combine(forecast_at(data.loc[:origin], meta, models, origin, "cpu"))
            np.testing.assert_allclose(one.ensemble, group.ensemble)
