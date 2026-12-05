import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from pv_pipeline_periodic import TARGET_NODE, history_timestamps, prepare, window_times


class PeriodicWindowTests(unittest.TestCase):
    def test_prepare_uses_target_node_sheet_without_separate_workbook(self):
        days = pd.date_range("2024-03-16", "2024-04-27")
        hours = [f"{hour:02d}:00" for hour in range(24)]
        station = pd.DataFrame([[day, *range(24)] for day in days], columns=["date", *hours])
        weather = pd.DataFrame(
            [[day + pd.Timedelta(hours=hour), 50, 0.1, 100, 2] for day in days for hour in range(7, 18)],
            columns=["time", "RH", "E", "D", "UV"],
        )
        splits = (
            ("train", "2024-03-16", "2024-04-22"),
            ("validation", "2024-04-23", "2024-04-25"),
            ("test", "2024-04-26", "2024-04-27"),
        )
        with TemporaryDirectory() as directory:
            pv_path = Path(directory) / "pv.xlsx"
            weather_path = Path(directory) / "weather.xlsx"
            with pd.ExcelWriter(pv_path, engine="openpyxl") as writer:
                for sheet in [*[f"station_{i}" for i in range(8)], TARGET_NODE]:
                    station.to_excel(writer, sheet_name=sheet, index=False)
            weather.to_excel(weather_path, index=False, engine="openpyxl")
            with patch("pv_pipeline_periodic.SPLITS", splits):
                datasets, _, _, metadata = prepare(pv_path, weather_path)

        _, _, test_targets = datasets[-1].tensors
        first_forecast = test_targets[0] * metadata["pv_scale"][-1]
        for actual, expected in zip(first_forecast.tolist(), range(13, 17), strict=True):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_history_uses_four_ordered_blocks_and_clips_calendar_month_end(self):
        history = history_timestamps(pd.Timestamp("2024-03-31 13:00"))
        expected = pd.to_datetime([
            "2024-03-31 07:00", "2024-03-31 08:00", "2024-03-31 09:00",
            "2024-03-31 10:00", "2024-03-31 11:00", "2024-03-31 12:00",
            "2024-03-30 13:00", "2024-03-30 14:00", "2024-03-30 15:00", "2024-03-30 16:00",
            "2024-03-24 13:00", "2024-03-24 14:00", "2024-03-24 15:00", "2024-03-24 16:00",
            "2024-02-29 13:00", "2024-02-29 14:00", "2024-02-29 15:00", "2024-02-29 16:00",
        ])
        pd.testing.assert_index_equal(history, expected)

    def test_windows_allow_prior_split_history_and_skip_an_incomplete_lag(self):
        day = pd.Timestamp("2025-01-16")
        target_index = pd.date_range(day + pd.Timedelta(hours=7), periods=11, freq="h")
        available = target_index
        for date in ("2025-01-15", "2025-01-09", "2024-12-16"):
            available = available.union(pd.date_range(date + " 13:00", periods=5, freq="h"))

        windows = list(window_times(available, target_index))
        self.assertEqual([future[0].hour for _, future in windows], [13, 14])
        self.assertTrue(all((history < future[0]).all() for history, future in windows))
        self.assertEqual(len(windows[0][1]), 4)

        missing = available.drop(pd.Timestamp("2024-12-16 13:00"))
        remaining = list(window_times(missing, target_index))
        self.assertEqual([future[0].hour for _, future in remaining], [14])

    def test_all_forecast_targets_must_belong_to_the_requested_split(self):
        day = pd.Timestamp("2025-01-16")
        observed = pd.date_range(day + pd.Timedelta(hours=7), periods=11, freq="h")
        for date in ("2025-01-15", "2025-01-09", "2024-12-16"):
            observed = observed.union(pd.date_range(date + " 13:00", periods=5, freq="h"))

        windows = list(window_times(observed, observed[observed.normalize() == day][:-1]))
        self.assertEqual([future[-1].hour for _, future in windows], [16])
