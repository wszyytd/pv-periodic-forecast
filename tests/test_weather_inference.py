import unittest

import numpy as np
import pandas as pd
import torch

from predict_periodic import check_schema, forecast_at, select_weather
from pv_pipeline_periodic import (
    BASE_CONFIG, DEFAULT_PV, DEFAULT_WEATHER, NORMALIZED_WEATHER, WEATHER_COLUMNS,
    create_model, prepare, read_inputs, transform_inputs,
)


class WeatherInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.nodes, cls.headers = read_inputs(DEFAULT_PV, DEFAULT_WEATHER)
        cls.datasets, cls.origins, cls.adj, cls.meta = prepare(DEFAULT_PV, DEFAULT_WEATHER)

    def test_raw_training_statistics_and_missing_values(self):
        self.assertEqual(len(self.data), 3751)
        self.assertEqual([len(d) for d in self.datasets], [482, 68, 70])
        self.assertEqual(self.meta["weather_missing"], dict(RH=2, E=0, D=0, UV=0))
        train = self.data.loc[:"2024-12-12", WEATHER_COLUMNS]
        expected = train.fillna(train.median())
        np.testing.assert_allclose(self.meta["weather_mean"], expected.mean())
        np.testing.assert_allclose(self.meta["weather_std"], expected.std(ddof=0))
        self.assertAlmostEqual(self.meta["weather_median"]["RH"], 68.855)
        self.assertTrue(all(torch.isfinite(d.tensors[1]).all() for d in self.datasets))

    def test_normalized_comparison_keeps_supplied_scale(self):
        raw = self.data[WEATHER_COLUMNS]
        norm, _, headers = read_inputs(DEFAULT_PV, NORMALIZED_WEATHER)
        pd.testing.assert_index_equal(self.data.index, norm.index)
        np.testing.assert_allclose(norm[WEATHER_COLUMNS], (raw - raw.min()) / (raw.max() - raw.min()),
                                   equal_nan=True, atol=1e-12)
        datasets, _, _, meta = prepare(DEFAULT_PV, NORMALIZED_WEATHER)
        self.assertEqual(meta["weather_transform"], "provided_minmax")
        self.assertEqual(select_weather(meta, None), NORMALIZED_WEATHER)
        observed = datasets[-1].tensors[1][0, :6, :4].numpy()
        expected = norm.loc["2025-01-16 07:00":"2025-01-16 12:00", WEATHER_COLUMNS]
        np.testing.assert_allclose(observed, expected, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "不能混用"):
            check_schema(meta, self.nodes, headers, DEFAULT_WEATHER)

    def test_gfs_checkpoint_rejects_new_units(self):
        legacy = {k: self.meta[k] for k in ["target", "nodes", "weather_columns"]}
        with self.assertRaisesRegex(ValueError, "GFS"):
            check_schema(legacy, self.nodes, self.headers, DEFAULT_WEATHER)

    def test_single_forecast_can_use_only_past_measurements(self):
        origin = self.origins[-1][-1]
        past = self.data.loc[:origin]
        model = create_model(self.adj, dict(**BASE_CONFIG, mode="dynamic", attention=True)).eval()
        device = torch.device("cpu")
        result = forecast_at(past, self.meta, {"AMFA": model}, origin, device)
        self.assertEqual(result["horizon"].tolist(), [1, 2, 3, 4])
        self.assertEqual(result["target_time"].iloc[-1], origin + pd.Timedelta(hours=4))
        x, weather, _ = self.datasets[-1].tensors
        with torch.inference_mode():
            expected = model(x[-1:], weather[-1:])[0].numpy() * self.meta["pv_scale"][-1]
        np.testing.assert_allclose(result["AMFA"], np.maximum(expected, 0), atol=0.1)
        with self.assertRaisesRegex(ValueError, "历史时刻"):
            forecast_at(past.drop(origin), self.meta, {}, origin, device)
        with self.assertRaisesRegex(ValueError, "北京时间"):
            forecast_at(past, self.meta, {}, origin + pd.Timedelta(hours=1), device)

    def test_saved_transforms_do_not_refit_on_new_records(self):
        one = self.data.iloc[-1:]
        pv, weather = transform_inputs(one, self.meta)
        np.testing.assert_allclose(pv, one[self.nodes] / self.meta["pv_scale"])
        expected = (one[WEATHER_COLUMNS] - self.meta["weather_mean"]) / self.meta["weather_std"]
        np.testing.assert_allclose(weather.iloc[:, :4], expected)
