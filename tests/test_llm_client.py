"""Provider/pricing tests: no network, no API calls."""
from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from resume_intelligence.config import (
    LLMSettings,
    PricingSettings,
    api_key,
    key_names,
    load_settings,
)
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.extraction.llm_client import (
    LLMClient,
    LLMResponse,
    _read_usage,
    _status_of,
    estimate_cost,
    is_off_peak,
)

PRICING = PricingSettings(input_per_mtok=0.30, cached_input_per_mtok=0.006,
                          output_per_mtok=1.20, off_peak_multiplier=0.5)


def _utc(year=2026, month=12, day=31, hour=9):
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


class PeakHoursTest(unittest.TestCase):
    def test_weekday_peak_windows(self):
        self.assertFalse(is_off_peak(_utc(hour=1)))
        self.assertFalse(is_off_peak(_utc(hour=3)))
        self.assertTrue(is_off_peak(_utc(hour=5)))
        self.assertFalse(is_off_peak(_utc(hour=6)))
        self.assertFalse(is_off_peak(_utc(hour=9)))
        self.assertTrue(is_off_peak(_utc(hour=10)))   # 2026-12-31 is a Thursday

    def test_weekends_are_off_peak(self):
        saturday = datetime(2026, 12, 26, 2, tzinfo=timezone.utc)
        self.assertTrue(is_off_peak(saturday))


class CostTest(unittest.TestCase):
    def test_peak_price_for_a_million_input_tokens(self):
        self.assertAlmostEqual(PRICING.cost(1_000_000, 0, 0, off_peak=False), 0.30)

    def test_off_peak_halves_the_price(self):
        self.assertAlmostEqual(PRICING.cost(1_000_000, 0, 0, off_peak=True), 0.15)

    def test_cache_hits_are_billed_at_the_cached_rate(self):
        cost = PRICING.cost(1_000_000, 500_000, 0, off_peak=False)
        self.assertAlmostEqual(cost, 0.5 * 0.30 + 0.5 * 0.006)

    def test_output_tokens_are_priced(self):
        self.assertAlmostEqual(PRICING.cost(0, 0, 1_000_000, off_peak=False), 1.20)

    def test_unconfigured_pricing_returns_none(self):
        self.assertIsNone(PricingSettings().cost(1000, 0, 1000, off_peak=False))
        self.assertIn("not configured", PricingSettings().describe())

    def test_estimate_cost_uses_the_call_time(self):
        peak = estimate_cost(PRICING, 1_000_000, 0, 0, _utc(hour=2))
        off = estimate_cost(PRICING, 1_000_000, 0, 0, _utc(hour=5))
        self.assertAlmostEqual(peak, 0.30)
        self.assertAlmostEqual(off, 0.15)


class UsageTest(unittest.TestCase):
    def test_langchain_usage_metadata(self):
        message = mock.Mock()
        message.usage_metadata = {
            "input_tokens": 1200, "output_tokens": 300,
            "input_token_details": {"cache_read": 400},
            "output_token_details": {"reasoning": 0},
        }
        message.response_metadata = {}
        self.assertEqual(_read_usage(message), (1200, 300, 0, 400))

    def test_missing_usage_is_zero(self):
        message = mock.Mock()
        message.usage_metadata = None
        message.response_metadata = {}
        self.assertEqual(_read_usage(message), (0, 0, 0, 0))

    def test_status_from_openai_style_error(self):
        error = Exception("boom")
        error.status_code = 429  # type: ignore[attr-defined]
        self.assertEqual(_status_of(error), 429)

    def test_status_from_message_text(self):
        self.assertEqual(_status_of(Exception("503 UNAVAILABLE")), 503)
        self.assertIsNone(_status_of(Exception("something else")))

    def test_response_cost_fields(self):
        response = LLMResponse(text="{}", model="m", cost_usd=0.0012, off_peak=True,
                               cache_hit_tokens=10)
        self.assertIn("cache_hit_tokens", response.usage)
        self.assertAlmostEqual(response.cost_usd, 0.0012)


class ClientTest(unittest.TestCase):
    def test_deepseek_client_is_built_with_thinking_disabled(self):
        settings = LLMSettings(provider="deepseek", model="deepseek-flash",
                               api_key_env="DEEPSEEK_API_KEY")
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=False):
            client = LLMClient(settings)
            model = client.llm
        self.assertEqual(model.model_name, "deepseek-flash")
        self.assertEqual(model.extra_body, {"thinking": {"type": "disabled"}})
        self.assertEqual(model.max_retries, 0)

    def test_missing_key_raises_a_configuration_error(self):
        settings = LLMSettings(provider="deepseek", api_key_env="DEEPSEEK_API_KEY")
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigurationError) as context:
                LLMClient(settings).llm
        self.assertIn("DEEPSEEK_API_KEY", str(context.exception))

    def test_key_names_are_provider_specific(self):
        self.assertEqual(key_names(LLMSettings(provider="deepseek", api_key_env="DEEPSEEK_API_KEY")),
                         ["DEEPSEEK_API_KEY"])
        self.assertEqual(
            key_names(LLMSettings(provider="gemini", api_key_env="GEMINI_API_KEY")),
            ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        )

    def test_api_key_prefers_the_configured_variable(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "abc"}, clear=True):
            self.assertEqual(api_key(LLMSettings(provider="deepseek")), "abc")


class ConfigTest(unittest.TestCase):
    def test_pinned_deepseek_defaults(self):
        settings = load_settings()
        self.assertEqual(settings.llm.provider, "deepseek")
        self.assertEqual(settings.llm.model, "deepseek-flash")
        self.assertEqual(settings.llm.response_format, "json")
        self.assertTrue(settings.llm.pricing.configured)

    def test_environment_can_override_the_model(self):
        with mock.patch.dict(os.environ, {"LLM_MODEL": "deepseek-v4-pro"}, clear=False):
            self.assertEqual(load_settings().llm.model, "deepseek-v4-pro")

    def test_deepseek_rejects_json_schema_mode(self):
        # DeepSeek only implements json_object; json_schema must fail loudly.
        config = Path(tempfile.mkdtemp()) / "config.yaml"
        config.write_text(
            "llm:\n  provider: deepseek\n  model: deepseek-flash\n  response_format: json_schema\n",
            encoding="utf-8",
        )
        with self.assertRaises(ConfigurationError) as context:
            load_settings(config)
        self.assertIn("response_format", str(context.exception))

    def test_unknown_provider_is_rejected(self):
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=False):
            with self.assertRaises(ConfigurationError):
                load_settings()

    def test_pricing_is_carried_from_the_config_file(self):
        pricing = load_settings().llm.pricing
        self.assertEqual(pricing.currency, "USD")
        self.assertIsNotNone(pricing.input_per_mtok)
        self.assertIn("deepseek", pricing.source)


if __name__ == "__main__":
    unittest.main()
