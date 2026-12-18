"""December 18 hosted audit. Exercise real gateway selection without API calls."""

import math
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

import cloud_policy
from data import CLOUD_MODELS
from engine.economics import compute_revenue_projection
from engine.market.demand import request_shapes
from engine.market.pricing import _cloud_price_per_m_in_preset, current_cloud_pricing_revision
from state import PlannerState, Project

SNAPSHOT = "2026-12-18T12:00Z"


@pytest.fixture(autouse=True)
def gateways(monkeypatch):
    presets = {k: {"label": k, "models": [k]} for k in CLOUD_MODELS}
    monkeypatch.setattr(
        cloud_policy, "_POLICY", cloud_policy.validate_policy({"corpo_presets": presets})
    )
    return presets


def quote(key, i=8192, o=0, hit=0, caps=(), **profile):
    request = {"in_len": i, "out_len": o, "pricing_as_of": SNAPSHOT, **profile}
    return _cloud_price_per_m_in_preset(0, 0, 0, request, hit, key, frozenset(caps))


@pytest.mark.parametrize("key", CLOUD_MODELS)
def test_hosted_request_boundaries_and_disjoint_billing(key):
    model = CLOUD_MODELS[key]
    assert model["terms_reviewed_at"] == "2026-12-18" and model["terms_sources"]
    assert model["capabilities"] and model["max_context_tokens"] > 0
    assert "standard" in model["supported_service_tiers"]
    assert quote(key, cloud_service_tier="nonexistent") == (None, math.inf)
    assert quote(key, i=1_200_000)[0] is None
    if key == "mistral-large-2":
        assert quote(key)[0] is None
        return
    info, pm = quote(key, o=128, hit=0.25)
    assert info["key"] == model.get("redirect_to", key)
    assert info["requested_key"] == key
    assert not info["capabilities_unverified"]
    ordinary = info["billed_input_tokens"]
    reads = info["billed_cached_input_tokens"]
    writes = info["billed_cache_write_tokens"]
    assert ordinary + reads + writes == 8192
    assert min(ordinary, reads, writes) >= 0
    expected = (
        ordinary * info["effective_in_per_m"]
        + reads * info["effective_cached_in_per_m"]
        + writes * info["effective_cache_write_per_m"]
        + 128 / info["token_efficiency"] * info["effective_out_per_m"]
    )
    assert pm == pytest.approx(expected / (8192 + 128) / info["success_rate"])
    assert bool(quote(key, caps=["audio"])[0]) == (model["vendor"] == "Google")
    if "min_cache_tokens" in model:
        minimum = model["min_cache_tokens"]
        short = quote(key, i=minimum - 1, hit=1)[0]
        assert short["billed_input_tokens"] == minimum - 1
        assert quote(key, i=minimum, hit=1)[0]["billed_cached_input_tokens"] > 0
    limit = model.get("max_input_tokens", model["max_context_tokens"])
    assert quote(key, i=limit)[0] and quote(key, i=limit + 1)[0] is None
    if cap := model.get("max_output_tokens"):
        eff = info["token_efficiency"]
        assert quote(key, o=cap * eff)[0]
        assert quote(key, o=(cap + 1) * eff)[0] is None
    if threshold := model.get("long_context_threshold_tokens"):
        assert [
            quote(key, i=threshold + d)[0]["long_context_pricing_applied"] for d in (-1, 0, 1)
        ] == [False, bool(model.get("long_context_threshold_inclusive")), True]


@pytest.mark.parametrize("preset", ["current", "with_cohere", "with_kimi", "mistral_5"])
def test_gateway_rejects_impossible_shapes_and_unverified_modalities(preset):
    assert quote(preset, i=1_200_000)[0] is None
    assert quote(preset, i=300_000)[0]["max_context_tokens"] >= 300_000
    assert "images" in quote(preset, caps=["images"])[0]["capabilities"]
    audio = quote(preset, caps=["audio"])[0]
    if preset == "mistral_5":
        assert audio is None
    else:
        assert audio["vendor"] == "Google"


def test_alias_selection_and_retirement_obey_policy_and_utc_boundaries(gateways):
    assert quote("gemini-3.7-flash")[0]["quality"] == CLOUD_MODELS["gemini-3.8-flash"]["quality"]
    argon = "gemini-4-argon"
    assert quote(argon, pricing_as_of="2026-12-14T23:59:59Z")[0]["key"] == argon
    assert quote(argon, pricing_as_of="2026-12-15")[0]["api_model"] == "gemini-4-carbon"
    assert quote("mistral-large")[0]["api_model"] == "mistral-large-2512"
    assert quote("mistral-large-2", i=128_000, pricing_as_of="2026-05-30")[0]
    assert quote("mistral-large-2", pricing_as_of="2026-05-31")[0] is None
    assert quote("codestral-2501", pricing_as_of="2026-12-30T16:00-08:00")[0] is None
    assert quote("codestral-2501", pricing_as_of="2026-12-31T02:00+03:00")[0]
    assert quote("mistral-5-flash", pricing_as_of="2026-12-17T01:00+02:00")[0] is None
    cloud_policy.configure(
        cloud_policy.validate_policy(
            {
                "allowed_models": [argon],
                "corpo_presets": {argon: gateways[argon]},
            }
        )
    )
    assert quote(argon)[0] is None


def test_partial_negotiated_rates_keep_other_dated_and_scheduled_components(gateways):
    cloud_policy.configure(
        cloud_policy.validate_policy(
            {
                "corpo_presets": gateways,
                "price_overrides": {
                    "gemini-4-carbon": {"out_per_m": 17},
                    "deepseek-v4-pro": {"in_per_m": 0.11},
                    "gpt-6.2-sol": {
                        "cache_write_30m_per_m": 0,
                        "long_context_cache_write_30m_per_m": 2,
                    },
                },
            }
        )
    )
    carbon = quote("gemini-4-carbon")[0]
    assert (carbon["effective_in_per_m"], carbon["effective_out_per_m"]) == (4, 17)
    assert quote("gemini-4-carbon", pricing_as_of="2026-11-30")[0]["effective_in_per_m"] == 2
    for date, output in (("2026-10-01", 1.98), ("2026-12-15", 3.96)):
        info = quote("deepseek-v4-pro", pricing_date_utc=date, pricing_hour_utc=2)[0]
        assert (info["effective_in_per_m"], info["effective_out_per_m"]) == (0.11, output)
    assert quote("gpt-6.2-sol")[1] == 0
    assert quote("gpt-6.2-sol", i=272_001)[0]["effective_cache_write_per_m"] == 2
    assert CLOUD_MODELS["gemini-4-carbon"]["out_per_m"] == 10


def test_openai_implicit_write_includes_input_charge_and_can_be_bounded():
    key = "gpt-6.2-astra"
    first, a = quote(key, i=12_000)
    second, b = quote(key, i=15_000, hit=0.8)
    assert first["billed_cache_write_tokens"] == 12_000
    assert second["billed_cache_write_tokens"] == 3000
    assert second["billed_cached_input_tokens"] == 12_000
    assert (12_000 * a + 15_000 * b) * first["success_rate"] / 1e6 == pytest.approx(0.1548)
    assert quote(key, cacheable_prefix_tokens=2000)[0]["billed_cache_write_tokens"] == 2000
    assert quote(key, cacheable_prefix_tokens=1023)[0]["billed_input_tokens"] == 8192
    assert quote(key, cache_write_tokens=0)[0]["billed_input_tokens"] == 8192
    assert quote(key, cache_storage_token_hours=1)[0] is None
    for model in ("gpt-6.2-astra", "gpt-6.2-sol"):
        start = quote(model)[1]
        for as_of, factor in (("2027-03-01T07:59:59Z", 3), ("2027-03-01T08:00Z", 6)):
            assert quote(model, cloud_service_tier="ultrafast", pricing_as_of=as_of)[
                1
            ] == pytest.approx(start * factor)
    assert quote("gpt-6.1-sol", cloud_service_tier="ultrafast")[1] == pytest.approx(
        quote("gpt-6.1-sol")[1] * 6
    )


def test_gemini_short_turn_recomputes_prior_tail_and_new_write_rate_exempts_batch():
    key = "gemini-4-carbon"
    short = quote(key, i=10_400, hit=10_000 / 10_400)[0]
    assert (short["billed_cached_input_tokens"], short["billed_input_tokens"]) == (7950, 2450)
    assert quote(key, i=12_050, hit=10_000 / 12_050)[0]["billed_cached_input_tokens"] == 10_000
    assert quote(key, pricing_as_of="2027-01-11")[0]["billed_cache_write_tokens"] == 0
    current = {"pricing_as_of": "2027-01-12"}
    info, pm = quote(key, **current)
    assert info["effective_in_per_m"] == 4
    observed = dict(cache_mode="implicit", cache_write_tokens=8192)
    assert quote(key, **observed, **current)[1] == pytest.approx(pm)
    assert quote(key, **observed, cloud_service_tier="batch", **current)[0] is None
    assert quote(key, cache_mode="explicit", **current)[0] is None
    assert pm * info["success_rate"] == pytest.approx(5)
    assert quote(key, cache_write_tokens=0, **current)[1] * info["success_rate"] == pytest.approx(4)
    assert quote(key, cloud_service_tier="batch", **current)[1] * info[
        "success_rate"
    ] == pytest.approx(2)
    assert quote("gemini-pro", i=1_048_576, o=100)[0]
    assert quote(key, i=1_048_576, o=100)[0] is None
    lite, price = quote("gemini-flash-lite", hit=1, cloud_service_tier="priority")
    assert price * lite["success_rate"] == pytest.approx(0.05)
    pro, price = quote(
        "gemini-pro", i=0, cache_storage_token_hours=1e6, cloud_service_tier="priority"
    )
    assert price * pro["success_rate"] / 1e6 == pytest.approx(8.10)
    with patch("engine.market.pricing.datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 12, 30, tzinfo=timezone.utc)
        before = current_cloud_pricing_revision()
        clock.now.return_value = datetime(2026, 12, 31, tzinfo=timezone.utc)
        assert before != current_cloud_pricing_revision()


@pytest.mark.parametrize(
    "key,tier,region,factor",
    [
        ("gpt-5.6-luna", "fast", "default", 2),
        ("gpt-6-astra", "ultrafast", "default", 6),
        ("gpt-5.6-sol", "batch", "default", 0.5),
        ("claude-opus-5.5", "fast", "us", 2.2),
        ("claude-haiku-5.5", "batch", "us", 0.55),
        ("grok-4.6", "batch", "us", 0.88),
        ("kimi-k3", "batch", "default", 0.6),
        ("amazon-ergo", "flex", "us", 1.1),
        ("amazon-ergo", "batch", "global", 1),
        ("mistral-5-nano", "batch", "eu", 0.55),
        ("mistral-large-4", "batch", "us", 0.55),
        ("gemini-3.8-flash", "priority", "default", 1.8),
        ("gemini-flash", "flex", "default", 0.5),
    ],
)
def test_service_and_region_multipliers(key, tier, region, factor):
    values = {"o": 123, "hit": 0.5}
    assert quote(key, cloud_service_tier=tier, cloud_region=region, **values)[1] == pytest.approx(
        quote(key, **values)[1] * factor
    )


def test_provider_specific_endpoints_write_lifetimes_and_capabilities():
    assert quote("deepseek-v4-pro", caps=["images"])[0] is None
    assert "1214" in quote("deepseek-v4-flash", caps=["images"])[0]["label"]
    assert quote("claude-sonnet", cloud_service_tier="fast")[0] is None
    ergo = quote("amazon-ergo", cloud_region="us", cache_write_ttl="30m", cache_write_tokens=2048)[
        0
    ]
    assert ergo["api_model"] == "us.amazon.ergo-1.0"
    assert ergo["effective_cache_write_per_m"] * ergo[
        "effective_price_multiplier"
    ] == pytest.approx(1.375)
    assert quote("amazon-ergo", cloud_region="unlisted")[0] is None
    for ttl, expected in (("5m", 3), ("1h", 6)):
        info, pm = quote("kimi-k3", cache_write_ttl=ttl, cache_write_tokens=8192)
        assert pm * info["success_rate"] == pytest.approx(expected)


def test_qwen_thinking_global_components_and_conservative_cache_policy(gateways):
    key = "qwen4-max"
    eff = CLOUD_MODELS[key]["token_efficiency"]
    assert quote(key, o=131_073 * eff)[0] is None
    assert quote(key, o=262_144 * eff, thinking=True)[0]
    assert quote(key, o=262_145 * eff, thinking=True)[0] is None
    maximum, pm = quote(key, cloud_region="global", cloud_service_tier="batch")
    assert pm * maximum["success_rate"] == pytest.approx(0.707)
    assert quote(key, cache_mode="explicit", hit=1)[0]["effective_cached_in_per_m"] == 0.075
    key = "qwen4-35b-a3b"
    global_price = quote(key, cloud_region="global", hit=1)[0]
    assert global_price["effective_cached_in_per_m"] == global_price["effective_in_per_m"] == 0.057
    assert global_price["effective_out_per_m"] == 0.339
    assert global_price["cache_price_fallback"]
    assert quote(key, cache_write_tokens=2048)[0] is None
    cloud_policy.configure(
        cloud_policy.validate_policy(
            {
                "corpo_presets": gateways,
                "price_overrides": {
                    key: {
                        "implicit_cached_in_per_m": 0.011,
                        "cached_in_per_m": 0.005,
                        "cache_write_per_m": 0.08,
                    }
                },
            }
        )
    )
    assert quote(key, hit=1)[0]["effective_cached_in_per_m"] == 0.011
    explicit = quote(key, hit=0.5, cache_write_tokens=4096)[0]
    assert (explicit["effective_cached_in_per_m"], explicit["effective_cache_write_per_m"]) == (
        0.005,
        0.08,
    )


@pytest.mark.parametrize("restricted", [False, True])
def test_long_document_routes_and_spend_match_individual_requests(restricted):
    key = "command-r7b-12-2024"
    if restricted:
        cloud_policy.configure(cloud_policy.validate_policy({"allowed_models": [key]}))
    project = Project(
        1,
        "Long",
        0.1,
        1e6,
        100,
        in_pre="Long doc",
        out_pre="Long doc",
        min_success_rate=0.5,
        scale_locked=True,
    )
    state = PlannerState(projects=[project], cloud_enabled=True, corpo_cloud="with_cohere")
    with patch("engine.market.pricing.datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 12, 18, tzinfo=timezone.utc)
        result = compute_revenue_projection(state, False)
        row = result["projects"][0]
        fits = 0.0
        cost = 0.0
        for shape, share in request_shapes(project):
            cloud, pm = _cloud_price_per_m_in_preset(0.1, 0.5, 0, shape, 0, "with_cohere")
            if cloud:
                cost += share * pm
                if cloud["key"] == key:
                    fits += share
    assert fits == pytest.approx(0.51554718168)
    assert row["cloud_routes"][key]["tokens"] == pytest.approx(1e6 * fits)
    assert row["destroyed"] == pytest.approx(1e6 * (1 - fits) if restricted else 0)
    assert row["leaked"] + row["destroyed"] == pytest.approx(1e6)
    assert result["value_cloud_day"] == pytest.approx(cost)
    assert sum(route["cost_day"] for route in row["cloud_routes"].values()) == pytest.approx(cost)


def test_cloud_budget_is_checked_before_token_weighting():
    state = PlannerState(
        projects=[Project(1, "Budget", 0.1, 1e6, 0.20, min_success_rate=0.5, scale_locked=True)],
        cloud_enabled=True,
        price_driven_demand=True,
        corpo_cloud="mistral_5",
    )
    affordable = [
        (share, pm)
        for shape, share in request_shapes(state.projects[0])
        for _, pm in [_cloud_price_per_m_in_preset(0.1, 0.5, 0, shape, 0, "mistral_5")]
        if pm <= 0.20
    ]
    row = compute_revenue_projection(state, False)["projects"][0]
    assert 0 < row["leaked"] < 1e6
    assert row["leaked"] == pytest.approx(sum(s for s, _ in affordable) * 1e6)
    assert row["value_leaked"] == pytest.approx(sum(s * pm for s, pm in affordable))


def test_partial_coverage_is_distinct_from_price_rejection():
    from app_factory import create_test_app
    from flask import render_template

    from presentation.econ import econ_payload
    from presentation.reports import format_projection_report

    state = PlannerState(
        projects=[
            Project(
                1,
                "Long",
                0.1,
                1e6,
                100,
                in_pre="Long doc",
                out_pre="Long doc",
                min_success_rate=0.5,
            )
        ],
        cloud_enabled=True,
        corpo_cloud="command-r7b-12-2024",
    )
    app = create_test_app()
    with app.test_request_context("/econ/brief"):
        html = render_template(
            "partials/econ/brief.html", state=state, panel="A", ep=econ_payload(state)
        )
    assert "Partial cloud coverage" in html
    assert "Priced out" not in html
    assert "48.4% of daily demand has no compatible cloud route" in format_projection_report(
        state, None
    )
