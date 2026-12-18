"""Engine market pricing."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import NamedTuple

import cloud_policy
from data import (
    CLOUD_MODELS,
    success_rate,
)


def _scheduled_cloud_price(cloud: dict, field: str, profile: dict) -> tuple[float, str]:
    """Resolve published UTC time bands when a workload pins its billing hour.

    Catalog base prices remain a deterministic weekly blend. Callers can provide
    ``pricing_weekday_utc`` (Monday=0) and ``pricing_hour_utc`` for an exact band.
    """
    weekday = profile.get("pricing_weekday_utc")
    hour = profile.get("pricing_hour_utc")
    schedule = cloud.get("peak_schedule_utc", ())
    raw_date = profile.get("pricing_date_utc")
    if raw_date and schedule:
        try:
            billing_date = date.fromisoformat(str(raw_date))
        except ValueError:
            billing_date = None
        if billing_date is not None:
            weekday = billing_date.weekday()
            holiday = profile.get("pricing_is_chinese_public_holiday")
            if holiday is None:
                holiday = any(
                    start <= billing_date.isoformat() <= end
                    for start, end in cloud.get("holiday_date_ranges", ())
                )
            if holiday:
                return max(
                    float(cloud.get(f"off_peak_{field}", cloud[field])), 0.0
                ), "holiday_off_peak"
    if weekday is None or hour is None or not schedule:
        return max(float(cloud[field]), 0.0), "weekly_blend" if schedule else "standard"
    weekday = int(weekday) % 7
    hour = float(hour) % 24
    is_peak = any(
        int(day) == weekday and float(start) <= hour < float(end) for day, start, end in schedule
    )
    band = "peak" if is_peak else "off_peak"
    return max(float(cloud.get(f"{band}_{field}", cloud[field])), 0.0), band


@lru_cache(maxsize=256)
def _pricing_time(value: str) -> datetime:
    """Interpret date-only pricing boundaries as midnight UTC."""
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _as_of(profile: dict) -> datetime:
    when = profile.get("pricing_as_of")
    return _pricing_time(str(when)) if when is not None else datetime.now(timezone.utc)


def _dated_cloud_pricing(cloud: dict, profile: dict) -> tuple[dict, str]:
    """Apply successive *partial* updates. Earlier components remain in effect."""
    return _prices_at(cloud, _as_of(profile))


def _prices_at(cloud: dict, as_of: datetime) -> tuple[dict, str]:
    history = list(cloud.get("pricing_history", ()))
    if successor := cloud.get("future_pricing"):
        history.append(successor)
    prices = dict(cloud)
    effective = "catalog_capture"
    for row in sorted(history, key=lambda r: _pricing_time(r["effective_at"])):
        if _pricing_time(row["effective_at"]) > as_of:
            break
        effective = row["effective_at"]
        prices.update({key: value for key, value in row.items() if key != "effective_at"})
    prices.update(cloud.get("price_overrides", {}))
    return prices, effective


def _lifecycle(cloud: dict, as_of: datetime) -> str:
    if cloud.get("released_at") and as_of < _pricing_time(cloud["released_at"]):
        return "unreleased"
    if cloud.get("retired_at") and as_of >= _pricing_time(cloud["retired_at"]):
        return "retired"
    if cloud.get("redirect_at") and as_of >= _pricing_time(cloud["redirect_at"]):
        return "redirect"
    return "active"


def current_cloud_pricing_revision() -> tuple[str, ...]:
    """Invalidate economics caches at price, release, alias and retirement boundaries."""
    now = datetime.now(timezone.utc)
    return tuple(
        f"{key}:{_lifecycle(row, now)}:{_prices_at(row, now)[1]}"
        for key, row in CLOUD_MODELS.items()
        if any(
            field in row
            for field in (
                "pricing_history",
                "future_pricing",
                "released_at",
                "retired_at",
                "redirect_at",
            )
        )
    )


def _resolve_endpoint(key: str, cloud: dict, as_of: datetime) -> tuple[str, dict] | None:
    status = _lifecycle(cloud, as_of)
    if status == "active":
        return key, cloud
    if status != "redirect":
        return None
    # Saved gateway policies may still refer to a provider alias. Use the actual
    # destination's capabilities, quality and rates, subject to the same allowlist as the requested alias.
    target = cloud["redirect_to"]
    endpoint = cloud_policy.effective_entry(target)
    if endpoint is None or _lifecycle(endpoint, as_of) != "active":
        return None
    if overrides := cloud.get("price_overrides"):
        endpoint["price_overrides"] = {**endpoint.get("price_overrides", {}), **overrides}
        endpoint["price_source"] = "override"
    return target, endpoint


def _exceeds(tokens: float, limit: float) -> bool:
    # Division by a fractional efficiency can turn an exact cap into cap + 1 ulp.
    return tokens > limit and not math.isclose(tokens, limit, rel_tol=0.0, abs_tol=1e-8)


def _fits_request(
    cloud: dict, profile: dict, in_len: float, actual_output: float, reasoning: bool
) -> bool:
    if _exceeds(in_len, cloud.get("max_input_tokens", math.inf)):
        return False
    if not cloud.get("separate_input_output_limits") and _exceeds(
        in_len + actual_output, cloud.get("max_context_tokens", math.inf)
    ):
        return False
    # Generated tokens already include the model's estimated expansion. Do not
    # add a second thinking allowance. Use the lower cap unless thinking is on.
    limit = cloud.get("max_output_tokens", math.inf)
    if profile.get("thinking", reasoning):
        limit = cloud.get("max_thinking_output_tokens", limit)
    return not _exceeds(actual_output, limit)


class _CacheBill(NamedTuple):
    ordinary: float
    reads: float
    writes: float
    mode: str
    ttl: str
    write_price: float


def _cache_bill(
    prices: dict, profile: dict, prefix_hit_rate: float, tier: str, storage: float
) -> _CacheBill | None:
    """Partition one prompt into disjoint ordinary, read and write tokens.

    A rate is a proxy for the shared prefix. Without message boundaries, assume
    the last eligible breakpoint is the end of the prompt (conservative for paid
    writes). A caller with trace data may pass cacheable_prefix_tokens or an exact
    cache_write_tokens value, including zero to suppress new writes.
    """
    length = float(profile["in_len"])
    requested = max(float(profile.get("cache_write_tokens", 0)), 0.0)
    mode = str(profile.get("cache_mode", "explicit" if requested or storage else "implicit"))
    if mode not in {"implicit", "explicit", "disabled"}:
        return None
    disabled = mode == "disabled" or tier in prices.get("cache_disabled_service_tiers", ())
    if disabled:
        return None if requested or storage else _CacheBill(length, 0, 0, "disabled", "", 0)
    automatic = (
        prices.get("automatic_cache_writes")
        and mode == "implicit"
        and tier not in prices.get("cache_write_exempt_tiers", ())
    )
    if prices.get("cache_mode") == "implicit_only" and (
        mode == "explicit" or storage or (requested and not automatic)
    ):
        return None
    if storage and prices.get("cache_storage_per_m_hour") is None:
        return None
    minimum = prices.get("min_cache_tokens", 0)
    prefix = min(length, max(0.0, float(profile.get("cacheable_prefix_tokens", length))))
    shared = min(prefix, length * min(max(prefix_hit_rate, 0.0), 1.0))
    if shared < minimum:
        shared = 0.0
    # Gemini 4 short turns invalidate the prior turn's full trailing window,
    # even if a small amount of new input was appended. Bill that tail once.
    window = prices.get("cache_recompute_tokens", 0)
    recompute = min(shared, window) if length - shared < window else 0.0
    reads = shared - recompute
    if automatic and "cache_write_tokens" not in profile and prefix >= minimum:
        requested = prefix - shared
    writes = min(requested, prefix - shared)
    ttl = str(profile.get("cache_write_ttl", prices.get("default_cache_write_ttl", "")))
    write_field = f"cache_write_{ttl}_per_m" if ttl else "cache_write_per_m"
    if write_field not in prices and ttl == prices.get("default_cache_write_ttl"):
        write_field = "cache_write_per_m"
    price = prices.get(write_field)
    if requested and (price is None or shared + writes < minimum):
        return None
    return _CacheBill(length - reads - writes, reads, writes, mode, ttl, float(price or 0.0))


def _request_prices(
    cloud: dict, profile: dict, as_of: datetime, region: str
) -> tuple[dict, str, str, bool] | None:
    prices, effective = _prices_at(cloud, as_of)
    region = prices.get("region_aliases", {}).get(region, region)
    if (
        region != "default"
        and region not in prices.get("region_price_multipliers", {})
        and region not in prices.get("region_prices", {})
    ):
        return None
    prices.update(prices.get("region_prices", {}).get(region, {}))
    if region in prices.get("region_api_models", {}):
        prices["api_model"] = prices["region_api_models"][region]
    period = "standard"
    if prices.get("peak_schedule_utc"):
        for field in ("in_per_m", "cached_in_per_m", "out_per_m"):
            prices[field], period = _scheduled_cloud_price(prices, field, profile)
    threshold = prices.get("long_context_threshold_tokens", 0)
    length = float(profile["in_len"])
    long = threshold > 0 and (
        length >= threshold
        if prices.get("long_context_threshold_inclusive")
        else length > threshold
    )
    if long:
        prices.update(
            {
                field.removeprefix("long_context_"): value
                for field, value in prices.items()
                if field.startswith("long_context_") and field.endswith("_per_m")
            }
        )
    # Override only contracted components. Specific long-context rates take
    # precedence over a flat negotiated price. Tier/region multipliers still apply.
    overrides = cloud.get("price_overrides", {})
    prices.update(overrides)
    if long:
        prices.update(
            {
                field.removeprefix("long_context_"): value
                for field, value in overrides.items()
                if field.startswith("long_context_")
            }
        )
    return prices, effective, period, long


def _cloud_price_per_m_in_preset(
    difficulty: float,
    min_success: float,
    quality_floor: float,
    profile: dict,
    prefix_hit_rate: float,
    preset_name: str,
    required_capabilities: frozenset[str] = frozenset(),
    quality_domain: str = "general",
) -> tuple[dict | None, float]:
    """Least cost per million useful tokens for one request shape, or (None, inf).

    Cloud quality uses the provider-wide proxy until domain anchors exist. Only
    generated tokens expand. Divide the complete attempt charge by success once.
    """
    in_len = float(profile["in_len"])
    out_len = float(profile["out_len"])
    storage = max(float(profile.get("cache_storage_token_hours", 0.0)), 0.0)
    tier = str(profile.get("cloud_service_tier", "standard"))
    region = str(profile.get("cloud_region", "default"))
    as_of = _as_of(profile)
    best = None
    best_pm = math.inf
    for requested_key, entry in cloud_policy.effective_corpo_models(preset_name):
        endpoint = _resolve_endpoint(requested_key, entry, as_of)
        if endpoint is None:
            continue
        key, cloud = endpoint
        if not required_capabilities.issubset(cloud.get("capabilities") or ()):
            continue
        quality = float(cloud.get("quality", 0.5))
        success = success_rate(quality, difficulty)
        if quality + 1e-9 < quality_floor or success + 1e-9 < min_success:
            continue
        actual_output = out_len / max(float(cloud.get("token_efficiency", 1.0)), 1e-6)
        if not _fits_request(
            cloud, profile, in_len, actual_output, "reasoning" in required_capabilities
        ):
            continue
        resolved = _request_prices(cloud, profile, as_of, region)
        if resolved is None:
            continue
        prices, effective, period, long = resolved
        if tier not in prices.get("supported_service_tiers", ("standard",)):
            continue
        cache = _cache_bill(prices, profile, prefix_hit_rate, tier, storage)
        if cache is None:
            continue
        cached_price = prices["cached_in_per_m"]
        fallback = False
        if cache.mode == "implicit" and prices.get("implicit_cache_price_unverified"):
            # Provider excludes these models from its generic cache discounts.
            fallback = (
                "implicit_cached_in_per_m" not in prices
                and "cached_in_per_m" not in prices.get("price_overrides", {})
            )
            cached_price = prices.get(
                "implicit_cached_in_per_m", prices["in_per_m"] if fallback else cached_price
            )
        service_multiplier = prices.get("service_tier_price_multipliers", {}).get(tier, 1.0)
        region_multiplier = prices.get("region_price_multipliers", {}).get(region, 1.0)
        multiplier = (
            max(
                float(profile.get("cloud_price_multiplier", prices.get("price_multiplier", 1.0))),
                0.0,
            )
            * region_multiplier
        )
        components = prices.get("service_tier_component_multipliers", {}).get(tier, {})
        rates = {
            "in_per_m": (cache.ordinary, prices["in_per_m"]),
            "cached_in_per_m": (cache.reads, cached_price),
            "cache_write_per_m": (cache.writes, cache.write_price),
            "cache_storage_per_m_hour": (storage, prices.get("cache_storage_per_m_hour", 0.0)),
            "out_per_m": (actual_output, prices["out_per_m"]),
        }
        multipliers = {
            field: components.get(
                field, 1.0 if field == "cache_storage_per_m_hour" else service_multiplier
            )
            for field in rates
        }
        # The two factors of 1e6 cancel when normalizing USD/M to useful USD/M.
        charge = multiplier * sum(
            n * rate * multipliers[field] for field, (n, rate) in rates.items()
        )
        price_pm = charge / max(1.0, in_len + out_len) / max(success, 1e-6)
        if price_pm >= best_pm:
            continue
        best_pm = price_pm
        best = prices | {
            "key": key,
            "requested_key": requested_key,
            "success_rate": success,
            "capabilities_unverified": False,
            "long_context_pricing_applied": long,
            "pricing_period": period,
            "price_effective_at": effective,
            "effective_service_tier": tier,
            "effective_region": region,
            **{f"effective_{field}": rate for field, (_, rate) in rates.items()},
            "effective_price_multiplier": multiplier,
            "effective_component_multipliers": multipliers,
            "effective_cache_mode": cache.mode,
            "effective_cache_write_ttl": cache.ttl,
            "cache_price_fallback": fallback,
            "billed_input_tokens": cache.ordinary,
            "billed_cached_input_tokens": cache.reads,
            "billed_cache_write_tokens": cache.writes,
            "actual_output_tokens": actual_output,
            "holiday_calendar_unverified": bool(
                prices.get("peak_schedule_utc")
                and profile.get("pricing_date_utc")
                and str(profile["pricing_date_utc"])[:4]
                not in prices.get("holiday_calendar_years", ())
                and "pricing_is_chinese_public_holiday" not in profile
            ),
        }
    return best, best_pm
