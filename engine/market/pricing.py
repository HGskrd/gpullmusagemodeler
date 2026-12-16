"""Engine market pricing."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Optional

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


def _pricing_time(value: str) -> datetime:
    """Interpret date-only pricing boundaries as midnight UTC."""
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _dated_cloud_pricing(cloud: dict, profile: dict) -> tuple[dict, str]:
    """Resolve current or historical rates, retaining customer price overrides."""
    successor = cloud.get("future_pricing")
    history = list(cloud.get("pricing_history", ()))
    if isinstance(successor, dict):
        history.append(successor)
    if not history or cloud.get("price_source") == "override":
        return cloud, "catalog_capture"
    raw_as_of = profile.get("pricing_as_of")
    try:
        as_of = _pricing_time(str(raw_as_of)) if raw_as_of else datetime.now(timezone.utc)
    except ValueError:
        return cloud, "catalog_capture"
    dated_rows = [(_pricing_time(row["effective_at"]), row) for row in history]
    eligible = [(effective, row) for effective, row in dated_rows if effective <= as_of]
    if not eligible:
        return cloud, "catalog_capture"
    _, selected = max(eligible, key=lambda pair: pair[0])
    prices = dict(cloud)
    prices.update({key: value for key, value in selected.items() if key != "effective_at"})
    return prices, str(selected["effective_at"])


def current_cloud_pricing_revision() -> tuple[str, ...]:
    """Invalidate economics caches when a catalog tariff crosses a boundary."""
    profile = {"pricing_as_of": datetime.now(timezone.utc).isoformat()}
    return tuple(
        _dated_cloud_pricing(row, profile)[1]
        for row in CLOUD_MODELS.values()
        if row.get("pricing_history") or row.get("future_pricing")
    )


def _cloud_price_per_m_in_preset(
    difficulty: float,
    min_success: float,
    quality_floor: float,
    profile: dict,
    prefix_hit_rate: float,
    preset_name: str,
    required_capabilities: frozenset[str] = frozenset(),
    quality_domain: str = "general",
) -> tuple[Optional[dict], float]:
    """Cheapest cloud model in the active corpo preset that can serve a project with the
    given (difficulty, min_success_rate). ``quality_domain`` is accepted so the local and
    cloud paths share one project contract; cloud entries currently fall back to their
    global catalog quality until provider-domain anchors are added. Effective $/M is computed apples-to-apples with
    on-prem: sticker price × (1 / token_efficiency). A cloud is eligible only if
    success_rate(cloud.quality, difficulty) ≥ min_success_rate.

    Returns (cloud_info_or_None, effective_price_per_m). None when no compatible cloud
    exists in the catalog — i.e. spillover is *blocked* for this project."""
    in_len = float(profile["in_len"])
    out_len = float(profile["out_len"])
    potential_cached = in_len * min(max(prefix_hit_rate, 0.0), 1.0)
    tokens_per_req = max(1.0, in_len + out_len)
    requested_cache_write = max(float(profile.get("cache_write_tokens", 0.0)), 0.0)
    service_tier = str(profile.get("cloud_service_tier", "standard"))
    cache_storage_token_hours = max(float(profile.get("cache_storage_token_hours", 0.0)), 0.0)

    best: Optional[tuple[float, dict]] = None
    for key, cloud in cloud_policy.effective_corpo_models(preset_name):
        priced_cloud, price_effective_at = _dated_cloud_pricing(cloud, profile)
        as_of = profile.get("pricing_as_of")
        if as_of and cloud.get("released_at") and str(as_of) < str(cloud["released_at"]):
            continue
        cache_disabled = service_tier in priced_cloud.get("cache_disabled_service_tiers", ())
        if (cache_disabled or priced_cloud.get("cache_mode") == "implicit_only") and (
            requested_cache_write > 0 or cache_storage_token_hours > 0
        ):
            continue
        cached = 0.0 if cache_disabled else potential_cached
        # Cache creation uses the remaining input budget. Provider write rates
        # include the input charge for these tokens.
        cache_write_tokens = min(requested_cache_write, max(0.0, in_len - cached))
        uncached = max(0.0, in_len - cached - cache_write_tokens)
        # Most cloud entries carry no capability list. Missing data is unknown, not
        # "can do nothing": such entries pass the gate and are flagged unverified.
        listed_capabilities = cloud.get("capabilities")
        capabilities_unverified = listed_capabilities is None and bool(required_capabilities)
        if listed_capabilities is not None and not (
            required_capabilities <= frozenset(listed_capabilities)
        ):
            continue
        cloud_quality = float(cloud.get("quality", 0.5))
        cloud_eff = max(float(cloud.get("token_efficiency", 1.0)), 1e-6)
        if cloud_quality + 1e-9 < quality_floor:
            continue
        cloud_success = success_rate(cloud_quality, difficulty)
        if cloud_success + 1e-9 < min_success:
            continue
        actual_output = out_len / cloud_eff
        if in_len > float(cloud.get("max_input_tokens", math.inf)):
            continue
        if in_len + actual_output > float(cloud.get("max_context_tokens", math.inf)):
            continue
        if actual_output > float(cloud.get("max_output_tokens", math.inf)):
            continue
        threshold = max(float(priced_cloud.get("long_context_threshold_tokens", 0.0) or 0.0), 0.0)
        threshold_inclusive = bool(priced_cloud.get("long_context_threshold_inclusive", False))
        long_context_pricing = threshold > 0.0 and (
            in_len >= threshold if threshold_inclusive else in_len > threshold
        )

        def tier_price(field: str, base_field: str) -> float:
            value = priced_cloud.get(field) if long_context_pricing else None
            return max(float(priced_cloud[base_field] if value is None else value), 0.0)

        input_price, pricing_period = _scheduled_cloud_price(priced_cloud, "in_per_m", profile)
        cached_input_price, _ = _scheduled_cloud_price(priced_cloud, "cached_in_per_m", profile)
        output_price, _ = _scheduled_cloud_price(priced_cloud, "out_per_m", profile)
        if long_context_pricing:
            input_price = tier_price("long_context_in_per_m", "in_per_m")
            cached_input_price = tier_price("long_context_cached_in_per_m", "cached_in_per_m")
            output_price = tier_price("long_context_out_per_m", "out_per_m")
        ttl = str(profile.get("cache_write_ttl", priced_cloud.get("default_cache_write_ttl", "")))
        write_field = f"cache_write_{ttl}_per_m" if ttl else "cache_write_per_m"
        if write_field not in priced_cloud and ttl == priced_cloud.get("default_cache_write_ttl"):
            write_field = "cache_write_per_m"
        if cache_write_tokens > 0 and write_field not in priced_cloud:
            continue
        cache_write_price = (
            tier_price(f"long_context_{write_field}", write_field)
            if write_field in priced_cloud
            else 0.0
        )
        cache_storage_price = max(float(priced_cloud.get("cache_storage_per_m_hour", 0.0)), 0.0)
        supported_tiers = priced_cloud.get("supported_service_tiers")
        if supported_tiers is not None and service_tier not in supported_tiers:
            continue
        region = str(profile.get("cloud_region", "default"))
        service_multiplier = max(
            float(priced_cloud.get("service_tier_price_multipliers", {}).get(service_tier, 1.0)),
            0.0,
        )
        region_multiplier = max(
            float(priced_cloud.get("region_price_multipliers", {}).get(region, 1.0)), 0.0
        )
        price_multiplier = max(
            float(profile.get("cloud_price_multiplier", priced_cloud.get("price_multiplier", 1.0))),
            0.0,
        )
        price_multiplier *= region_multiplier
        component_overrides = priced_cloud.get("service_tier_component_multipliers", {}).get(
            service_tier, {}
        )
        component_multipliers = {
            field: max(
                float(
                    component_overrides.get(
                        field, 1.0 if field == "cache_storage_per_m_hour" else service_multiplier
                    )
                ),
                0.0,
            )
            for field in (
                "in_per_m",
                "cached_in_per_m",
                "cache_write_per_m",
                "cache_storage_per_m_hour",
                "out_per_m",
            )
        }
        sticker = price_multiplier * (
            (uncached / 1e6) * input_price * component_multipliers["in_per_m"]
            + (cached / 1e6) * cached_input_price * component_multipliers["cached_in_per_m"]
            + (cache_write_tokens / 1e6)
            * cache_write_price
            * component_multipliers["cache_write_per_m"]
            + (cache_storage_token_hours / 1e6)
            * cache_storage_price
            * component_multipliers["cache_storage_per_m_hour"]
            + (actual_output / 1e6) * output_price * component_multipliers["out_per_m"]
        )
        # Token efficiency affects generated tokens, not the fixed prompt payload.
        # Retry-adjust cloud and on-prem routes symmetrically. A route with
        # success probability p consumes 1/p attempts per completed useful task.
        price_pm = sticker / (tokens_per_req / 1e6) / max(cloud_success, 1e-6)
        if best is None or price_pm < best[0]:
            best = (
                price_pm,
                cloud
                | {
                    "key": key,
                    "success_rate": cloud_success,
                    "capabilities_unverified": capabilities_unverified,
                    "long_context_pricing_applied": long_context_pricing,
                    "pricing_period": pricing_period,
                    "price_effective_at": price_effective_at,
                    "effective_service_tier": service_tier,
                    "effective_region": region,
                    "effective_in_per_m": input_price,
                    "effective_cached_in_per_m": cached_input_price,
                    "effective_cache_write_per_m": cache_write_price,
                    "effective_cache_storage_per_m_hour": cache_storage_price,
                    "effective_out_per_m": output_price,
                    "effective_price_multiplier": price_multiplier,
                    "effective_component_multipliers": component_multipliers,
                    "effective_cache_write_ttl": ttl,
                    "billed_input_tokens": uncached,
                    "billed_cached_input_tokens": cached,
                    "billed_cache_write_tokens": cache_write_tokens,
                    "actual_output_tokens": actual_output,
                    "holiday_calendar_unverified": bool(
                        priced_cloud.get("peak_schedule_utc")
                        and profile.get("pricing_date_utc")
                        and str(profile["pricing_date_utc"])[:4]
                        not in priced_cloud.get("holiday_calendar_years", ())
                        and "pricing_is_chinese_public_holiday" not in profile
                    ),
                },
            )

    if best is None:
        return None, math.inf
    return best[1], best[0]
