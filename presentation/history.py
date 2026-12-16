"""Portable snapshots of visible results. Historical values never enter calculations."""

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cloud_policy
from engine.evidence import digest
from engine.market.pricing import current_cloud_pricing_revision
from engine.market.projection import compute_revenue_projection


@lru_cache(maxsize=1)
def revisions():
    root = Path(__file__).resolve().parents[1]

    def fingerprint(files):
        h = sha256()
        for path in sorted(files):
            h.update(path.name.encode())
            h.update(path.read_bytes())
        return h.hexdigest()[:16]

    return dict(
        engine=fingerprint(
            [root / f for f in ("calc.py", "placement.py", "state.py", "cloud_policy.py")]
            + list((root / "engine").glob("*.py"))
        ),
        catalog=fingerprint((root / "data").glob("*.py")),
    )


def snapshot(state):
    p = compute_revenue_projection(state, False)
    return dict(
        volumes=p["volumes_by_unit"],
        cost=p["cost_day"] if p["economics_complete"] else None,
        cloud=p["value_cloud_day"],
        margin=p["margin_day"] if p["economics_complete"] else None,
        models=[dict(key=r["model"].key, rps=r["peak_rps"]) for r in p["models"]],
    )


def history(a, b):
    return dict(
        **revisions(),
        pricing=[
            *current_cloud_pricing_revision(),
            digest([cloud_policy.effective_catalog(), cloud_policy.corpo_presets()]),
        ],
        saved=datetime.now(timezone.utc).isoformat(),
        A=snapshot(a),
        B=snapshot(b) if b else None,
    )
