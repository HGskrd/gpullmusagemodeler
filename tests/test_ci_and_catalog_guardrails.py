"""Repository-wide CI, deployment, code-hygiene, and catalog schema guardrails.

Enforces invariants across every module, model, artifact, GPU, cloud model, and
use-case definition so structural regressions fail fast without per-entry glue.
"""

from __future__ import annotations

import ast
import math
import re
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from app_factory import create_test_app

from data import (
    CLOUD_MODELS,
    CORPO_CLOUD_PRESETS,
    DIST_PRESETS,
    GPUS,
    MODEL_ARTIFACT_PROFILES,
    MODEL_QUANTIZATION_PROFILES,
    MODELS,
    PRECISIONS,
    PROJECT_PRESETS,
    SPEC_METHODS,
)
from data.hardware import MAX_GPUS_PER_POOL
from data.hardware_picker import UNAVAILABLE_HARDWARE, purchasable_gpu_keys
from data.model_archive import ARCHIVED_MODELS
from data.quality import QUALITY_DOMAINS
from tests.test_architecture import LAYERS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _top_level_python_units() -> set[str]:
    files = {p.name for p in REPO_ROOT.glob("*.py")}
    packages = {
        p.name
        for p in REPO_ROOT.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and p.name not in {"tests", "build", "dist"}
        and (p / "__init__.py").exists()
    }
    return files | packages


def _extract_compileall_targets(text: str) -> list[str]:
    match = re.search(r"python -m compileall -q ([^\n`]+)", text)
    assert match is not None, "compileall command not found"
    return match.group(1).strip().split()


def _parse_iso_date_or_ts(raw: str) -> None:
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    datetime.fromisoformat(normalized)


# ---------------------------------------------------------------------------
# CI, tooling, deployment, and static code-hygiene alignment
# ---------------------------------------------------------------------------


def test_compileall_mypy_and_architecture_layers_match_real_modules():
    expected_units = _top_level_python_units()
    expected_roots = {u.removesuffix(".py") for u in expected_units}

    # 1. Architecture layers cover every top-level module/package.
    assert set(LAYERS) == expected_roots

    # 2. Every compileall command matches the real filesystem (no stale paths).
    for rel in (".github/workflows/ci.yml", "AGENTS.md", "README.md"):
        targets = _extract_compileall_targets((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert len(targets) == len(set(targets)), f"duplicate compileall target in {rel}"
        assert set(targets) == expected_units, f"compileall targets drifted in {rel}"
        for target in targets:
            assert (REPO_ROOT / target).exists(), f"stale compileall path {target!r} in {rel}"

    # 3. pyproject.toml [tool.mypy] files cover every top-level unit.
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    mypy_match = re.search(r"\[tool\.mypy\].*?files\s*=\s*\[(.*?)\]", pyproject, re.S)
    assert mypy_match is not None, "[tool.mypy] files list not found"
    mypy_files = re.findall(r'"([^"]+)"', mypy_match.group(1))
    assert set(mypy_files) == expected_units, "mypy files list drifted from repository modules"


def test_deployment_configs_pin_single_worker_and_consistent_port():
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")

    # Default port 5014 must match everywhere.
    assert 'or "5014"' in app_src
    assert "PORT=5014" in env_example
    assert "PORT=5014" in dockerfile
    assert "EXPOSE 5014" in dockerfile
    assert "PORT:-5014" in compose

    # Single-worker invariant must remain pinned in every deployment manifest.
    assert "WEB_CONCURRENCY=1" in env_example
    assert "WEB_CONCURRENCY=1" in dockerfile
    assert 'WEB_CONCURRENCY: "1"' in compose


def test_requirement_files_pin_exact_dependency_versions():
    for rel in ("requirements.txt", "requirements-dev.txt"):
        lines = [
            line.strip()
            for line in (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert lines, f"{rel} is empty"
        for line in lines:
            assert "==" in line, f"unpinned dependency {line!r} in {rel}"


def test_engine_does_not_hardcode_gpu_key_capability_allowlists():
    pattern = re.compile(r"\bgpu\.key\s+(?:in|==)\s*[\{\[\'\"(]")
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "engine").rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], f"hardcoded GPU key allowlist in engine/: {offenders}"


def test_web_routes_do_not_parse_raw_request_numbers_or_mutate_state_lists_in_place():
    raw_parse = re.compile(r"\b(?:int|float)\s*\(\s*request\.")
    list_mutate = re.compile(
        r"\b(?:state|s|panel_a|panel_b)\."
        r"(?:models|gpus|projects|use_case_defs|in_dist|out_dist)\."
        r"(?:append|extend|pop|remove|clear|insert|sort)\("
    )
    parse_offenders: list[str] = []
    mutate_offenders: list[str] = []
    for path in sorted((REPO_ROOT / "web").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        # Ensure AST parses cleanly while scanning lines.
        ast.parse(source)
        for lineno, line in enumerate(source.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if raw_parse.search(line):
                parse_offenders.append(f"{path.name}:{lineno}: {stripped}")
            if list_mutate.search(line):
                mutate_offenders.append(f"{path.name}:{lineno}: {stripped}")
    assert parse_offenders == [], f"bare int()/float() on request in web/: {parse_offenders}"
    assert mutate_offenders == [], f"direct state list mutation in web/: {mutate_offenders}"


# ---------------------------------------------------------------------------
# Universal catalog invariants (all models, artifacts, drafts, GPUs, cloud, use cases)
# ---------------------------------------------------------------------------


def test_every_model_geometry_modality_and_precision_is_structurally_valid():
    for key, model in MODELS.items():
        assert model.key == key, key
        assert model.layers > 0, key
        assert model.hidden_size > 0, key
        assert model.total_params > 0 and math.isfinite(model.total_params), key
        assert 0 < model.active_params <= model.total_params, key
        assert model.max_context_tokens > 0, key
        assert model.num_heads > 0, key
        assert 0 <= model.kv_heads <= model.num_heads, key
        assert model.native_precision_key in PRECISIONS, key

        # Hybrid layer schedules must never exceed total layer count or omit window sizes.
        if model.local_attention_layers:
            assert model.local_attention_window > 0, key
        assert model.local_attention_layers + model.linear_attention_layers <= model.layers, key
        if model.kv_layers:
            assert model.kv_layers <= model.layers, key

        # Exclusive workload kind; non-text models never carry text speculative profiles.
        kind_flags = (model.is_asr_model, model.is_embedding_model, model.is_decision_model)
        assert sum(kind_flags) <= 1, f"ambiguous workload kind on {key}"
        if any(kind_flags):
            assert model.speculative_profiles == (), f"non-text model {key} carries drafters"


def test_every_checkpoint_artifact_is_well_formed_and_never_claims_invalid_fp4_compute():
    for registry_name, registry in (
        ("MODEL_ARTIFACT_PROFILES", MODEL_ARTIFACT_PROFILES),
        ("MODEL_QUANTIZATION_PROFILES", MODEL_QUANTIZATION_PROFILES),
    ):
        for (model_key, ident), profile in registry.items():
            label = f"{registry_name}[{model_key!r}, {ident!r}]"
            assert model_key in MODELS or model_key in ARCHIVED_MODELS, label
            assert profile.total_weight_bytes > 0 and math.isfinite(profile.total_weight_bytes), (
                label
            )
            assert profile.precision_key in PRECISIONS, label
            assert (
                profile.host_weight_bytes_override is None
                or profile.host_weight_bytes_override >= 0
            ), label
            if profile.compute_precision_shares:
                shares = profile.compute_precision_shares
                assert all(v >= 0 and math.isfinite(v) for v in shares.values()), label
                assert sum(shares.values()) == pytest.approx(1.0, abs=0.02), label
                desc = f"{profile.label} {profile.quant_algo}".lower()
                if any(tok in desc for tok in ("w4a16", "int4", "int8", "q4_k", "iq2", "ternary")):
                    assert shares.get("fp4", 0.0) == 0.0, (
                        f"integer/ternary artifact {label} must not claim native FP4 compute"
                    )


def test_every_speculative_profile_has_valid_bounds_and_monotone_survival():
    for key, model in MODELS.items():
        seen_methods: set[str] = set()
        for prof in model.speculative_profiles:
            tag = f"{key}/{prof.method}"
            assert prof.method in SPEC_METHODS, tag
            assert prof.method not in seen_methods, f"duplicate spec method {tag}"
            seen_methods.add(prof.method)
            assert prof.default_k >= 1, tag
            assert 0.0 < prof.acceptance_alpha < 1.0, tag
            assert prof.draft_params >= 0 and math.isfinite(prof.draft_params), tag
            assert prof.exact_weight_bytes >= 0 and math.isfinite(prof.exact_weight_bytes), tag
            assert prof.kv_overhead >= 0 and math.isfinite(prof.kv_overhead), tag
            if prof.active_params > 0 and prof.draft_params > 0:
                assert prof.active_params <= prof.draft_params * 1.001, tag
            if prof.supported_ks:
                assert all(k >= 1 for k in prof.supported_ks), tag
                assert len(prof.supported_ks) == len(set(prof.supported_ks)), tag
                assert prof.default_k in prof.supported_ks, tag
            for k, alpha in prof.acceptance_alpha_by_k:
                assert k >= 1 and 0.0 < alpha < 1.0, (tag, k, alpha)
            for k, curve in prof.prefix_survival_by_k:
                assert k >= 1 and len(curve) >= 1, (tag, k)
                for prev, curr in zip(curve, curve[1:]):
                    assert 0.0 <= curr <= prev <= 1.0, f"non-monotone survival {tag} k={k}: {curve}"


def test_archived_model_successor_chains_are_valid_and_acyclic():
    for key, entry in ARCHIVED_MODELS.items():
        assert key not in MODELS, f"archived key {key} still in live MODELS"
        successor = entry.replaced_by
        if not successor:
            continue
        visited = {key}
        current: str | None = successor
        while current in ARCHIVED_MODELS:
            assert current not in visited, f"cyclic archive chain at {key} -> {current}"
            visited.add(current)
            current = ARCHIVED_MODELS[current].replaced_by
        assert current in MODELS, f"archived {key} successor {current!r} missing from MODELS"


def test_every_gpu_entry_and_picker_constraint_is_valid():
    selectable_keys = set(purchasable_gpu_keys())
    reference_only_keys = set(UNAVAILABLE_HARDWARE)
    assert selectable_keys.isdisjoint(reference_only_keys)

    for key, gpu in GPUS.items():
        assert gpu.key == key, key
        assert gpu.mem > 0 and math.isfinite(gpu.mem), key
        assert gpu.bw > 0 and math.isfinite(gpu.bw), key
        assert gpu.bf16 > 0 and math.isfinite(gpu.bf16), key
        assert gpu.node_size >= 1, key
        assert gpu.min_count >= 1 and gpu.count_multiple >= 1, key
        assert gpu.min_count % gpu.count_multiple == 0, key
        assert gpu.min_count <= MAX_GPUS_PER_POOL, key
        assert gpu.default_tco_per_gpu_hour >= 0 and math.isfinite(gpu.default_tco_per_gpu_hour), (
            key
        )
        assert gpu.fp8 is None or (gpu.fp8 >= 0 and math.isfinite(gpu.fp8)), key
        assert gpu.fp4 is None or (gpu.fp4 >= 0 and math.isfinite(gpu.fp4)), key

    # Reference-only / unavailable GPUs must fail closed at the /gpu/add boundary.
    client = create_test_app(REQUEST_RATE_LIMIT=100_000).test_client()
    headers = {"X-Tab-ID": str(uuid.uuid4())}
    for key in sorted(reference_only_keys):
        resp = client.post(
            "/gpu/add",
            data={"gpu_type": key, "count": str(GPUS[key].min_count)},
            headers=headers,
        )
        assert resp.status_code == 400, f"unavailable GPU {key!r} accepted by /gpu/add"


def test_every_cloud_model_has_valid_pricing_dates_limits_and_redirects():
    date_keys = (
        "terms_reviewed_at",
        "pricing_captured_at",
        "released_at",
        "retired_at",
        "redirect_at",
    )
    for key, row in CLOUD_MODELS.items():
        assert row.get("label") and row.get("vendor") and row.get("api_model"), key
        assert row.get("terms_reviewed_at") and row.get("terms_sources"), key
        assert row.get("max_context_tokens", 0) > 0, key
        if row.get("max_output_tokens") and not row.get("separate_input_output_limits"):
            assert row["max_output_tokens"] <= row["max_context_tokens"], key

        in_price = row["in_per_m"]
        out_price = row["out_per_m"]
        assert in_price >= 0 and out_price >= 0, key
        assert math.isfinite(in_price) and math.isfinite(out_price), key
        if row.get("cached_in_per_m") is not None:
            assert 0 <= row["cached_in_per_m"] <= in_price, key

        for dkey in date_keys:
            val = row.get(dkey)
            if val:
                _parse_iso_date_or_ts(str(val))
        for hist in row.get("pricing_history") or ():
            for dkey in ("effective_from", "effective_until", "effective_at"):
                if hist.get(dkey):
                    _parse_iso_date_or_ts(str(hist[dkey]))
        future = row.get("future_pricing")
        if isinstance(future, dict):
            for dkey in ("effective_from", "effective_at"):
                if future.get(dkey):
                    _parse_iso_date_or_ts(str(future[dkey]))

        # Redirect chains must resolve cleanly inside CLOUD_MODELS without cycles.
        redir = row.get("redirect_to")
        if redir:
            visited = {key}
            cur = redir
            while cur:
                assert cur in CLOUD_MODELS, f"cloud {key} redirects to missing {cur!r}"
                assert cur not in visited, f"cyclic cloud redirect at {key} -> {cur}"
                visited.add(cur)
                cur = CLOUD_MODELS[cur].get("redirect_to")

    for preset_key, preset in CORPO_CLOUD_PRESETS.items():
        for model_key in preset.get("models") or ():
            assert model_key in CLOUD_MODELS, (
                f"cloud preset {preset_key!r} references missing {model_key!r}"
            )


def test_every_use_case_preset_has_valid_weights_distributions_and_bounds():
    valid_domains = set(QUALITY_DOMAINS)
    seen_keys: set[str] = set()
    for preset in PROJECT_PRESETS:
        key = preset["key"]
        assert key not in seen_keys, f"duplicate preset {key!r}"
        seen_keys.add(key)
        assert preset["in_pre"] in DIST_PRESETS, key
        assert preset["out_pre"] in DIST_PRESETS, key
        assert 0.0 <= float(preset.get("prefix_hit_rate", 0.0)) <= 1.0, key
        assert 0.0 <= float(preset["difficulty"]) <= 1.0, key
        assert 0.0 < float(preset["min_success_rate"]) <= 1.0, key
        assert float(preset["tokens_day"]) >= 0 and math.isfinite(float(preset["tokens_day"])), key
        weights = preset.get("quality_weights") or {}
        if weights:
            assert set(weights) <= valid_domains, (key, set(weights) - valid_domains)
            assert all(w > 0 and math.isfinite(w) for w in weights.values()), (key, weights)
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3), (key, weights)
