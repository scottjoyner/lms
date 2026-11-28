"""Hermetic boundary coverage for the benchmark reliability selection gate.

Every metric in this module is synthetic. No benchmark subprocess, endpoint,
model, or GPU is involved; selection is exercised as a pure function.
"""

from __future__ import annotations

import math

import pytest

from lms_agent_bench.fleet_loadout_entrypoint import (
    _reliability_failures,
    select_loadout,
)

CANDIDATE = {
    "candidate_id": "candidate-1",
    "engine": "llama.cpp",
    "backend": "cpu",
    "model": {"id": "model.gguf", "path": "/models/model.gguf"},
    "context_tokens": 4096,
    "parallel_slots": 1,
}
PLAN = {
    "observation_fingerprint": "sha256:" + "1" * 64,
    "plan_fingerprint": "sha256:" + "2" * 64,
    "candidates": [CANDIDATE],
    "rejected_candidates": [],
}

NUMERIC_LABELS = {
    "fewer_than_three_valid_trials",
    "incomplete_measurement_matrix",
    "trial_retry_rate_above_0.25",
    "throughput_trial_cv_above_0.20",
    "ttft_trial_cv_above_0.35",
    "throughput_relative_mad_above_0.25",
    "ttft_relative_mad_above_0.25",
    "benchmark_process_failed",
}
ALL_RELIABILITY_LABELS = NUMERIC_LABELS | {
    "measurement_reliability_gate_failed",
    "reliability_fingerprint_missing_or_invalid",
}
NUMERIC_FIELDS = (
    "valid_trials",
    "sample_completeness",
    "trial_retry_rate",
    "trial_tps_cv",
    "trial_ttft_cv",
    "tps_relative_mad",
    "ttft_relative_mad",
    "benchmark_exit_code",
)

# Field -> failure emitted when the field is absent or unparseable.
FIELD_LABELS = {
    "reliability_pass": "measurement_reliability_gate_failed",
    "reliability_fingerprint": "reliability_fingerprint_missing_or_invalid",
    "valid_trials": "fewer_than_three_valid_trials",
    "sample_completeness": "incomplete_measurement_matrix",
    "trial_retry_rate": "trial_retry_rate_above_0.25",
    "trial_tps_cv": "throughput_trial_cv_above_0.20",
    "trial_ttft_cv": "ttft_trial_cv_above_0.35",
    "tps_relative_mad": "throughput_relative_mad_above_0.25",
    "ttft_relative_mad": "ttft_relative_mad_above_0.25",
    "benchmark_exit_code": "benchmark_process_failed",
}


def passing_metrics():
    """A synthetic row that clears every reliability gate inside the limits."""
    return {
        "candidate_id": "candidate-1",
        "ok_rate": "1.0",
        "eval_score_avg": "1.0",
        "eval_ok_rate": "1.0",
        "tps_med": "20.0",
        "ttft_med": "0.4",
        "memory_headroom_ratio": "0.25",
        "concurrency_ok": "true",
        "streaming_ok": "true",
        "cancellation_ok": "true",
        "crash_count": "0",
        "benchmark_exit_code": "0",
        "reliability_pass": "true",
        "reliability_fingerprint": "sha256:" + "3" * 64,
        "valid_trials": "3",
        "required_trials": "3",
        "trial_attempts": "3",
        "trial_retry_rate": "0.0",
        "sample_completeness": "1.0",
        "success_wilson_lower_95": "0.90",
        "trial_tps_cv": "0.03",
        "trial_ttft_cv": "0.04",
        "tps_relative_mad": "0.02",
        "ttft_relative_mad": "0.02",
    }


def at_threshold_metrics():
    """Every adjustable metric sits exactly on its published boundary."""
    metrics = passing_metrics()
    metrics.update(
        {
            "valid_trials": "3",
            "sample_completeness": "1.0",
            "trial_retry_rate": "0.25",
            "trial_tps_cv": "0.20",
            "trial_ttft_cv": "0.35",
            "tps_relative_mad": "0.25",
            "ttft_relative_mad": "0.25",
        }
    )
    return metrics


def reliability_labels(item):
    return set(item["hard_failures"]) & ALL_RELIABILITY_LABELS


def test_all_metrics_exactly_at_threshold_are_admitted():
    metrics = at_threshold_metrics()
    assert _reliability_failures(metrics) == []

    artifact = select_loadout(PLAN, [metrics])
    assert artifact["selected"] is not None
    assert artifact["selected"]["eligible"] is True
    assert artifact["selected"]["gates"]["measurement_reliability"] is True
    assert reliability_labels(artifact["selected"]) == set()


@pytest.mark.parametrize(
    "field,value,label",
    [
        ("trial_retry_rate", "0.250001", "trial_retry_rate_above_0.25"),
        ("trial_tps_cv", "0.200001", "throughput_trial_cv_above_0.20"),
        ("trial_ttft_cv", "0.350001", "ttft_trial_cv_above_0.35"),
        ("tps_relative_mad", "0.250001", "throughput_relative_mad_above_0.25"),
        ("ttft_relative_mad", "0.250001", "ttft_relative_mad_above_0.25"),
    ],
)
def test_just_above_a_maximum_is_denied_with_only_that_failure(field, value, label):
    metrics = at_threshold_metrics()
    metrics[field] = value
    assert _reliability_failures(metrics) == [label]

    artifact = select_loadout(PLAN, [metrics])
    assert artifact["selected"] is None
    assert reliability_labels(artifact["ranked_results"][0]) == {label}


@pytest.mark.parametrize(
    "field,value,label",
    [
        ("valid_trials", "2", "fewer_than_three_valid_trials"),
        ("sample_completeness", "0.999999", "incomplete_measurement_matrix"),
    ],
)
def test_just_below_a_minimum_is_denied_with_only_that_failure(field, value, label):
    metrics = at_threshold_metrics()
    metrics[field] = value
    assert _reliability_failures(metrics) == [label]

    artifact = select_loadout(PLAN, [metrics])
    assert artifact["selected"] is None
    assert reliability_labels(artifact["ranked_results"][0]) == {label}


@pytest.mark.parametrize("field,label", sorted(FIELD_LABELS.items()))
def test_missing_reliability_field_fails_closed(field, label):
    metrics = passing_metrics()
    metrics.pop(field)
    assert _reliability_failures(metrics) == [label]


@pytest.mark.parametrize("field,label", sorted(FIELD_LABELS.items()))
def test_unparseable_reliability_field_fails_closed(field, label):
    metrics = passing_metrics()
    metrics[field] = "not-a-number"
    assert _reliability_failures(metrics) == [label]


def test_empty_metrics_row_is_denied_by_every_reliability_gate():
    artifact = select_loadout(PLAN, [{"candidate_id": "candidate-1"}])
    ranked = artifact["ranked_results"][0]
    assert artifact["selected"] is None
    assert ranked["eligible"] is False
    assert ranked["gates"]["measurement_reliability"] is False
    assert reliability_labels(ranked) == ALL_RELIABILITY_LABELS


@pytest.mark.parametrize("token", ["nan", "NaN", "inf", "-inf", "1e400", "Infinity"])
def test_nonfinite_numeric_fields_can_never_bypass_a_gate(token):
    metrics = passing_metrics()
    for field in NUMERIC_FIELDS:
        metrics[field] = token

    failures = _reliability_failures(metrics)
    assert set(failures) == NUMERIC_LABELS, (
        f"non-finite token {token!r} must fail every numeric gate, got {failures}"
    )

    # The public selection path must reject the row rather than raise or select it.
    artifact = select_loadout(PLAN, [metrics])
    assert artifact["selected"] is None


@pytest.mark.parametrize("field,label", [
    ("valid_trials", "fewer_than_three_valid_trials"),
    ("benchmark_exit_code", "benchmark_process_failed"),
])
@pytest.mark.parametrize("token", ["inf", "-inf", "1e400"])
def test_infinite_integer_fields_fail_closed_without_crashing(field, label, token):
    metrics = passing_metrics()
    metrics[field] = token
    # Regression: int(float("inf")) raised an uncaught OverflowError.
    assert _reliability_failures(metrics) == [label]


@pytest.mark.parametrize(
    "value,accepted",
    [
        ("true", True),
        ("TRUE ", True),
        ("1", True),
        ("yes", True),
        ("pass", True),
        ("passed", True),
        ("false", False),
        ("0", False),
        ("", False),
        ("true-ish", False),
    ],
)
def test_reliability_pass_literal_boundary(value, accepted):
    metrics = passing_metrics()
    metrics["reliability_pass"] = value
    assert (_reliability_failures(metrics) == []) is accepted


def test_fingerprint_format_boundary():
    metrics = passing_metrics()
    digest = "a" * 64

    metrics["reliability_fingerprint"] = ("SHA256:" + digest.upper()).upper()
    assert _reliability_failures(metrics) == []  # case is normalized

    for malformed in (
        " sha256:" + digest,
        "sha256:" + digest + " ",
        "sha256:" + digest[:-1],
        "sha256:" + digest + "0",
        "md5:" + digest,
        digest,
    ):
        metrics["reliability_fingerprint"] = malformed
        assert _reliability_failures(metrics) == [
            "reliability_fingerprint_missing_or_invalid"
        ]


def test_nonfinite_reliability_score_does_not_inflate_ranking():
    baseline = passing_metrics()
    baseline["reliability_score"] = "0.0"
    expected = select_loadout(PLAN, [baseline])["selected"]["score"]
    assert math.isfinite(expected)

    malformed = passing_metrics()
    malformed["reliability_score"] = "nan"
    score = select_loadout(PLAN, [malformed])["selected"]["score"]
    assert math.isfinite(score)
    assert score == expected  # non-finite score is treated as zero, not as a bonus
