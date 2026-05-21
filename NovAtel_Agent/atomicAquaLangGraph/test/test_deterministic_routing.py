"""
test_deterministic_routing.py — Property-based and unit tests for the
deterministic query routing feature.

Feature: deterministic-query-routing
Design properties: 1–12 (see design.md)

Run with:
    pytest atomicAquaLangGraph/test/test_deterministic_routing.py -v
"""

from __future__ import annotations

import json
import random
import sys
import os
from unittest import mock

import polars as pl
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.intent_router import (
    classify_intent,
    _RULES,
    INTENT_DOCUMENTATION,
    INTENT_FIRMWARE_VERSION, INTENT_FIRMWARE_ISSUES,
    INTENT_RECEIVER_RESETS, INTENT_SATELLITE_TRACKING,
    INTENT_TIME_TO_FIRST_FIX, INTENT_POSITION_VALIDITY, INTENT_POSITION_TYPE,
    INTENT_POSITION_TYPE_CHANGE, INTENT_SOLUTION_DEGRADATION, INTENT_SATELLITE_COUNT,
    INTENT_SAT_COUNT_SUFFICIENCY, INTENT_CONSTELLATION_TRACKING, INTENT_SATELLITE_DROPOUTS,
    INTENT_CNO_VALUES, INTENT_CNO_STABILITY, INTENT_SIGNAL_BLOCKAGE, INTENT_DOP_VALUES,
    INTENT_DOP_DEGRADATION, INTENT_RF_INTERFERENCE, INTENT_ANTENNA_STATUS, INTENT_ANTENNA_VOLTAGE,
    INTENT_ANTENNA_CONFIG, INTENT_DIFF_CORRECTIONS, INTENT_DIFF_APPLIED, INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY, INTENT_MEASUREMENT_HEALTH, INTENT_PARITY_ERRORS,
    INTENT_POSITION_STDEV, INTENT_VELOCITY_CONSISTENCY,
    INTENT_INS_RESETS, INTENT_INS_ALIGNMENT, INTENT_INS_SOLUTION_GOOD,
    INTENT_INS_SOLUTION_STABLE, INTENT_INS_SOLUTION_TYPE, INTENT_INS_CONVERGENCE,
    INTENT_INS_CONVERGENCE_FLAG, INTENT_INS_ALIGN_METHOD, INTENT_INS_INITIAL_BIASES,
    INTENT_INS_STATIC_BIASES, INTENT_INS_UNDETECTED_MOTION, INTENT_INS_PROFILE,
    INTENT_INS_PROFILE_SUITABILITY, INTENT_INS_SEED, INTENT_ZUPTS, INTENT_DMI_UPDATES,
    INTENT_ALIGN_UPDATES, INTENT_INS_POS_TYPE_CHANGE, INTENT_INS_SAT_COUNT,
    INTENT_INS_STDEV_COMPARISON, INTENT_INS_BIAS_STABILITY, INTENT_GNSS_INS_TRAJECTORY,
    INTENT_IMU_SPACING, INTENT_IMU_VIBRATION, INTENT_INS_BIAS_DRIFT,
    INTENT_LIST_LOGS, INTENT_TIME_RANGE,
)
from src.log_handlers import (
    build_gnss_index,
    build_ins_index,
    HANDLER_DISPATCH,
    KB_DISPATCH,
    LOG_THEN_KB_DISPATCH,
    LOG_THEN_KB_HANDLERS,
)
from src.kb_query_builders import KB_QUERY_BUILDERS

# ── Constants ─────────────────────────────────────────────────────────────────

ALL_KNOWN_INTENTS: set[str] = {
    INTENT_DOCUMENTATION,
    INTENT_FIRMWARE_VERSION, INTENT_FIRMWARE_ISSUES,
    INTENT_RECEIVER_RESETS, INTENT_SATELLITE_TRACKING,
    INTENT_TIME_TO_FIRST_FIX, INTENT_POSITION_VALIDITY, INTENT_POSITION_TYPE,
    INTENT_POSITION_TYPE_CHANGE, INTENT_SOLUTION_DEGRADATION, INTENT_SATELLITE_COUNT,
    INTENT_SAT_COUNT_SUFFICIENCY, INTENT_CONSTELLATION_TRACKING, INTENT_SATELLITE_DROPOUTS,
    INTENT_CNO_VALUES, INTENT_CNO_STABILITY, INTENT_SIGNAL_BLOCKAGE, INTENT_DOP_VALUES,
    INTENT_DOP_DEGRADATION, INTENT_RF_INTERFERENCE, INTENT_ANTENNA_STATUS, INTENT_ANTENNA_VOLTAGE,
    INTENT_ANTENNA_CONFIG, INTENT_DIFF_CORRECTIONS, INTENT_DIFF_APPLIED, INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY, INTENT_MEASUREMENT_HEALTH, INTENT_PARITY_ERRORS,
    INTENT_POSITION_STDEV, INTENT_VELOCITY_CONSISTENCY,
    INTENT_INS_RESETS, INTENT_INS_ALIGNMENT, INTENT_INS_SOLUTION_GOOD,
    INTENT_INS_SOLUTION_STABLE, INTENT_INS_SOLUTION_TYPE, INTENT_INS_CONVERGENCE,
    INTENT_INS_CONVERGENCE_FLAG, INTENT_INS_ALIGN_METHOD, INTENT_INS_INITIAL_BIASES,
    INTENT_INS_STATIC_BIASES, INTENT_INS_UNDETECTED_MOTION, INTENT_INS_PROFILE,
    INTENT_INS_PROFILE_SUITABILITY, INTENT_INS_SEED, INTENT_ZUPTS, INTENT_DMI_UPDATES,
    INTENT_ALIGN_UPDATES, INTENT_INS_POS_TYPE_CHANGE, INTENT_INS_SAT_COUNT,
    INTENT_INS_STDEV_COMPARISON, INTENT_INS_BIAS_STABILITY, INTENT_GNSS_INS_TRAJECTORY,
    INTENT_IMU_SPACING, INTENT_IMU_VIBRATION, INTENT_INS_BIAS_DRIFT,
    INTENT_LIST_LOGS, INTENT_TIME_RANGE,
}

# All keys that must always be present in the GNSS_Index
GNSS_INDEX_REQUIRED_KEYS: list[str] = [
    # Original keys
    "firmware_version", "model", "hw_version", "version_raw",
    "rxstatus_count",
    "bestpos_count", "sol_status_counts", "pos_type_counts", "pos_types_seen",
    "num_svs_min", "num_svs_max", "num_svs_mean",
    "stdev_lat_min", "stdev_lat_max", "stdev_lat_mean",
    "pos_type_changes", "invalid_periods",
    "cno_min", "cno_max", "cno_mean", "cno_stdev", "low_cno_events", "constellations_seen",
    "pdop_min", "pdop_max", "pdop_mean", "hdop_min", "hdop_max", "vdop_min", "vdop_max",
    "high_dop_periods",
    "range_records",
    "speed_min", "speed_max", "speed_mean",
    "sbasinfo_count", "rtcmrecv_count", "diffstat_count", "rtkstatus_count", "rtkvel_count",
    "reset_events",
    # New extension keys (Task 1)
    "antenna_model", "antenna_offset_h", "antenna_offset_e", "antenna_offset_n",
    "diff_applied_count", "diff_rejected_count", "diff_rejection_reasons",
    "correction_latency_values",
    "range_parity_error_count", "range_parity_error_prns",
    "jamming_indicator_max", "spoofing_indicator_max",
]


# ── Helpers / factories ───────────────────────────────────────────────────────

def make_empty_log_entry() -> dict:
    """Minimal log entry with all sub-dicts present but empty."""
    return {
        "df":       pl.DataFrame(),
        "summary":  "",
        "filename": "",
        "events":   {
            "spoofing": [], "jamming": [], "antenna_open": [], "antenna_shorted": [],
            "position_invalid": [], "tracking_degraded": [], "tracking_critical": [],
            "itdetect_interference": [],
        },
        "gnss":     {},
        "ins":      {},
    }


def make_minimal_polars_df() -> pl.DataFrame:
    """Empty DataFrame with the columns that build_gnss_index expects."""
    return pl.DataFrame({
        "log_name":       pl.Series([], dtype=pl.Utf8),
        "log_name_upper": pl.Series([], dtype=pl.Utf8),
        "log_name_raw":   pl.Series([], dtype=pl.Utf8),
        "fields_raw":     pl.Series([], dtype=pl.Utf8),
        "fields_parsed":  pl.Series([], dtype=pl.List(pl.Utf8)),
        "utc_time":       pl.Series([], dtype=pl.Utf8),
        "week":           pl.Series([], dtype=pl.Int64),
        "seconds":        pl.Series([], dtype=pl.Float64),
        "rx_status":      pl.Series([], dtype=pl.Utf8),
        "time_status":    pl.Series([], dtype=pl.Utf8),
        "port":           pl.Series([], dtype=pl.Utf8),
        "seq":            pl.Series([], dtype=pl.Int64),
        "idle_pct":       pl.Series([], dtype=pl.Float64),
    })


# ── Property 1: Classifier always returns a known intent ─────────────────────
# Feature: deterministic-query-routing, Property 1: classifier always returns known intent

@given(st.text(min_size=1))
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_classify_intent_always_returns_known_intent(prompt: str):
    result = classify_intent(prompt)
    assert isinstance(result, str), "classify_intent must return a string"
    assert len(result) > 0, "classify_intent must return a non-empty string"
    assert result in ALL_KNOWN_INTENTS, f"Unknown intent returned: {result!r}"


# ── Property 2: Keyword rules produce correct intent ─────────────────────────
# Feature: deterministic-query-routing, Property 2: keyword rules produce correct intent

@given(st.sampled_from(_RULES))
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_keyword_rule_matches_correct_intent(rule):
    intent, keywords, all_keywords = rule
    keyword = random.choice(keywords)
    prompt = f"test query {keyword} end"
    result = classify_intent(prompt)
    # Either this intent matched, or a higher-priority rule also matched the keyword
    if result != intent:
        # Verify a higher-priority rule genuinely matches
        p_clean = prompt.lower()
        for higher_intent, higher_kws, _ in _RULES:
            if higher_intent == intent:
                break
            if any(kw in p_clean for kw in higher_kws):
                return  # legitimate higher-priority match
        pytest.fail(
            f"Keyword '{keyword}' for intent {intent!r} returned {result!r} "
            "with no higher-priority rule matching"
        )


# ── Property 4: Handler safety on empty input ─────────────────────────────────
# Feature: deterministic-query-routing, Property 4: handler safety on empty input

@given(st.sampled_from(
    list(HANDLER_DISPATCH.values()) + list(LOG_THEN_KB_HANDLERS.values())
))
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_handler_never_raises_on_empty_entry(handler):
    empty_entry = make_empty_log_entry()
    result = handler(empty_entry)
    assert isinstance(result, dict), "Handler must return a dict"
    assert "result" in result, "Handler dict must have 'result' key"
    assert isinstance(result["result"], str), "'result' must be a string"
    assert len(result["result"]) > 0, "'result' must be non-empty"


# ── Property 6: GNSS_Index always contains all expected keys ─────────────────
# Feature: deterministic-query-routing, Property 6: GNSS_Index always contains all expected keys

def test_gnss_index_always_has_all_keys_on_empty_df():
    """Deterministic test: empty DataFrame must produce all required keys."""
    df = make_minimal_polars_df()
    result = build_gnss_index(df)
    missing = [k for k in GNSS_INDEX_REQUIRED_KEYS if k not in result]
    assert not missing, f"GNSS_Index missing keys: {missing}"


# ── Property 7: Index builder determinism ────────────────────────────────────
# Feature: deterministic-query-routing, Property 7: index builder determinism

def test_gnss_index_is_deterministic():
    df = make_minimal_polars_df()
    assert build_gnss_index(df) == build_gnss_index(df)


def test_ins_index_is_deterministic():
    df = make_minimal_polars_df()
    assert build_ins_index(df) == build_ins_index(df)


# ── Property 8: Index dict JSON round-trip ───────────────────────────────────
# Feature: deterministic-query-routing, Property 8: index dict JSON round-trip

def test_gnss_index_json_round_trip():
    df = make_minimal_polars_df()
    original = build_gnss_index(df)
    assert json.loads(json.dumps(original)) == original


def test_ins_index_json_round_trip():
    df = make_minimal_polars_df()
    original = build_ins_index(df)
    assert json.loads(json.dumps(original)) == original


# ── Property 10: KB query builder never raises on None facts ─────────────────
# Feature: deterministic-query-routing, Property 10: KB query builder never raises on None

@given(st.sampled_from(list(KB_QUERY_BUILDERS.values())))
@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
def test_kb_query_builder_never_raises_on_empty_entry(builder):
    empty_entry = {"gnss": {}, "ins": {}, "events": {}}
    result = builder(empty_entry, "")
    assert isinstance(result, str), "Builder must return a string"
    assert len(result) > 0, "Builder must return a non-empty string"


# ── Property 11: Dispatch sets are mutually exclusive ────────────────────────
# Feature: deterministic-query-routing, Property 11: dispatch sets are mutually exclusive

def test_dispatch_sets_are_mutually_exclusive():
    handler_keys = set(HANDLER_DISPATCH.keys())
    assert handler_keys & KB_DISPATCH == set(), \
        f"HANDLER_DISPATCH and KB_DISPATCH overlap: {handler_keys & KB_DISPATCH}"
    assert handler_keys & LOG_THEN_KB_DISPATCH == set(), \
        f"HANDLER_DISPATCH and LOG_THEN_KB_DISPATCH overlap: {handler_keys & LOG_THEN_KB_DISPATCH}"
    assert KB_DISPATCH & LOG_THEN_KB_DISPATCH == set(), \
        f"KB_DISPATCH and LOG_THEN_KB_DISPATCH overlap: {KB_DISPATCH & LOG_THEN_KB_DISPATCH}"


# ── Structural unit tests ─────────────────────────────────────────────────────

def test_all_log_then_kb_intents_have_handlers():
    """Every intent in LOG_THEN_KB_DISPATCH must have a handler in LOG_THEN_KB_HANDLERS."""
    missing = LOG_THEN_KB_DISPATCH - set(LOG_THEN_KB_HANDLERS.keys())
    assert not missing, f"LOG_THEN_KB intents missing handlers: {missing}"


def test_all_log_then_kb_intents_have_kb_builders():
    """Every intent in LOG_THEN_KB_DISPATCH must have a KB query builder."""
    missing = LOG_THEN_KB_DISPATCH - set(KB_QUERY_BUILDERS.keys())
    assert not missing, f"LOG_THEN_KB intents missing KB builders: {missing}"


def test_kb_dispatch_intents_have_kb_builders():
    """Every intent in KB_DISPATCH must have a KB query builder."""
    missing = KB_DISPATCH - set(KB_QUERY_BUILDERS.keys())
    assert not missing, f"KB_ONLY intents missing KB builders: {missing}"


def test_backward_compat_alias():
    """_KB_AUGMENT_INTENTS in main.py must equal LOG_THEN_KB_DISPATCH."""
    # Import here to avoid circular import issues at module level
    from src import main as main_module
    assert main_module._KB_AUGMENT_INTENTS is LOG_THEN_KB_DISPATCH, \
        "_KB_AUGMENT_INTENTS must be the same object as LOG_THEN_KB_DISPATCH"
