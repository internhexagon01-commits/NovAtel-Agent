"""
kb_query_builders.py — Focused KB query builders for LOG_THEN_KB and KB_ONLY intents.

Each builder takes (log_entry: dict, handler_result: str) -> str.
- log_entry: the session's log entry dict (keys: gnss, ins, events, df, summary, filename)
- handler_result: the markdown string already produced by the deterministic handler (may be "")

Builders extract log facts to produce a focused KB query.
All builders are safe: they never raise and always return a non-empty string.
"""

from __future__ import annotations

from src.intent_router import (
    INTENT_FIRMWARE_ISSUES,
    INTENT_ANTENNA_CONFIG,
    INTENT_DIFF_APPLIED,
    INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY,
    INTENT_MEASUREMENT_HEALTH,
    INTENT_PARITY_ERRORS,
    INTENT_INS_PROFILE_SUITABILITY,
    INTENT_DMI_UPDATES,
    INTENT_ALIGN_UPDATES,
)


def build_kb_query_firmware_issues(log_entry: dict, handler_result: str) -> str:
    try:
        fw = log_entry.get("gnss", {}).get("firmware_version")
        model = log_entry.get("gnss", {}).get("model")
        if fw:
            base = f"NovAtel OEM7 firmware version {fw} known issues release notes"
            if model:
                base += f" {model}"
            return base
    except Exception:
        pass
    return "NovAtel OEM7 firmware known issues release notes"


def build_kb_query_antenna_config(log_entry: dict, handler_result: str) -> str:
    try:
        model = log_entry.get("gnss", {}).get("antenna_model")
        if model:
            return f"NovAtel OEM7 antenna {model} configuration ANTENNAINFO SETANTENNA phase center offset"
    except Exception:
        pass
    return "NovAtel OEM7 antenna configuration ANTENNAINFO SETANTENNA"


def build_kb_query_diff_applied(log_entry: dict, handler_result: str) -> str:
    try:
        g = log_entry.get("gnss", {})
        applied  = g.get("diff_applied_count", 0)
        rejected = g.get("diff_rejected_count", 0)
        total    = applied + rejected
        if total > 0:
            pct = round(100 * applied / total, 1)
            return (
                f"NovAtel OEM7 DIFFSTAT differential correction applied {pct}% "
                "RTCM RTK SBAS correction status"
            )
    except Exception:
        pass
    return "NovAtel OEM7 DIFFSTAT differential correction applied RTCM RTK SBAS"


def build_kb_query_diff_rejected(log_entry: dict, handler_result: str) -> str:
    try:
        reasons = log_entry.get("gnss", {}).get("diff_rejection_reasons", [])
        if reasons:
            reason_str = " ".join(reasons[:3])
            return (
                f"NovAtel OEM7 DIFFSTAT differential correction rejected "
                f"reason codes {reason_str}"
            )
    except Exception:
        pass
    return "NovAtel OEM7 DIFFSTAT differential correction rejected reason codes"


def build_kb_query_correction_latency(log_entry: dict, handler_result: str) -> str:
    try:
        latencies = log_entry.get("gnss", {}).get("correction_latency_values", [])
        if latencies:
            mean_lat = round(sum(latencies) / len(latencies), 2)
            return (
                f"NovAtel OEM7 correction age latency {mean_lat}s "
                "DIFFSTAT RTCMRECV acceptable limits"
            )
    except Exception:
        pass
    return "NovAtel OEM7 correction age latency DIFFSTAT RTCMRECV"


def build_kb_query_measurement_health(log_entry: dict, handler_result: str) -> str:
    try:
        count = log_entry.get("gnss", {}).get("range_records", 0)
        if count > 0:
            return (
                f"NovAtel OEM7 RANGE RANGECMP pseudorange carrier phase "
                "measurement health continuous tracking"
            )
    except Exception:
        pass
    return "NovAtel OEM7 RANGE RANGECMP pseudorange carrier phase measurement health"


def build_kb_query_parity_errors(log_entry: dict, handler_result: str) -> str:
    try:
        g     = log_entry.get("gnss", {})
        count = g.get("range_parity_error_count", 0)
        prns  = g.get("range_parity_error_prns", [])
        if count > 0:
            prn_str = " ".join(prns[:5]) if prns else ""
            return (
                f"NovAtel OEM7 RANGE channel status parity error bit 11 "
                f"{count} errors {prn_str}".strip()
            )
    except Exception:
        pass
    return "NovAtel OEM7 RANGE channel status parity error bits"


def build_kb_query_ins_profile_suitability(log_entry: dict, handler_result: str) -> str:
    try:
        profile = log_entry.get("ins", {}).get("ins_profile")
        if profile:
            return (
                f"NovAtel OEM7 INS profile {profile} INSCONFIG "
                "application suitability recommended use"
            )
    except Exception:
        pass
    return "NovAtel OEM7 INS profile INSCONFIG application suitability"


def build_kb_query_dmi_updates(log_entry: dict, handler_result: str) -> str:
    try:
        count = log_entry.get("ins", {}).get("dmi_count", 0)
        if count > 0:
            return (
                f"NovAtel OEM7 DMI odometer TIMEDWHEELDATA {count} records "
                "integration configuration wheel sensor"
            )
    except Exception:
        pass
    return "NovAtel OEM7 DMI odometer TIMEDWHEELDATA integration configuration"


def build_kb_query_align_updates(log_entry: dict, handler_result: str) -> str:
    try:
        ins = log_entry.get("ins", {})
        g   = log_entry.get("gnss", {})
        count      = ins.get("align_update_count", 0)
        pos_types  = g.get("pos_types_seen", [])
        integer_types = {"NARROW_INT", "WIDE_INT", "L1_INT"}
        had_integer = bool(integer_types & set(pos_types))
        if count == 0 and not had_integer:
            return (
                "NovAtel OEM7 dual antenna ALIGN HEADING HEADING2 "
                "integer ambiguity not achieved configuration"
            )
        return (
            f"NovAtel OEM7 dual antenna ALIGN HEADING HEADING2 "
            f"configuration {count} updates"
        )
    except Exception:
        pass
    return "NovAtel OEM7 dual antenna ALIGN HEADING HEADING2 configuration"


# ── Dispatcher dict ────────────────────────────────────────────────────────────
KB_QUERY_BUILDERS: dict = {
    INTENT_FIRMWARE_ISSUES:         build_kb_query_firmware_issues,
    INTENT_ANTENNA_CONFIG:          build_kb_query_antenna_config,
    INTENT_DIFF_APPLIED:            build_kb_query_diff_applied,
    INTENT_DIFF_REJECTED:           build_kb_query_diff_rejected,
    INTENT_CORRECTION_LATENCY:      build_kb_query_correction_latency,
    INTENT_MEASUREMENT_HEALTH:      build_kb_query_measurement_health,
    INTENT_PARITY_ERRORS:           build_kb_query_parity_errors,
    INTENT_INS_PROFILE_SUITABILITY: build_kb_query_ins_profile_suitability,
    INTENT_DMI_UPDATES:             build_kb_query_dmi_updates,
    INTENT_ALIGN_UPDATES:           build_kb_query_align_updates,
}
