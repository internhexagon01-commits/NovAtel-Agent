"""
intent_router.py — Maps natural-language questions to pipeline intents.

Covers all 56 diagnostic questions across GNSS and INS/IMU domains.
"""

import re

# ── Intent constants ──────────────────────────────────────────────────────────

# GNSS
INTENT_FIRMWARE_VERSION       = "FIRMWARE_VERSION"
INTENT_FIRMWARE_ISSUES        = "FIRMWARE_ISSUES"
INTENT_RECEIVER_RESETS        = "RECEIVER_RESETS"
INTENT_SATELLITE_TRACKING     = "SATELLITE_TRACKING"
INTENT_TIME_TO_FIRST_FIX      = "TIME_TO_FIRST_FIX"
INTENT_POSITION_VALIDITY      = "POSITION_VALIDITY"
INTENT_POSITION_TYPE          = "POSITION_TYPE"
INTENT_POSITION_TYPE_CHANGE   = "POSITION_TYPE_CHANGE"
INTENT_SOLUTION_DEGRADATION   = "SOLUTION_DEGRADATION"
INTENT_SATELLITE_COUNT        = "SATELLITE_COUNT"
INTENT_SAT_COUNT_SUFFICIENCY  = "SAT_COUNT_SUFFICIENCY"
INTENT_CONSTELLATION_TRACKING = "CONSTELLATION_TRACKING"
INTENT_SATELLITE_DROPOUTS     = "SATELLITE_DROPOUTS"
INTENT_CNO_VALUES             = "CNO_VALUES"
INTENT_CNO_STABILITY          = "CNO_STABILITY"
INTENT_SIGNAL_BLOCKAGE        = "SIGNAL_BLOCKAGE"
INTENT_DOP_VALUES             = "DOP_VALUES"
INTENT_DOP_DEGRADATION        = "DOP_DEGRADATION"
INTENT_RF_INTERFERENCE        = "RF_INTERFERENCE"
INTENT_ANTENNA_STATUS         = "ANTENNA_STATUS"
INTENT_ANTENNA_VOLTAGE        = "ANTENNA_VOLTAGE"
INTENT_ANTENNA_CONFIG         = "ANTENNA_CONFIG"
INTENT_DIFF_CORRECTIONS       = "DIFF_CORRECTIONS"
INTENT_DIFF_APPLIED           = "DIFF_APPLIED"
INTENT_DIFF_REJECTED          = "DIFF_REJECTED"
INTENT_CORRECTION_LATENCY     = "CORRECTION_LATENCY"
INTENT_MEASUREMENT_HEALTH     = "MEASUREMENT_HEALTH"
INTENT_PARITY_ERRORS          = "PARITY_ERRORS"
INTENT_POSITION_STDEV         = "POSITION_STDEV"
INTENT_VELOCITY_CONSISTENCY   = "VELOCITY_CONSISTENCY"

# INS / IMU
INTENT_INS_RESETS             = "INS_RESETS"
INTENT_INS_ALIGNMENT          = "INS_ALIGNMENT"
INTENT_INS_SOLUTION_GOOD      = "INS_SOLUTION_GOOD"
INTENT_INS_SOLUTION_STABLE    = "INS_SOLUTION_STABLE"
INTENT_INS_SOLUTION_TYPE      = "INS_SOLUTION_TYPE"
INTENT_INS_CONVERGENCE        = "INS_CONVERGENCE"
INTENT_INS_CONVERGENCE_FLAG   = "INS_CONVERGENCE_FLAG"
INTENT_INS_ALIGN_METHOD       = "INS_ALIGN_METHOD"
INTENT_INS_INITIAL_BIASES     = "INS_INITIAL_BIASES"
INTENT_INS_STATIC_BIASES      = "INS_STATIC_BIASES"
INTENT_INS_UNDETECTED_MOTION  = "INS_UNDETECTED_MOTION"
INTENT_INS_PROFILE            = "INS_PROFILE"
INTENT_INS_PROFILE_SUITABILITY= "INS_PROFILE_SUITABILITY"
INTENT_INS_SEED               = "INS_SEED"
INTENT_ZUPTS                  = "ZUPTS"
INTENT_DMI_UPDATES            = "DMI_UPDATES"
INTENT_ALIGN_UPDATES          = "ALIGN_UPDATES"
INTENT_INS_POS_TYPE_CHANGE    = "INS_POS_TYPE_CHANGE"
INTENT_INS_SAT_COUNT          = "INS_SAT_COUNT"
INTENT_INS_STDEV_COMPARISON   = "INS_STDEV_COMPARISON"
INTENT_INS_BIAS_STABILITY     = "INS_BIAS_STABILITY"
INTENT_GNSS_INS_TRAJECTORY    = "GNSS_INS_TRAJECTORY"
INTENT_IMU_SPACING            = "IMU_SPACING"
INTENT_IMU_VIBRATION          = "IMU_VIBRATION"
INTENT_INS_BIAS_DRIFT         = "INS_BIAS_DRIFT"

# General
INTENT_DOCUMENTATION          = "DOCUMENTATION"
INTENT_LIST_LOGS              = "LIST_LOGS"
INTENT_TIME_RANGE             = "TIME_RANGE"

# ── Keyword rules: (intent, required_any, required_all_optional) ──────────────
# Each rule: (intent, [any-of keywords], [all-of keywords, can be empty])
# Evaluated top-to-bottom; first match wins.

_RULES: list[tuple[str, list[str], list[str]]] = [

    # ── GNSS ─────────────────────────────────────────────────────────────────

    # Firmware
    (INTENT_FIRMWARE_VERSION,
     ["firmware version", "firmware number", "software version", "receiver version",
      "what firmware", "which firmware", "current firmware"],
     []),

    (INTENT_FIRMWARE_ISSUES,
     ["known issue", "firmware bug", "firmware problem", "firmware release note",
      "gnss issue", "known gnss", "associated issue"],
     []),

    # Receiver resets / power
    (INTENT_RECEIVER_RESETS,
     ["reset", "reboot", "power interruption", "power cycle", "unexpected restart",
      "power loss", "warm start", "cold start"],
     []),

    # Satellite tracking after startup
    (INTENT_SATELLITE_TRACKING,
     ["consistently tracking", "tracking after startup", "satellite after startup",
      "track satellite", "tracking satellites"],
     []),

    # Time to first fix
    (INTENT_TIME_TO_FIRST_FIX,
     ["time to first fix", "ttff", "time to valid", "how long to fix",
      "reach valid solution", "reach valid gnss", "time to reach"],
     []),

    # Position validity
    (INTENT_POSITION_VALIDITY,
     ["sol_computed", "valid position solution", "position valid",
      "achieve valid position", "valid gnss solution"],
     []),

    # Position type change over time
    (INTENT_POSITION_TYPE_CHANGE,
     ["position type change", "solution type change", "does the position type",
      "did the position type", "position type over time"],
     []),

    # Position type (what type)
    (INTENT_POSITION_TYPE,
     ["position type", "solution type", "psrdiff", "l1_float", "l1_int",
      "wide_int", "narrow_int", "single point", "gnss position type",
      "reported gnss", "what is the reported"],
     []),

    # Solution degradation periods
    (INTENT_SOLUTION_DEGRADATION,
     ["solution degrad", "solution invalid", "period of degraded", "degraded performance",
      "position degrades", "fix lost", "solution lost"],
     []),

    # Satellite count sufficiency
    (INTENT_SAT_COUNT_SUFFICIENCY,
     ["satellite count sufficient", "enough satellite", "sufficient satellite",
      "adequate satellite", "minimum satellite", "sat count sufficient"],
     []),

    # Constellation tracking
    (INTENT_CONSTELLATION_TRACKING,
     ["constellation", "gps glonass", "galileo", "beidou", "all constellation",
      "enabled constellation", "which constellation"],
     []),

    # Satellite dropouts / cycle slips
    (INTENT_SATELLITE_DROPOUTS,
     ["dropout", "cycle slip", "satellite dropout", "frequent dropout",
      "loss of lock", "satellite loss"],
     []),

    # C/N0 stability
    (INTENT_CNO_STABILITY,
     ["cn0 stable", "cn0 fluctuat", "c/n0 stable", "c/n0 fluctuat",
      "signal strength stable", "carrier noise stable"],
     []),

    # C/N0 values
    (INTENT_CNO_VALUES,
     ["cn0", "c/n0", "carrier to noise", "signal strength", "snr"],
     []),

    # Signal blockage / multipath
    (INTENT_SIGNAL_BLOCKAGE,
     ["blockage", "masking", "multipath", "signal block", "sky obstruct",
      "elevation mask", "signal obstruct"],
     []),

    # DOP degradation / correlation
    (INTENT_DOP_DEGRADATION,
     ["dop correlat", "high dop", "dop degrad", "dop and performance",
      "period of high dop"],
     []),

    # DOP values
    (INTENT_DOP_VALUES,
     ["pdop", "hdop", "vdop", "dop", "dilution of precision"],
     []),

    # RF interference / jamming / spoofing
    (INTENT_RF_INTERFERENCE,
     ["rf interference", "jamming", "jammer", "spoofing", "spoof",
      "interference indicator", "itdetect"],
     []),

    # Antenna status
    (INTENT_ANTENNA_STATUS,
     ["antenna status", "antenna open", "antenna short", "antenna power",
      "antenna fault", "antenna problem"],
     []),

    # Antenna voltage
    (INTENT_ANTENNA_VOLTAGE,
     ["antenna voltage", "supply voltage", "antenna supply", "voltage stable",
      "voltage within spec"],
     []),

    # Antenna config
    (INTENT_ANTENNA_CONFIG,
     ["antenna type", "antenna config", "antenna configured", "antenna model",
      "antenna setting"],
     []),

    # Differential corrections received
    (INTENT_DIFF_CORRECTIONS,
     ["differential correction", "sbas", "rtcm", "rtk correction",
      "correction received", "correction applied", "correction data"],
     []),

    # Differential applied vs rejected
    (INTENT_DIFF_APPLIED,
     ["correction applied", "diff applied", "rtk applied", "sbas applied"],
     []),

    (INTENT_DIFF_REJECTED,
     ["correction rejected", "diff rejected", "rtk rejected", "rejected reason",
      "why rejected", "rejection reason"],
     []),

    # Correction latency
    (INTENT_CORRECTION_LATENCY,
     ["correction latency", "latency of correction", "correction delay",
      "correction age", "data latency"],
     []),

    # Measurement health
    (INTENT_MEASUREMENT_HEALTH,
     ["pseudorange", "carrier phase", "measurement health", "phase measurement",
      "range measurement", "continuous measurement"],
     []),

    # Parity errors
    (INTENT_PARITY_ERRORS,
     ["parity error", "data integrity", "integrity warning", "checksum",
      "data error", "frequent parity"],
     []),

    # Position standard deviation
    (INTENT_POSITION_STDEV,
     ["standard deviation", "stdev", "position accuracy", "position sigma",
      "position uncertainty", "sigma increase"],
     []),

    # Velocity / position consistency
    (INTENT_VELOCITY_CONSISTENCY,
     ["velocity consistent", "position consistent", "velocity plausible",
      "physically plausible", "gnss velocity", "velocity output"],
     []),

    # Satellite count (general, after more specific rules)
    (INTENT_SATELLITE_COUNT,
     ["how many satellite", "number of satellite", "satellites tracked",
      "satellites used", "num_svs", "sv count", "satellite count",
      "minimum satellite", "maximum satellite", "satellites being tracked"],
     []),

    # ── INS / IMU ────────────────────────────────────────────────────────────

    (INTENT_INS_RESETS,
     ["ins reset", "imu reset", "ins power cycle", "ins reboot",
      "ins power interruption", "resets in dataset"],
     []),

    (INTENT_INS_ALIGNMENT,
     ["ins_alignment_complete", "ins alignment complete", "alignment complete",
      "did the system align", "initial alignment", "ins align"],
     []),

    (INTENT_INS_SOLUTION_GOOD,
     ["ins_solution_good", "ins solution good", "when did.*ins.*good",
      "reach ins_solution_good", "when.*solution good"],
     []),

    (INTENT_INS_SOLUTION_STABLE,
     ["ins solution.*remain", "solution remain.*good", "ins stable",
      "ins solution stable", "solution status remain"],
     []),

    (INTENT_INS_SOLUTION_TYPE,
     ["ins solution type", "solution type change", "low.*high accuracy",
      "high.*low accuracy", "accuracy type change"],
     []),

    (INTENT_INS_CONVERGENCE,
     ["system convergence", "when.*convergence", "reach.*convergence",
      "convergence time", "ins convergence"],
     []),

    (INTENT_INS_CONVERGENCE_FLAG,
     ["convergence flag", "is.*convergence.*set", "convergence flag set",
      "entire.*data collection"],
     []),

    (INTENT_INS_ALIGN_METHOD,
     ["alignment method", "how.*align", "initial.*alignment.*method",
      "ins.*reach.*alignment"],
     []),

    (INTENT_INS_INITIAL_BIASES,
     ["initial bias", "initial.*bias.*correct", "bias look correct",
      "initial imu bias"],
     []),

    (INTENT_INS_STATIC_BIASES,
     ["statically estimated", "static.*bias", "bias.*static",
      "static estimation", "statically.*bias"],
     []),

    (INTENT_INS_UNDETECTED_MOTION,
     ["undetected motion", "motion detected", "was there.*motion",
      "unexpected motion"],
     []),

    (INTENT_INS_PROFILE,
     ["ins profile", "imu profile", "what profile", "which profile",
      "profile used", "ins.*profile.*customer"],
     []),

    (INTENT_INS_PROFILE_SUITABILITY,
     ["suitable profile", "most suitable", "profile.*application",
      "profile.*appropriate", "profile suitable"],
     []),

    (INTENT_INS_SEED,
     ["insseed", "ins seed", "seed enabled", "was.*seed.*enabled"],
     []),

    (INTENT_ZUPTS,
     ["zupt", "zero velocity", "zero-velocity update"],
     []),

    (INTENT_DMI_UPDATES,
     ["dmi", "external update", "odometer", "wheel sensor"],
     []),

    (INTENT_ALIGN_UPDATES,
     ["dual antenna", "align update", "heading update", "gnss compass",
      "dual antenna align"],
     []),

    (INTENT_INS_POS_TYPE_CHANGE,
     ["position type.*integer", "integer.*position", "l1_int.*align",
      "wide_int.*narrow_int", "ins position type"],
     []),

    (INTENT_INS_SAT_COUNT,
     ["ins.*satellite", "satellite.*ins", "how many satellite.*ins",
      "ins.*how many satellite"],
     []),

    (INTENT_INS_STDEV_COMPARISON,
     ["stdev.*position update", "standard deviation.*update applied",
      "stdev comparison", "compare.*standard deviation"],
     []),

    (INTENT_INS_BIAS_STABILITY,
     ["bias stable", "bias stability", "ins bias stable",
      "steady state.*bias", "bias during steady"],
     []),

    (INTENT_GNSS_INS_TRAJECTORY,
     ["gnss.*ins.*trajectory", "ins.*gnss.*trajectory", "trajectory.*follow",
      "position trajectory", "gnss and ins position"],
     []),

    (INTENT_IMU_SPACING,
     ["imu spacing", "raw imu.*spacing", "spacing.*imu", "imu data spacing",
      "spacing issue"],
     []),

    (INTENT_IMU_VIBRATION,
     ["vibration", "imu vibration", "raw imu.*vibration", "vibration.*imu"],
     []),

    (INTENT_INS_BIAS_DRIFT,
     ["bias drift", "drift.*vibration", "bias.*vibration profile",
      "bias drift.*change"],
     []),

    # ── General ──────────────────────────────────────────────────────────────

    (INTENT_LIST_LOGS,
     ["list log", "what log", "all log", "log type", "logs in file",
      "logs present", "how many log"],
     []),

    (INTENT_TIME_RANGE,
     ["start time", "end time", "duration", "time range", "how long",
      "file time", "gps time", "utc time"],
     []),
]


def classify_intent(prompt: str) -> str:
    """
    Return the best-matching intent constant for the given prompt.
    Falls back to INTENT_DOCUMENTATION if no rule matches.
    """
    p = prompt.lower().strip()
    # Normalise punctuation for substring matching
    p_clean = re.sub(r"[^\w\s/]", " ", p)

    for intent, any_keywords, all_keywords in _RULES:
        # any_of match
        matched_any = any(kw in p_clean for kw in any_keywords)
        if not matched_any:
            continue
        # all_of guard (optional)
        if all_keywords and not all(kw in p_clean for kw in all_keywords):
            continue
        return intent

    return INTENT_DOCUMENTATION