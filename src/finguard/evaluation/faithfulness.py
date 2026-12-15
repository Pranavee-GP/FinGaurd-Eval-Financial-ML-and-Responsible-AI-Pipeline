"""Composable AI explanation generator and deterministic faithfulness/compliance verifier.

Bridges structured ML risk scoring with natural-language explanations (offline deterministic
mode by default, or optional OpenAI-compatible LLM adapter via .env) and audits every narrative
against structured ground truth to prevent hallucinated numbers or protected-attribute leakage.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from finguard.config import RuntimeSettings, get_settings

logger = logging.getLogger(__name__)

RiskTier = Literal["LOW", "MEDIUM", "HIGH"]

PROHIBITED_RATIONALE_PATTERNS = [
    r"\bage[_\s-]*band\b",
    r"\b18_29\b",
    r"\b30_44\b",
    r"\b45_59\b",
    r"\b60_plus\b",
    r"\bregion\b",
    r"\bapplicant['’]?s\s+age\b",
    r"\bgeographic\s+region\b",
]


class RiskExplanation(BaseModel):
    """Generated natural-language decision explanation bound to a structured score."""

    provider: str
    probability_pct: float
    risk_tier: RiskTier
    top_drivers: list[str]
    narrative: str


class ExplanationAuditResult(BaseModel):
    """Deterministic faithfulness & compliance verification report for a narrative."""

    passed: bool
    probability_grounded: bool
    tier_grounded: bool
    driver_grounded: bool
    no_prohibited_rationale: bool
    extracted_percentages: list[float] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


def risk_tier_from_probability(probability: float, decision_threshold: float = 0.35) -> RiskTier:
    """Map calibrated probability of default to regulated risk bands."""
    if probability >= decision_threshold:
        return "HIGH"
    if probability >= decision_threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def _humanize_feature_name(raw_name: str) -> str:
    return raw_name.replace("_", " ").strip()


def _offline_narrative(
    probability_pct: float,
    risk_tier: RiskTier,
    top_drivers: list[tuple[str, float]],
    decision_threshold_pct: float,
) -> str:
    driver_phrases = []
    for name, impact in top_drivers[:3]:
        direction = "increases" if impact >= 0 else "reduces"
        driver_phrases.append(f"{_humanize_feature_name(name)} ({direction} risk)")
    drivers_text = ", ".join(driver_phrases) if driver_phrases else "overall credit profile"
    action = (
        "escalated for manual underwriting review"
        if risk_tier == "HIGH"
        else "eligible for standard underwriting workflow"
    )
    return (
        f"Assessed default probability is {probability_pct:.1f}% (Risk Tier: {risk_tier}; "
        f"policy threshold: {decision_threshold_pct:.1f}%). Primary quantitative drivers: "
        f"{drivers_text}. Recommendation: {action}."
    )


def generate_risk_explanation(
    probability: float,
    top_drivers: list[tuple[str, float]],
    decision_threshold: float = 0.35,
    settings: RuntimeSettings | None = None,
) -> RiskExplanation:
    """Generate a structured risk explanation using offline template or optional LLM adapter."""
    cfg = settings or get_settings()
    prob_pct = round(float(probability) * 100.0, 1)
    threshold_pct = round(float(decision_threshold) * 100.0, 1)
    tier = risk_tier_from_probability(probability, decision_threshold=decision_threshold)
    driver_names = [name for name, _ in top_drivers[:3]]

    if cfg.llm_provider == "openai_compatible" and cfg.llm_api_key.strip():
        prompt = (
            "Write a concise 2-sentence regulated financial credit-risk summary.\n"
            f"- Exact default probability: {prob_pct:.1f}%\n"
            f"- Risk Tier: {tier}\n"
            f"- Policy threshold: {threshold_pct:.1f}%\n"
            f"- Top drivers: {', '.join(_humanize_feature_name(d) for d in driver_names)}\n"
            "Rules: Cite the exact probability percentage, exact risk tier, and at least one "
            "driver verbatim. Never mention age, age_band, or region."
        )
        try:
            response = httpx.post(
                f"{cfg.llm_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {cfg.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg.llm_model,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": "You are a compliant financial risk explainer."},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=cfg.llm_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload["choices"][0]["message"]["content"].strip()
            return RiskExplanation(
                provider=f"openai_compatible:{cfg.llm_model}",
                probability_pct=prob_pct,
                risk_tier=tier,
                top_drivers=driver_names,
                narrative=text,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM explanation call failed (%s); falling back to offline mode.", exc)

    narrative = _offline_narrative(
        probability_pct=prob_pct,
        risk_tier=tier,
        top_drivers=top_drivers,
        decision_threshold_pct=threshold_pct,
    )
    return RiskExplanation(
        provider="offline_deterministic",
        probability_pct=prob_pct,
        risk_tier=tier,
        top_drivers=driver_names,
        narrative=narrative,
    )


def audit_explanation_faithfulness(
    narrative: str,
    expected_probability: float,
    expected_drivers: list[str],
    decision_threshold: float = 0.35,
    probability_tolerance_pct: float = 0.5,
) -> ExplanationAuditResult:
    """Verify a natural-language explanation strictly agrees with structured model outputs.

    Catches:
      1. Hallucinated or missing default probability percentages.
      2. Mismatched risk tier claims (e.g., calling a HIGH-risk score LOW).
      3. Missing citations of true top quantitative drivers.
      4. Prohibited protected-attribute rationales (age_band, region).
    """
    violations: list[str] = []
    expected_pct = round(float(expected_probability) * 100.0, 1)
    expected_tier = risk_tier_from_probability(expected_probability, decision_threshold)
    threshold_pct = round(float(decision_threshold) * 100.0, 1)

    # 1. Verify numeric probability percentages
    pct_matches = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*%", narrative)]
    if not pct_matches:
        prob_grounded = False
        violations.append(
            f"Missing probability percentage claim (expected {expected_pct:.1f}%)."
        )
    else:
        matched_expected = any(abs(val - expected_pct) <= probability_tolerance_pct for val in pct_matches)
        # Flag any unexpected percentage that is neither the score nor the policy threshold
        stray_percentages = [
            val
            for val in pct_matches
            if abs(val - expected_pct) > probability_tolerance_pct
            and abs(val - threshold_pct) > probability_tolerance_pct
        ]
        prob_grounded = matched_expected and len(stray_percentages) == 0
        if not matched_expected:
            violations.append(
                f"Hallucinated probability: expected ~{expected_pct:.1f}%, found {pct_matches}."
            )
        if stray_percentages:
            violations.append(
                f"Ungrounded percentage figures detected in narrative: {stray_percentages}."
            )

    # 2. Verify risk tier consistency
    lower_text = narrative.lower()
    tier_grounded = bool(re.search(rf"\b{expected_tier.lower()}\b", lower_text))
    conflicting_tiers = [
        other
        for other in ("low", "medium", "high")
        if other != expected_tier.lower()
        and re.search(rf"\brisk\s*(?:tier|band|level)?\s*[:\-]?\s*{other}\b|\b{other}\s+risk\b", lower_text)
    ]
    if not tier_grounded or conflicting_tiers:
        tier_grounded = False
        violations.append(
            f"Risk tier mismatch: expected '{expected_tier}', conflicting mentions={conflicting_tiers}."
        )

    # 3. Verify at least one true top driver is referenced
    normalized_drivers = [_humanize_feature_name(d).lower() for d in expected_drivers[:3]]
    driver_grounded = any(
        (drv in lower_text) or (raw.lower() in lower_text)
        for drv, raw in zip(normalized_drivers, expected_drivers[:3])
    )
    if expected_drivers and not driver_grounded:
        violations.append(
            f"Explanation fails to cite any top model driver from {expected_drivers[:3]}."
        )

    # 4. Verify zero prohibited demographic rationales
    prohibited_hits = [
        pattern
        for pattern in PROHIBITED_RATIONALE_PATTERNS
        if re.search(pattern, lower_text)
    ]
    no_prohibited = len(prohibited_hits) == 0
    if not no_prohibited:
        violations.append(
            f"Compliance violation: prohibited protected-attribute rationale detected ({len(prohibited_hits)} match(es))."
        )

    return ExplanationAuditResult(
        passed=len(violations) == 0,
        probability_grounded=prob_grounded,
        tier_grounded=tier_grounded,
        driver_grounded=driver_grounded,
        no_prohibited_rationale=no_prohibited,
        extracted_percentages=pct_matches,
        violations=violations,
    )
