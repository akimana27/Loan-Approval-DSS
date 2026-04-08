"""
LoanGuard DSS — Rule-Based Decision Engine
Updated with new features:
  Added rules for: DebtToIncomeRatio, LoanTerm, MaritalStatus, LoanPurpose
  Kept existing rules for: CreditScore, Income, LoanToIncome, YearsExperience,
                            EmploymentType, Education
"""
from dataclasses import dataclass, field
from typing import List

# ── Hard Reject Rules — automatic denial ────────────────────────────────────
HARD_REJECT_RULES = [
    ('CreditScore',       lambda v: v < 400,          'Credit score critically low (< 400)'),
    ('EmploymentType',    lambda v: v == 'Unemployed', 'Applicant is currently unemployed'),
    ('LoanToIncome',      lambda v: v > 2.0,           'Loan amount exceeds 2× annual income'),
    ('DebtToIncomeRatio', lambda v: v > 0.6,           'Debt-to-income ratio critically high (> 60%)'),
]

# ── Soft Flag Rules — score deductions ──────────────────────────────────────
SOFT_FLAG_RULES = [
    ('CreditScore',       lambda v: v < 500,           'Poor credit score (< 500)',              -20),
    ('CreditScore',       lambda v: 500 <= v < 600,    'Below-average credit score (500–599)',   -10),
    ('LoanToIncome',      lambda v: v > 1.0,           'Loan amount exceeds annual income',      -15),
    ('LoanToIncome',      lambda v: 0.7 < v <= 1.0,   'High loan-to-income ratio (70–100%)',    -8),
    ('Income',            lambda v: v < 30000,         'Low income (< $30,000)',                 -12),
    ('YearsExperience',   lambda v: v < 2,             'Less than 2 years work experience',      -8),
    ('DebtToIncomeRatio', lambda v: 0.4 < v <= 0.6,   'High debt-to-income ratio (40–60%)',     -12),
    ('DebtToIncomeRatio', lambda v: 0.3 < v <= 0.4,   'Moderate debt-to-income ratio (30–40%)', -6),
    ('LoanTerm',          lambda v: v <= 12,           'Very short loan term (≤ 12 months)',     -5),
    ('LoanPurpose',       lambda v: v == 'Medical',    'Medical loan — higher default risk',     -5),
]

# ── Positive Rules — score bonuses ───────────────────────────────────────────
POSITIVE_RULES = [
    ('CreditScore',       lambda v: v >= 750,                    'Excellent credit score (≥ 750)',          +20),
    ('CreditScore',       lambda v: 700 <= v < 750,             'Good credit score (700–749)',              +12),
    ('CreditScore',       lambda v: 650 <= v < 700,             'Above-average credit (650–699)',           +6),
    ('Income',            lambda v: v > 80000,                   'High income (> $80,000)',                 +15),
    ('Income',            lambda v: 55000 < v <= 80000,         'Above-median income ($55k–$80k)',         +8),
    ('LoanToIncome',      lambda v: v < 0.3,                    'Very low loan-to-income ratio (< 30%)',   +15),
    ('LoanToIncome',      lambda v: 0.3 <= v < 0.5,            'Low loan-to-income ratio (30–50%)',       +8),
    ('YearsExperience',   lambda v: v >= 10,                    '10+ years of work experience',            +10),
    ('YearsExperience',   lambda v: 5 <= v < 10,               '5–9 years of work experience',            +5),
    ('EmploymentType',    lambda v: v == 'Salaried',            'Stable salaried employment',              +10),
    ('EmploymentType',    lambda v: v == 'Self-Employed',       'Self-employed (stable income implied)',   +3),
    ('Education',         lambda v: v in ('PhD', 'Masters'),   'Advanced education (Masters/PhD)',         +5),
    ('Education',         lambda v: v == 'Bachelors',           'Bachelor degree holder',                  +2),
    ('DebtToIncomeRatio', lambda v: v <= 0.2,                   'Low debt-to-income ratio (≤ 20%)',       +12),
    ('DebtToIncomeRatio', lambda v: 0.2 < v <= 0.3,            'Manageable debt-to-income (20–30%)',     +6),
    ('MaritalStatus',     lambda v: v == 'Married',             'Married — potential dual income',         +4),
    ('LoanTerm',          lambda v: v >= 36,                    'Reasonable loan term (≥ 36 months)',      +5),
    ('LoanPurpose',       lambda v: v == 'Home Improvement',    'Home improvement — low-risk purpose',     +5),
    ('LoanPurpose',       lambda v: v == 'Education',           'Education loan — investment in future',   +4),
    ('LoanPurpose',       lambda v: v == 'Business',            'Business loan — income generating',       +3),
]


@dataclass
class RuleDecision:
    hard_reject:    bool = False
    hard_reasons:   List[str] = field(default_factory=list)
    flags:          List[str] = field(default_factory=list)
    positives:      List[str] = field(default_factory=list)
    score:          int = 100
    risk_category:  str = 'MEDIUM'
    recommendation: str = 'REVIEW'


def run_rules(applicant: dict) -> RuleDecision:
    dec = RuleDecision()

    # ── Hard rejects ──────────────────────────────────────────────────────────
    for key, cond, reason in HARD_REJECT_RULES:
        val = applicant.get(key)
        if val is not None:
            try:
                if cond(val if isinstance(val, str) else float(val)):
                    dec.hard_reject = True
                    dec.hard_reasons.append(reason)
            except Exception:
                pass

    if dec.hard_reject:
        dec.recommendation = 'REJECT'
        dec.risk_category  = 'CRITICAL'
        dec.score = max(0, dec.score - 60)
        return dec

    # ── Soft flags ────────────────────────────────────────────────────────────
    for key, cond, reason, delta in SOFT_FLAG_RULES:
        val = applicant.get(key)
        if val is not None:
            try:
                if cond(val if isinstance(val, str) else float(val)):
                    dec.flags.append(reason)
                    dec.score += delta
            except Exception:
                pass

    # ── Positives ─────────────────────────────────────────────────────────────
    for key, cond, reason, delta in POSITIVE_RULES:
        val = applicant.get(key)
        if val is not None:
            try:
                if cond(val if isinstance(val, str) else float(val)):
                    dec.positives.append(reason)
                    dec.score += delta
            except Exception:
                pass

    dec.score = max(0, min(200, dec.score))

    if dec.score >= 130:
        dec.risk_category = 'LOW';          dec.recommendation = 'APPROVE'
    elif dec.score >= 100:
        dec.risk_category = 'MEDIUM';       dec.recommendation = 'APPROVE'
    elif dec.score >= 75:
        dec.risk_category = 'MEDIUM-HIGH';  dec.recommendation = 'REVIEW'
    else:
        dec.risk_category = 'HIGH';         dec.recommendation = 'REJECT'

    return dec


def combined_decision(applicant: dict, ml_proba: float) -> dict:
    """
    Blends rule-based score (60%) with ML probability (40%).
    Hard rejects always override the blend.
    """
    rule_dec = run_rules(applicant)
    ml_risk  = (1 - ml_proba) * 100
    blend    = round(rule_dec.score * 0.60 + ml_risk * 0.40, 1)

    if rule_dec.hard_reject:
        final, risk = 'REJECT', 'CRITICAL'
    elif blend >= 115:
        final, risk = 'APPROVE', 'LOW'
    elif blend >= 95:
        final, risk = 'APPROVE', 'MEDIUM'
    elif blend >= 75:
        final, risk = 'REVIEW',  'MEDIUM-HIGH'
    else:
        final, risk = 'REJECT',  'HIGH'

    return {
        'decision':         final,
        'risk_level':       risk,
        'rule_score':       rule_dec.score,
        'ml_default_prob':  round(ml_proba * 100, 1),
        'blended_score':    blend,
        'hard_reject':      rule_dec.hard_reject,
        'hard_reasons':     rule_dec.hard_reasons,
        'flags':            rule_dec.flags,
        'positives':        rule_dec.positives,
    }