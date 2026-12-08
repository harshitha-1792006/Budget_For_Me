"""Phase 6/7: Zero-LLM Union Budget Jargon Buster Glossary & Term Matcher."""

from __future__ import annotations

import re

BUDGET_JARGON: dict[str, str] = {
    "Budget Estimates (BE)": "Projected government receipts and spending proposed for the upcoming financial year.",
    "Revised Estimates (RE)": "Mid-year updated estimates of receipts and expenditure for the current financial year.",
    "Fiscal Deficit": "The gap between total government expenditure and total non-borrowed receipts, expressed as % of GDP.",
    "Capital Expenditure (Capex)": "Long-term spending on physical assets like highways, railways, ports, schools, and hospitals.",
    "Standard Deduction": "A flat deduction subtracted from gross salary income before calculating income tax.",
    "Section 87A Rebate": "Tax rebate reducing income tax payable to zero for resident individuals below the notified income limit.",
    "TDS": "Tax Deducted at Source — tax deducted by a payer (e.g., employer or bank) before making a payment.",
    "TCS": "Tax Collected at Source — tax collected by a seller or remitter (e.g., foreign remittances) at the time of transaction.",
    "BCD": "Basic Customs Duty — the standard import tariff levied on goods entering India.",
    "AIDC": "Agriculture Infrastructure and Development Cess — an earmarked cess on specified imports/fuels to fund agri-infrastructure.",
    "SWS": "Social Welfare Surcharge — an additional surcharge levied on customs duty to fund social welfare schemes.",
    "KCC": "Kisan Credit Card — a short-term institutional credit facility for farmers, fishermen, and dairy farmers.",
    "CGTMSE": "Credit Guarantee Trust for Micro and Small Enterprises — provides collateral-free loan guarantees to MSMEs.",
    "SCSS": "Senior Citizen Savings Scheme — a government-backed small savings scheme offering regular interest to senior citizens.",
    "FRBM": "Fiscal Responsibility and Budget Management Act — law setting targets to control India's fiscal deficit and debt.",
    "MSME": "Micro, Small and Medium Enterprises — businesses classified by investment and annual turnover thresholds.",
    "SHG": "Self-Help Group — community-based micro-enterprise collectives, largely led by rural women.",
    "PMJAY": "Pradhan Mantri Jan Arogya Yojana — public health insurance scheme providing hospitalisation cover.",
}

_TERM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Budget Estimates (BE)", re.compile(r"\b(?:budget\s+estimates?|BE)\b")),
    ("Revised Estimates (RE)", re.compile(r"\b(?:revised\s+estimates?|RE)\b")),
    ("Fiscal Deficit", re.compile(r"\bfiscal\s+deficit\b", re.IGNORECASE)),
    ("Capital Expenditure (Capex)", re.compile(r"\b(?:capital\s+expenditure|capex)\b", re.IGNORECASE)),
    ("Standard Deduction", re.compile(r"\bstandard\s+deduction\b", re.IGNORECASE)),
    ("Section 87A Rebate", re.compile(r"\b(?:rebate|87A)\b", re.IGNORECASE)),
    ("TDS", re.compile(r"\b(?:TDS|tax\s+deduction\s+at\s+source|tax\s+deducted\s+at\s+source)\b", re.IGNORECASE)),
    ("TCS", re.compile(r"\b(?:TCS|tax\s+collected\s+at\s+source|tax\s+collect\s+at\s+source)\b", re.IGNORECASE)),
    ("BCD", re.compile(r"\b(?:BCD|basic\s+customs?\s+duty)\b", re.IGNORECASE)),
    ("AIDC", re.compile(r"\b(?:AIDC|agriculture\s+infrastructure\s+and\s+development\s+cess)\b", re.IGNORECASE)),
    ("SWS", re.compile(r"\b(?:SWS|social\s+welfare\s+surcharge)\b", re.IGNORECASE)),
    ("KCC", re.compile(r"\b(?:KCC|kisan\s+credit\s+card)\b", re.IGNORECASE)),
    ("CGTMSE", re.compile(r"\b(?:CGTMSE|credit\s+guarantee\s+(?:trust|cover))\b", re.IGNORECASE)),
    ("SCSS", re.compile(r"\b(?:SCSS|senior\s+citizen\s+savings\s+scheme)\b", re.IGNORECASE)),
    ("FRBM", re.compile(r"\bFRBM\b")),
    ("MSME", re.compile(r"\bMSMEs?\b", re.IGNORECASE)),
    ("SHG", re.compile(r"\b(?:SHGs?|self[\s-]help\s+groups?)\b", re.IGNORECASE)),
    ("PMJAY", re.compile(r"\b(?:PMJAY|PM[\s-]JAY|Jan\s+Arogya\s+Yojana)\b", re.IGNORECASE)),
]

_DEFAULT_BY_PERSONA: dict[str, list[str]] = {
    "Farmer": ["KCC", "AIDC", "Budget Estimates (BE)"],
    "Student": ["Capital Expenditure (Capex)", "TCS", "Budget Estimates (BE)"],
    "Salaried Employee": ["Standard Deduction", "Section 87A Rebate", "TDS"],
    "Senior Citizen": ["SCSS", "TDS", "PMJAY"],
    "MSME Owner": ["MSME", "CGTMSE", "BCD"],
    "Women Entrepreneur": ["SHG", "MSME", "CGTMSE"],
}


def extract_jargon_terms(text: str, persona: str = "Farmer", max_terms: int = 4) -> list[tuple[str, str]]:
    """Return 3 to max_terms plain-English glossary definitions relevant to the text/persona (EC-UI-05)."""
    matched: list[tuple[str, str]] = []
    seen: set[str] = set()

    for term, pattern in _TERM_PATTERNS:
        if pattern.search(text or ""):
            matched.append((term, BUDGET_JARGON[term]))
            seen.add(term)
            if len(matched) >= max_terms:
                return matched

    # Backfill with persona-relevant defaults so the Jargon Buster card never renders empty
    for default_term in _DEFAULT_BY_PERSONA.get(persona, ["Fiscal Deficit", "Capital Expenditure (Capex)", "TDS"]):
        if default_term not in seen and len(matched) < 3:
            matched.append((default_term, BUDGET_JARGON[default_term]))
            seen.add(default_term)

    return matched
