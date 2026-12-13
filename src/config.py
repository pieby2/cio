"""Configuration, thresholds, currency rules, and skill canonicalization."""

from __future__ import annotations

import os
import re
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Models & Provider ('auto' prefers Gemini when GOOGLE_API_KEY/GEMINI_API_KEY is set, else OpenAI)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")
GEMINI_STRONG_MODEL = os.getenv("GEMINI_STRONG_MODEL", "gemini-2.5-pro")
OPENAI_FAST_MODEL = os.getenv("OPENAI_FAST_MODEL", "gpt-4o-mini")
OPENAI_STRONG_MODEL = os.getenv("OPENAI_STRONG_MODEL", "gpt-4o")

# Adzuna API
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_TIMEOUT_SECONDS = 10.0
ADZUNA_RESULTS_PER_PAGE = 50
MAX_FETCH_PAGES = _int_env("MAX_FETCH_PAGES", 5)

# Supported Adzuna country codes
SUPPORTED_ADZUNA_COUNTRIES: set[str] = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "ru", "sg", "us", "za",
}

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "sg": "SGD",
    "nz": "NZD",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
    "za": "ZAR",
    "ru": "RUB",
}

# Approximate reference FX rates relative to 1 USD (documented in run_notes when applied)
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "INR": 0.0118,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.59,
    "PLN": 0.25,
    "BRL": 0.17,
    "MXN": 0.05,
    "ZAR": 0.055,
    "RUB": 0.01,
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "GBP": "£",
    "EUR": "€",
    "INR": "₹",
    "CAD": "CA$",
    "AUD": "A$",
    "SGD": "S$",
    "CHF": "CHF ",
    "NZD": "NZ$",
}

# Graph thresholds
MIN_POSTINGS_THRESHOLD = _int_env("MIN_POSTINGS_THRESHOLD", 15)
MAX_BROADEN_RETRIES = 2
BATCH_SIZE = _int_env("BATCH_SIZE", 25)
DESCRIPTION_CHAR_LIMIT = 1200
MAX_AGENT_TOOL_STEPS = 4

# Confidence thresholds (explicitly documented in README.md and WRITEUP.md)
HIGH_CONFIDENCE_MIN_POSTINGS = 30
HIGH_CONFIDENCE_MIN_SALARIES = 15
MEDIUM_CONFIDENCE_MIN_POSTINGS = 10
MEDIUM_CONFIDENCE_MIN_SALARIES = 5
MIN_DISCLOSED_SALARIES_FOR_BAND = 3

# Canonical skill mapping (lowercase stripped key -> display name)
SKILL_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL",
    "tsql": "SQL",
    "pl/sql": "SQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "r programming": "R",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "github": "Git",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "power-bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "databricks": "Databricks",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "etl": "ETL",
    "elt": "ELT",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "go": "Go",
    "golang": "Go",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "dotnet": ".NET",
    "linux": "Linux",
    "bash": "Bash/Shell",
    "shell scripting": "Bash/Shell",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
    "figma": "Figma",
    "salesforce": "Salesforce",
    "sap": "SAP",
    "cad": "CAD",
    "autocad": "AutoCAD",
    "solidworks": "SolidWorks",
    "matlab": "MATLAB",
    "plc": "PLC",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize casing/punctuation and map common synonyms to canonical skill names."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    lookup = cleaned.lower().strip(".,;:/()[]{}")
    if lookup in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[lookup]
    # Preserve short uppercase acronyms like BI, ETL, QA, HR
    if len(cleaned) <= 4 and cleaned.isupper():
        return cleaned
    return cleaned.title() if cleaned.islower() else cleaned


def convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    """Convert an amount between supported currencies using reference FX rates.

    Returns (converted_amount, conversion_applied).
    """
    src = (from_currency or "USD").upper()
    dst = (to_currency or src).upper()
    if src == dst:
        return amount, False
    if src not in FX_TO_USD or dst not in FX_TO_USD:
        return amount, False
    usd_value = amount * FX_TO_USD[src]
    return usd_value / FX_TO_USD[dst], True


def format_currency_amount(amount: float, currency: str) -> str:
    """Format an annual monetary figure cleanly for human-readable output."""
    curr = (currency or "USD").upper()
    sym = CURRENCY_SYMBOLS.get(curr, f"{curr} ")
    if curr == "INR":
        if amount >= 100_000:
            lakhs = amount / 100_000
            return f"{sym}{amount:,.0f} (~{lakhs:.1f} LPA)"
        return f"{sym}{amount:,.0f}"
    return f"{sym}{amount:,.0f}"
