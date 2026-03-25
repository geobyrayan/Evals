# -*- coding: utf-8 -*-
"""Centralized configuration for the Power Allocation Model Evaluator."""

import json
import os
import sys
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load prompt template, dataset, and rules from JSON
# ---------------------------------------------------------------------------

_DATA_FILE = Path(__file__).parent / "eval_data.json"

with open(_DATA_FILE, encoding="utf-8") as _f:
    _data = json.load(_f)

PROMPTS: dict[str, str] = _data["prompts"]
DATASET: list[dict] = _data["dataset"]
DIMENSIONS: dict[str, list[str]] = _data["dimensions"]

# Flat list of all rule names (derived from dimensions, preserving order)
RULE_NAMES: list[str] = [
    rule for rules in DIMENSIONS.values() for rule in rules
]

# ---------------------------------------------------------------------------
# Azure OpenAI settings
# ---------------------------------------------------------------------------

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = "https://llmfoundry3016.cognitiveservices.azure.com/"
AZURE_API_VERSION = "2025-01-01-preview"

# ---------------------------------------------------------------------------
# Model deployments to evaluate
# ---------------------------------------------------------------------------

MODELS = [
    {"name": "gpt-4o-mini", "version": "2024-07-18"},
    {"name": "gpt-4.1", "version": "2025-04-14"},
    {"name": "gpt-4.1-mini", "version": "2025-04-14"},
    {"name": "Llama-3.3-70B-Instruct", "version": "9"},
]

# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------


def validate_env() -> None:
    """Exit with a clear error if the required API key is missing."""
    if not AZURE_OPENAI_API_KEY:
        logger.error("Missing required environment variable: AZURE_OPENAI_API_KEY")
        sys.exit(1)
