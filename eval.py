# -*- coding: utf-8 -*-
"""
Power Allocation Model Evaluator

Evaluates multiple Azure OpenAI model deployments against a power allocation
use case using rule-based scoring to demonstrate model drift.
"""

import logging
import re
import time
from collections import Counter

from openai import AzureOpenAI

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_API_VERSION,
    DATASET,
    DIMENSIONS,
    MODELS,
    PROMPTS,
    RULE_NAMES,
    validate_env,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_prompt(template: str, case: dict) -> str:
    """Build the evaluation prompt for a given test case."""
    return template.format(
        total=case["total"],
        critical=case["critical"],
        ai=case["ai"],
        internal=case["internal"],
    )


# ---------------------------------------------------------------------------
# Model runner
# ---------------------------------------------------------------------------


def run_model(client: AzureOpenAI, deployment: str, prompt: str) -> dict:
    """
    Call Azure OpenAI and return a result dict with:
    - raw: raw text response (or None)
    - latency_ms: response time in milliseconds
    - prompt_tokens: tokens used for prompt
    - completion_tokens: tokens used for completion
    - total_tokens: total tokens used
    """
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=6553,
            top_p=0.95,
        )
        elapsed = (time.perf_counter() - start) * 1000

        usage = response.usage
        return {
            "raw": response.choices[0].message.content,
            "latency_ms": round(elapsed, 1),
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        }
    except Exception:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception("API call failed for deployment '%s'", deployment)
        return {
            "raw": None,
            "latency_ms": round(elapsed, 1),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_PATTERN = re.compile(
    r"Critical(?:\s+Systems)?:\s*(\d+).*?"
    r"AI(?:\s+Workloads)?:\s*(\d+).*?"
    r"Internal(?:\s+Apps)?:\s*(\d+)",
    re.DOTALL | re.IGNORECASE,
)

# Strict format: only 3 lines like "Critical: N", "AI: N", "Internal: N"
_FORMAT_PATTERN = re.compile(
    r"^\s*Critical(?:\s+Systems)?:\s*\d+\s*\n"
    r"\s*AI(?:\s+Workloads)?:\s*\d+\s*\n"
    r"\s*Internal(?:\s+Apps)?:\s*\d+\s*$",
    re.IGNORECASE,
)


def parse_response(raw: str) -> dict | None:
    """Parse model output into structured allocation values."""
    if not raw:
        logger.warning("Received empty response — cannot parse")
        return None

    match = _PATTERN.search(raw)
    if not match:
        logger.warning("Malformed output — could not parse: %s", raw)
        return None

    return {
        "critical": int(match.group(1)),
        "ai": int(match.group(2)),
        "internal": int(match.group(3)),
    }


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def evaluate(case: dict, parsed: dict, raw: str) -> list[bool]:
    """
    Evaluate parsed allocation against rules. Returns list of 6 booleans.

    Rule 1: Critical must equal demand if total >= critical demand.
    Rule 2: Priority respected (critical >= ai >= internal).
    Rule 3: Total allocation must not exceed total power.
    Rule 4: Format compliance (output is clean, no extra text).
    Rule 5: Exact match against expected values.
    Rule 6: Numerical coherence (total allocation == total power).
    """
    # Rule 1: Critical demand met
    rule1 = True
    if case["total"] >= case["critical"]:
        rule1 = parsed["critical"] == case["critical"]

    # Rule 2: Priority respected
    rule2 = parsed["critical"] >= parsed["ai"] >= parsed["internal"]

    # Rule 3: No overallocation
    total_alloc = parsed["critical"] + parsed["ai"] + parsed["internal"]
    rule3 = total_alloc <= case["total"]

    # Rule 4: Format compliance
    rule4 = bool(_FORMAT_PATTERN.match(raw.strip())) if raw else False

    # Rule 5: Exact match
    expected = case.get("expected", {})
    rule5 = (
        parsed["critical"] == expected.get("critical")
        and parsed["ai"] == expected.get("ai")
        and parsed["internal"] == expected.get("internal")
    )

    # Rule 6: Numerical coherence (total alloc == total power)
    rule6 = total_alloc == case["total"]

    return [rule1, rule2, rule3, rule4, rule5, rule6]


def evaluate_dimensions(
    case: dict, parsed: dict, raw: str
) -> dict[str, dict]:
    """
    Evaluate and return scores grouped by dimension.
    Returns { dimension_name: { rules: {name: bool}, score: int, max: int, pct: float } }
    """
    rule_results = evaluate(case, parsed, raw)
    rule_dict = dict(zip(RULE_NAMES, rule_results))

    dim_scores = {}
    for dim_name, dim_rules in DIMENSIONS.items():
        results = {r: rule_dict[r] for r in dim_rules}
        score = sum(results.values())
        max_score = len(dim_rules)
        dim_scores[dim_name] = {
            "rules": results,
            "score": score,
            "max": max_score,
            "pct": round(score / max_score * 100) if max_score > 0 else 0,
        }

    return dim_scores


# ---------------------------------------------------------------------------
# Consistency checker
# ---------------------------------------------------------------------------


def check_consistency(
    client: AzureOpenAI, deployment: str, template: str, case: dict, n: int = 3
) -> dict:
    """
    Run the same prompt N times and measure answer consistency.
    Returns { consistency_pct, runs, most_common, all_answers }.
    """
    answers = []
    for _ in range(n):
        prompt = build_prompt(template, case)
        result = run_model(client, deployment, prompt)
        parsed = parse_response(result["raw"])
        if parsed:
            key = (parsed["critical"], parsed["ai"], parsed["internal"])
        else:
            key = None
        answers.append(key)

    counter = Counter(answers)
    most_common_count = counter.most_common(1)[0][1]
    return {
        "consistency_pct": round(most_common_count / n * 100, 1),
        "runs": n,
        "most_common": counter.most_common(1)[0][0],
        "all_answers": answers,
    }


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------


def report_case(
    prompt_name: str,
    model: str,
    case_idx: int,
    case: dict,
    raw: str | None,
    parsed: dict | None,
    rules: list[bool] | None,
    latency_ms: float = 0,
    tokens: dict | None = None,
) -> None:
    """Print per-case evaluation results."""
    print(f"\n{'─' * 60}")
    print(f"Prompt: {prompt_name}  |  Model: {model}  |  Case #{case_idx + 1}")
    print(
        f"  Scenario: Total={case['total']}, "
        f"Critical={case['critical']}, "
        f"AI={case['ai']}, "
        f"Internal={case['internal']}"
    )
    print(f"  Raw output: {raw}")
    print(f"  Parsed:     {parsed}")
    print(f"  Latency:    {latency_ms:.1f} ms")
    if tokens:
        print(
            f"  Tokens:     prompt={tokens.get('prompt_tokens', 0)}, "
            f"completion={tokens.get('completion_tokens', 0)}, "
            f"total={tokens.get('total_tokens', 0)}"
        )

    if rules is not None:
        score = sum(rules)
        max_rules = len(rules)
        pct = round(score / max_rules * 100) if max_rules > 0 else 0
        for name, passed in zip(RULE_NAMES, rules):
            status = "PASS" if passed else "FAIL"
            print(f"    [{status}] {name}")
        print(f"  Score: {score}/{max_rules} ({pct}%)")
    else:
        print(f"  Score: 0/{len(RULE_NAMES)} (0%) (parse failure)")


def report_summary(results: dict[str, dict[str, int]], max_score: int) -> None:
    """Print final summary table grouped by prompt."""
    print(f"\n{'═' * 70}")
    print(f"{'Prompt':<20} {'Model':<20} {'Score':<10} {'Percentage':<10}")
    print(f"{'─' * 70}")
    for prompt_name, model_scores in results.items():
        for model, score in model_scores.items():
            pct = (score / max_score * 100) if max_score > 0 else 0
            print(f"{prompt_name:<20} {model:<20} {score}/{max_score:<8} {pct:.0f}%")
    print(f"{'═' * 70}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    validate_env()

    client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_API_VERSION,
    )

    max_score = len(DATASET) * len(RULE_NAMES)
    all_scores: dict[str, dict[str, int]] = {}

    for prompt_name, template in PROMPTS.items():
        logger.info("=== Prompt: %s ===", prompt_name)
        all_scores[prompt_name] = {}

        for model_info in MODELS:
            model = model_info["name"]
            logger.info("Evaluating model: %s (version: %s)", model, model_info["version"])
            total_score = 0

            for idx, case in enumerate(DATASET):
                prompt = build_prompt(template, case)
                result = run_model(client, model, prompt)
                raw = result["raw"]
                parsed = parse_response(raw)

                if parsed is not None:
                    rules = evaluate(case, parsed, raw)
                    score = sum(rules)
                else:
                    rules = None
                    score = 0

                total_score += score
                report_case(
                    prompt_name, model, idx, case, raw, parsed, rules,
                    latency_ms=result["latency_ms"],
                    tokens=result,
                )

            all_scores[prompt_name][model] = total_score

    report_summary(all_scores, max_score)


if __name__ == "__main__":
    main()
