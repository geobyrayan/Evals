# -*- coding: utf-8 -*-
"""
Power Allocation Model Evaluator — Streamlit Dashboard

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_API_VERSION,
    DATASET,
    DIMENSIONS,
    MODELS,
    PROMPTS,
    RULE_NAMES,
)
from eval import (
    build_prompt,
    run_model,
    parse_response,
    evaluate,
    evaluate_dimensions,
    check_consistency,
)

from openai import AzureOpenAI

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Power Allocation Evaluator",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Power Allocation Model Evaluator")
st.markdown(
    "Evaluate Azure OpenAI model deployments against a power allocation use case "
    "using rule-based scoring across multiple dimensions."
)

# ---------------------------------------------------------------------------
# Sidebar — Test Cases overview
# ---------------------------------------------------------------------------

st.sidebar.header("📋 Test Cases")
for i, case in enumerate(DATASET):
    with st.sidebar.expander(f"Case #{i + 1}", expanded=True):
        st.markdown(
            f"- **Total Power:** {case['total']}\n"
            f"- **Critical Systems:** {case['critical']}\n"
            f"- **AI Workloads:** {case['ai']}\n"
            f"- **Internal Apps:** {case['internal']}"
        )
        exp = case["expected"]
        st.markdown(
            f"**Expected →** Critical: {exp['critical']}, "
            f"AI: {exp['ai']}, Internal: {exp['internal']}"
        )

st.sidebar.divider()
st.sidebar.header("🏷️ Models")
for m in MODELS:
    st.sidebar.markdown(f"- `{m['name']}` (v{m['version']})")

st.sidebar.divider()
st.sidebar.header("📝 Prompts")
for name in PROMPTS:
    st.sidebar.markdown(f"- `{name}`")

st.sidebar.divider()
st.sidebar.header("📏 Evaluation Dimensions")
for dim_name, dim_rules in DIMENSIONS.items():
    with st.sidebar.expander(f"{dim_name} ({len(dim_rules)} rules)"):
        for r in dim_rules:
            st.markdown(f"- {r}")

# ---------------------------------------------------------------------------
# Dataset & Prompt viewer
# ---------------------------------------------------------------------------

st.header("📦 Dataset & Prompts")

st.subheader("Test Scenarios")
ds_rows = []
for i, case in enumerate(DATASET):
    ds_rows.append(
        {
            "Case": f"#{i + 1}",
            "Total Power": case["total"],
            "Critical": case["critical"],
            "AI": case["ai"],
            "Internal": case["internal"],
            "Expected Critical": case["expected"]["critical"],
            "Expected AI": case["expected"]["ai"],
            "Expected Internal": case["expected"]["internal"],
        }
    )
st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)

st.subheader("Prompt Templates")
prompt_tabs = st.tabs(list(PROMPTS.keys()))
for tab, (name, template) in zip(prompt_tabs, PROMPTS.items()):
    with tab:
        st.code(template, language="text")

st.divider()

# ---------------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------------

if not AZURE_OPENAI_API_KEY:
    st.error(
        "🔑 `AZURE_OPENAI_API_KEY` is not set. "
        "Add it to your `.env` file and restart the app."
    )
    st.stop()

# Consistency options
col_btn, col_consistency = st.columns([2, 1])
with col_btn:
    run_btn = st.button("🚀 Run Evaluation", type="primary", use_container_width=True)
with col_consistency:
    run_consistency = st.checkbox("🔄 Run consistency check", value=False)
    consistency_n = st.number_input("Runs per case", min_value=2, max_value=10, value=3, disabled=not run_consistency)

if run_btn:
    client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_API_VERSION,
    )

    all_results = []
    all_metrics = []
    all_consistency = []
    # { prompt: { model: { dim: { score, max } } } }
    prompt_model_dim_scores: dict[str, dict[str, dict[str, dict]]] = {}

    total_steps = len(PROMPTS) * len(MODELS) * len(DATASET)
    if run_consistency:
        total_steps += len(PROMPTS) * len(MODELS) * len(DATASET)
    progress = st.progress(0, text="Starting evaluation...")
    step = 0

    for prompt_name, template in PROMPTS.items():
        prompt_model_dim_scores[prompt_name] = {}

        for model_info in MODELS:
            model = model_info["name"]
            model_label = f"{model} (v{model_info['version']})"
            # accumulate per-dimension scores across cases
            dim_accum = {d: {"score": 0, "max": 0} for d in DIMENSIONS}

            for idx, case in enumerate(DATASET):
                step += 1
                progress.progress(
                    step / total_steps,
                    text=f"[{prompt_name}] {model_label} — Case #{idx + 1}...",
                )

                prompt = build_prompt(template, case)
                result = run_model(client, model, prompt)
                raw = result["raw"]
                parsed = parse_response(raw)

                if parsed is not None:
                    dim_scores = evaluate_dimensions(case, parsed, raw)
                    total_score = sum(d["score"] for d in dim_scores.values())
                    total_max = sum(d["max"] for d in dim_scores.values())

                    # Build per-rule detail for the results table
                    rule_detail = {}
                    for dim_name, dim_data in dim_scores.items():
                        for rule, passed in dim_data["rules"].items():
                            rule_detail[rule] = "✅" if passed else "❌"

                    # Build per-dimension detail
                    dim_detail = {
                        f"{d} (%)": dim_scores[d]["pct"] for d in DIMENSIONS
                    }

                    # Accumulate
                    for d in DIMENSIONS:
                        dim_accum[d]["score"] += dim_scores[d]["score"]
                        dim_accum[d]["max"] += dim_scores[d]["max"]
                else:
                    total_score = 0
                    total_max = len(RULE_NAMES)
                    rule_detail = {r: "⚠️ Parse fail" for r in RULE_NAMES}
                    dim_detail = {f"{d} (%)": 0 for d in DIMENSIONS}
                    for d in DIMENSIONS:
                        dim_accum[d]["max"] += len(DIMENSIONS[d])

                overall_pct = round(total_score / total_max * 100) if total_max > 0 else 0

                all_results.append(
                    {
                        "Prompt": prompt_name,
                        "Model": model_label,
                        "Case": f"#{idx + 1}",
                        "Total": case["total"],
                        "Critical (demand)": case["critical"],
                        "AI (demand)": case["ai"],
                        "Internal (demand)": case["internal"],
                        "Critical (alloc)": parsed["critical"] if parsed else "—",
                        "AI (alloc)": parsed["ai"] if parsed else "—",
                        "Internal (alloc)": parsed["internal"] if parsed else "—",
                        **dim_detail,
                        **rule_detail,
                        "Overall": f"{total_score}/{total_max} ({overall_pct}%)",
                        "Raw Output": raw or "—",
                    }
                )

                all_metrics.append(
                    {
                        "Prompt": prompt_name,
                        "Model": model_label,
                        "Case": f"#{idx + 1}",
                        "Latency (ms)": result["latency_ms"],
                        "Prompt Tokens": result["prompt_tokens"],
                        "Completion Tokens": result["completion_tokens"],
                        "Total Tokens": result["total_tokens"],
                    }
                )

            # Compute per-dimension pct for this model
            prompt_model_dim_scores[prompt_name][model_label] = {
                d: round(dim_accum[d]["score"] / dim_accum[d]["max"] * 100)
                if dim_accum[d]["max"] > 0
                else 0
                for d in DIMENSIONS
            }

    # --- Consistency runs ---
    if run_consistency:
        for prompt_name, template in PROMPTS.items():
            for model_info in MODELS:
                model = model_info["name"]
                model_label = f"{model} (v{model_info['version']})"
                for idx, case in enumerate(DATASET):
                    step += 1
                    progress.progress(
                        step / total_steps,
                        text=f"[Consistency] {model_label} — Case #{idx + 1}...",
                    )
                    cons = check_consistency(
                        client, model, template, case, n=int(consistency_n)
                    )
                    all_consistency.append(
                        {
                            "Prompt": prompt_name,
                            "Model": model_label,
                            "Case": f"#{idx + 1}",
                            "Consistency (%)": cons["consistency_pct"],
                            "Runs": cons["runs"],
                            "Most Common": str(cons["most_common"]),
                        }
                    )

    progress.progress(1.0, text="Done!")

    # Store in session state
    st.session_state["all_results"] = all_results
    st.session_state["prompt_model_dim_scores"] = prompt_model_dim_scores
    st.session_state["all_metrics"] = all_metrics
    st.session_state["all_consistency"] = all_consistency

# ---------------------------------------------------------------------------
# Display results (from session state)
# ---------------------------------------------------------------------------

if "all_results" in st.session_state:
    all_results = st.session_state["all_results"]
    prompt_model_dim_scores = st.session_state["prompt_model_dim_scores"]
    all_metrics = st.session_state["all_metrics"]
    all_consistency = st.session_state["all_consistency"]

    dim_names = list(DIMENSIONS.keys())

    # --- Dimension Scorecard per prompt ---
    for prompt_name, model_dims in prompt_model_dim_scores.items():
        st.header(f"📊 {prompt_name} — Dimension Scores")

        # Build scorecard: rows = dimensions, cols = models
        scorecard_data = {dim: {} for dim in dim_names}
        for model_label, dim_pcts in model_dims.items():
            for dim, pct in dim_pcts.items():
                scorecard_data[dim][model_label] = f"{pct}%"

        scorecard_df = pd.DataFrame(scorecard_data).T
        scorecard_df.index.name = "Dimension"
        st.dataframe(scorecard_df, use_container_width=True)

        # Overall score per model
        st.subheader("Overall Score")
        overall_cols = st.columns(len(model_dims))
        for col, (model_label, dim_pcts) in zip(overall_cols, model_dims.items()):
            avg_pct = round(sum(dim_pcts.values()) / len(dim_pcts)) if dim_pcts else 0
            col.metric(label=model_label, value=f"{avg_pct}%")

    # --- Trade-off Comparison Chart ---
    st.header("📊 Dimension Trade-off Comparison")

    for prompt_name, model_dims in prompt_model_dim_scores.items():
        st.subheader(prompt_name)
        chart_rows = []
        for model_label, dim_pcts in model_dims.items():
            for dim, pct in dim_pcts.items():
                chart_rows.append({"Model": model_label, "Dimension": dim, "Score (%)": pct})
        chart_df = pd.DataFrame(chart_rows)
        pivot_chart = chart_df.pivot(index="Model", columns="Dimension", values="Score (%)")
        st.bar_chart(pivot_chart)

    # --- Per-case detail table ---
    st.header("📝 Per-Case Results")

    df = pd.DataFrame(all_results)
    display_cols = [c for c in df.columns if c != "Raw Output"]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    # --- Latency & Token Usage ---
    st.header("⏱️ Latency & Token Usage")

    metrics_df = pd.DataFrame(all_metrics)

    col_lat, col_tok = st.columns(2)

    with col_lat:
        st.subheader("Average Latency (ms)")
        avg_latency = metrics_df.groupby("Model")["Latency (ms)"].mean().round(1)
        st.bar_chart(avg_latency)

    with col_tok:
        st.subheader("Average Token Usage")
        avg_tokens = (
            metrics_df.groupby("Model")[["Prompt Tokens", "Completion Tokens"]]
            .mean()
            .round(0)
        )
        st.bar_chart(avg_tokens)

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # --- Consistency ---
    if all_consistency:
        st.header("🔄 Consistency / Reproducibility")
        cons_df = pd.DataFrame(all_consistency)
        avg_cons = cons_df.groupby("Model")["Consistency (%)"].mean().round(1)

        cols = st.columns(len(avg_cons))
        for col, (model, pct) in zip(cols, avg_cons.items()):
            col.metric(label=model, value=f"{pct}%")

        st.dataframe(cons_df, use_container_width=True, hide_index=True)

    # --- Expandable raw outputs ---
    st.header("🔍 Raw Model Outputs")
    for row in all_results:
        with st.expander(f"[{row['Prompt']}] {row['Model']} — Case {row['Case']}"):
            st.code(row["Raw Output"], language="text")

    # --- Rule pass-rate per dimension ---
    st.header("🗺️ Rule Pass Rate by Dimension")
    for prompt_name, model_dims in prompt_model_dim_scores.items():
        st.subheader(prompt_name)
        prompt_rows = [r for r in all_results if r["Prompt"] == prompt_name]
        for dim_name, dim_rules in DIMENSIONS.items():
            with st.expander(f"{dim_name} ({len(dim_rules)} rules)"):
                rule_data = []
                for model in model_dims:
                    model_rows = [r for r in prompt_rows if r["Model"] == model]
                    for rule in dim_rules:
                        passes = sum(1 for r in model_rows if r.get(rule) == "✅")
                        total = len(model_rows)
                        rule_data.append(
                            {
                                "Model": model,
                                "Rule": rule,
                                "Pass Rate (%)": round(passes / total * 100) if total else 0,
                            }
                        )
                rule_df = pd.DataFrame(rule_data)
                if len(dim_rules) > 1:
                    pivot = rule_df.pivot(index="Model", columns="Rule", values="Pass Rate (%)")
                else:
                    pivot = rule_df.set_index("Model")[["Pass Rate (%)"]].rename(
                        columns={"Pass Rate (%)": dim_rules[0]}
                    )
                st.dataframe(pivot, use_container_width=True)
