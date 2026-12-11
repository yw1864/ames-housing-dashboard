"""Ames dashboard: display saved project evidence without fitting models."""

from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE = Path(__file__).resolve().parent
ROOT = BASE / "data"
BLOG_URL = "https://zwc20011017-cloud.github.io/house-price-regression-team9/"
MODEL_ORDER = ["Baseline OLS", "Expanded OLS", "Ridge", "Random forest", "GAM"]
MODEL_COLORS = dict(zip(MODEL_ORDER, ["#64748b", "#2563eb", "#8b5cf6", "#d97706", "#059669"]))
METRICS = ["log_RMSE", "MAE_USD", "MAPE_pct"]
LABELS = {
    "model": "Model", "log_RMSE": "Log-RMSE", "MAE_USD": "MAE ($)",
    "MAPE_pct": "MAPE (%)", "n_holdout": "Holdout sales", "n": "Sales",
    "within_10pct": "Within 10% (%)", "within_20pct": "Within 20% (%)",
    "within_10_pct": "Within 10% (%)", "within_20_pct": "Within 20% (%)",
    "R2_log": "R² (log scale)", "total_variables": "Predictor blocks",
    "mean_fold_log_RMSE": "Mean fold log-RMSE", "standard_error": "SE across folds",
    "folds_selected": "Folds selected (of 5)", "price_group": "Actual-price group",
    "predictor": "Predictor", "n_evaluated": "Sales evaluated", "removed": "Removed predictor",
    "difference": "Difference", "lower_95": "95% lower", "upper_95": "95% upper",
    "ci_low": "95% lower", "ci_high": "95% upper", "comparison": "Comparison",
    "predicted_log_price": "Predicted log price", "log_residual": "Log residual (actual − predicted)",
    "mean_predicted": "Mean predicted price ($)", "mean_actual": "Mean actual price ($)",
    "delta_log_RMSE": "Change in log-RMSE", "delta_MAE_USD": "Change in MAE ($)",
    "level": "Category", "n_development": "Development sales", "Id": "Sale ID",
    "development_OOF_log_RMSE": "Development OOF log-RMSE",
    "development_OOF_MAE_USD": "Development OOF MAE ($)",
}

st.set_page_config(page_title="Ames Housing Analytics", layout="wide")


@st.cache_data
def read(task, name):
    return pd.read_csv(ROOT / task / (name + ".csv"))


@st.cache_data
def read_json(task, name):
    return json.loads((ROOT / task / (name + ".json")).read_text(encoding="utf-8"))


def numeric_format(column, series):
    """Keep counts readable and use consistent precision for reported metrics."""
    name = str(column).lower()
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    if "mae" in name and "log" not in name:
        return lambda v: "—" if pd.isna(v) else f"${v:,.2f}"
    if "pct" in name or "percent" in name:
        return lambda v: "—" if pd.isna(v) else f"{v:,.2f}%"
    if pd.api.types.is_integer_dtype(series) or name in {"count", "n", "n_development"}:
        return lambda v: "—" if pd.isna(v) else f"{v:,.0f}"
    return lambda v: "—" if pd.isna(v) else f"{v:,.4f}"


def table(df):
    # HTML tables have a real adjustable text size; canvas-based tables do not.
    formatters = {c: f for c in df.columns if (f := numeric_format(c, df[c])) is not None}
    markup = df.to_html(index=False, escape=True, border=0, na_rep="—", formatters=formatters)
    for column in df.columns:
        markup = markup.replace(f"<th>{escape(str(column))}</th>", f"<th>{escape(LABELS.get(column, str(column).replace('_', ' ')))}</th>")
    st.markdown('<div class="ames-table" tabindex="0" role="region" aria-label="Scrollable results table">' + markup + "</div>", unsafe_allow_html=True)


def chart(fig):
    fig.update_layout(template="plotly_white", font=dict(size=16),
                      margin=dict(t=64, b=60), legend_title_text="")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def image(task, name):
    st.image(str(ROOT / task / name), width="stretch")


def bar(df, x, y, color=None, title=None):
    color = color or ("model" if x == "model" else None)
    chart(px.bar(df, x=x, y=y, color=color, barmode="group", labels=LABELS,
                 color_discrete_map=MODEL_COLORS if color == "model" else None,
                 category_orders={"model": MODEL_ORDER}, title=title))


def metric_selector(label, key, options=None):
    return st.radio(label, options or METRICS, horizontal=True,
                    format_func=lambda value: LABELS[value], key=key)


def source(text):
    st.caption("Source: " + text)


def scope_note():
    st.caption("Development diagnostics · 1,168 sales · fixed shared folds. Final holdout results are shown separately.")


def results_table(df, key):
    table(df)
    with st.expander("Sort, inspect, or download this table"):
        st.dataframe(df.rename(columns=LABELS), hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name=key + ".csv", mime="text/csv", key="download_" + key)


def paired_plot(df, metric, final=False):
    selected = df.loc[df.metric == metric].copy()
    low, high = ("ci_low", "ci_high") if final else ("lower_95", "upper_95")
    if final:
        selected["comparison"] = selected.candidate + " minus " + selected.reference
    fig = go.Figure(go.Scatter(
        x=selected.difference, y=selected.comparison, mode="markers",
        marker=dict(size=11, color="#2563eb"),
        error_x=dict(type="data", symmetric=False,
                     array=selected[high] - selected.difference,
                     arrayminus=selected.difference - selected[low]),
        customdata=np.column_stack([selected[low], selected[high]]),
        hovertemplate="%{y}<br>Difference: %{x:,.5f}<br>95% interval: [%{customdata[0]:,.5f}, %{customdata[1]:,.5f}]<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(title="Paired bootstrap: 95% intervals", height=max(330, 180 + 55 * len(selected)),
                      xaxis_title="Candidate − reference: " + LABELS[metric], yaxis_title="")
    chart(fig)


dev = read("C", "overall_metrics")
holdout = read("D", "holdout_metrics")
status = read_json("D", "evaluation_status")
protocol = read_json("D", "frozen_protocol")["specification"]
primary = read("D", "holdout_pairwise_bootstrap")
baseline = holdout.set_index("model").loc["Baseline OLS"]
expanded = holdout.set_index("model").loc["Expanded OLS"]
gam = holdout.set_index("model").loc["GAM"]

st.sidebar.title("TEAM 09 | RUTGERS")
page = st.sidebar.radio("Research navigation", [
    "Overview", "Task A · Data", "Task B · Models", "Task C · Diagnostics",
    "Robustness", "Final Holdout", "AI Integration", "Conclusion",
])
st.sidebar.caption("Graduate Regression Analysis · December 3, 2026 evidence")
table_font = st.sidebar.select_slider("Table text size", options=[16, 18, 20, 22], value=18,
                                      help="Adjusts the readable tables. Each results table also offers sorting and CSV export.")
st.sidebar.markdown(f"[Read the research blog]({BLOG_URL})")
st.markdown(f"""
<style>
.ames-table {{overflow:auto; max-height:560px; margin:0.5rem 0 1rem;
 border:1px solid rgba(128,128,128,.25); border-radius:6px;}}
.ames-table table {{border-collapse:collapse; width:100%; font-size:{table_font}px !important;}}
.ames-table th, .ames-table td {{padding:11px 14px; text-align:left; vertical-align:top;
 border-bottom:1px solid rgba(128,128,128,.18); min-width:105px;}}
.ames-table th {{position:sticky; top:0; background:var(--secondary-background-color, #f0f2f6);
 font-size:{table_font}px !important; font-weight:600;}}
.ames-table td {{font-size:{table_font}px !important; font-variant-numeric:tabular-nums;}}
.ames-table tr:hover td {{background:rgba(128,128,128,.06);}}
</style>
""", unsafe_allow_html=True)
st.title("Ames Housing Analytics")
st.caption("House Price Prediction: Feature Information, Model Complexity, and Reliability")

if page == "Overview":
    st.header("More housing information lowered prediction error")
    st.write("We kept the same OLS method and compared three inputs with eight on the same 292 reserved sales. "
             "Mean absolute error (MAE) is the average dollar size of a prediction miss; lower is better.")
    improvement = baseline.MAE_USD - expanded.MAE_USD
    st.metric("Reduction in average error per sale", f"${improvement:,.0f}")
    headline = pd.DataFrame({
        "Specification": ["Baseline OLS · 3 inputs", "Expanded OLS · 8 inputs"],
        "MAE_USD": [baseline.MAE_USD, expanded.MAE_USD],
    })
    headline_fig = px.bar(headline, x="Specification", y="MAE_USD", color="Specification",
                          text=[f"${v:,.0f}" for v in headline.MAE_USD],
                          color_discrete_sequence=[MODEL_COLORS["Baseline OLS"], MODEL_COLORS["Expanded OLS"]],
                          labels={"Specification": "OLS specification", "MAE_USD": "Mean absolute error ($)"})
    headline_fig.update_traces(textposition="outside", cliponaxis=False,
                               hovertemplate="%{x}<br>MAE: $%{y:,.2f}<extra></extra>")
    headline_fig.update_layout(showlegend=False, height=340,
                               yaxis=dict(rangemode="tozero", tickprefix="$", tickformat=",.0f"))
    chart(headline_fig)
    st.markdown(
        "- **Does a more flexible model help?** GAM had the lowest observed holdout error, "
        "but the paired 95% interval for its improvement over Expanded OLS includes zero.\n"
        "- **Does the finding transfer to a new neighborhood?** In a separate development check "
        "that left out whole neighborhoods, Expanded OLS with Neighborhood had higher average "
        "dollar error than Baseline OLS."
    )
    st.subheader("Explore all five models")
    values = [("Housing sales", "1,460"), ("Development", "1,168"),
              ("Final holdout", "292"), ("Models", "5")]
    for column, (label, value) in zip(st.columns(4), values):
        column.metric(label, value)
    st.header("Research question")
    st.write("Does adding complementary housing information improve prediction more than increasing model flexibility?")
    st.write("80/20 split · Five fixed development folds · Seed 2026 · Natural log of SalePrice")
    assessment = st.radio("Assessment", ["Final holdout · 292 sales", "Development OOF · 1,168 sales"], horizontal=True)
    metric = metric_selector("Metric", "overview_metric")
    selected = holdout if assessment.startswith("Final") else dev
    bar(selected, "model", metric, title=assessment)
    results_table(selected[["model"] + METRICS], "overview_" + ("holdout" if assessment.startswith("Final") else "development"))
    st.caption("Fixed-input development OOF scores condition on development-wide feature selection. "
               "The final holdout uses 292 distinct sales after the model specifications were frozen.")
    source("Latest GitHub evidence: task_c/overall_metrics.csv and task_d/holdout_metrics.csv.")

elif page == "Task A · Data":
    st.header("Data understanding and baseline")
    scope_note()
    st.write("79 original predictors; baseline: GrLivArea, OverallQual, HouseAge (YrSold − YearBuilt). "
             "Preprocessing is fitted within training folds. All original rows are retained.")
    tab1, tab2, tab3 = st.tabs(["Feature evidence", "Data audit", "Original figures"])
    with tab1:
        st.subheader("Follow-up: testing 9,139 three-predictor combinations")
        st.write("Our original trio ranked first among all three-variable log-OLS models built from 39 "
                 "numerical or fixed-ordinal candidates. This follow-up used the original five folds "
                 "on 1,168 development sales, with preprocessing fitted inside each training fold. "
                 "It did not use the 292 final holdout sales.")
        table(pd.DataFrame({
            "Three inputs": [
                "GrLivArea + OverallQual + HouseAge",
                "GrLivArea + OverallQual + YearBuilt",
                "GrLivArea + OverallQual + Neighborhood",
            ],
            "Design columns (excluding intercept)": [3, 3, 26],
            "Development OOF log-RMSE (lower is better)": ["0.182213", "0.182353", "0.170008"],
        }))
        st.caption("YearBuilt was nearly tied. The Neighborhood substitution was a separate check: "
                   "its lower error used 26 design columns after encoding, so it was outside the "
                   "three-column search. The ranking describes the tested pool, not the original "
                   "selection procedure or the best possible three-input model.")
        st.markdown(f"[Read the Task A follow-up in the research blog]({BLOG_URL}#three-predictor-audit)")
        st.divider()
        st.subheader("Why these measurements?")
        candidates = read("A", "feature_comparisons/single_feature_cv_comparison")
        dimension = st.selectbox("Measurement dimension", ["Size", "Quality", "Age", "Location"])
        subset = candidates.loc[candidates.dimension == dimension]
        chart(px.bar(subset, x="feature", y="log_RMSE", color="encoding", barmode="group", labels=LABELS))
        table(subset[["feature", "encoding", "log_RMSE", "MAE_USD"]])
        st.write("HouseAge and YearBuilt contain nearly the same chronological information. "
                 "Adding Neighborhood improves the reference model on these development folds.")
        st.warning("These same-dimension and relationship checks were added after reviewing Task B. "
                   "They explain the reference model retrospectively; they do not prove it was the best three-feature subset.")
        st.subheader("Remove one baseline variable")
        ablation = read("A", "relationships/core_ablation_oof_metrics")
        bar(ablation, "model", "log_RMSE")
        table(ablation[["model", "log_RMSE", "MAE_USD"]])
        with st.expander("Conditional relationships and VIF"):
            table(read("A", "relationships/core_partial_correlations_vif"))
        source("task_a/feature_comparisons and task_a/relationships, also used in the research blog.")
    with tab2:
        st.subheader("Missingness has different meanings")
        audit = read("A", "missingness_audit")
        chart(px.bar(audit.head(15), x="variable", y="NA_or_blank_percent",
                     labels={"variable": "Field", "NA_or_blank_percent": "NA / blank (%)"}))
        st.caption("Many NA entries mean the feature is absent, such as no pool or no alley. "
                   "Absence codes and unknown/conflicting values are distinguished in the audit.")
        results_table(audit, "missingness_audit")
        st.subheader("Core feature summaries")
        table(read("A", "core_feature_summary"))
        source("task_a/missingness_audit.csv and task_a/core_feature_summary.csv.")
    with tab3:
        options = {"Missing values": "cell_8_1.png", "Price distribution and log transformation": "cell_13_2.png",
                   "Core feature relationships": "cell_14_1.png", "Baseline diagnostics": "cell_17_0.png",
                   "Same-dimension alternatives": "cell_21_1.png", "Neighborhood": "cell_23_3.png",
                   "Numerical relationships": "cell_30_0.png", "Conditional core relationships": "cell_32_1.png",
                   "Candidate relationships": "cell_34_1.png", "Core ablation": "cell_36_3.png",
                   "Interactions": "cell_38_1.png", "Categorical residual patterns": "cell_40_1.png"}
        choice = st.selectbox("Explore original Task A figures", list(options))
        image("A", options[choice])
        st.caption("Original development figures retained for continuity. Latest aggregate evidence appears in the other tabs.")

elif page == "Task B · Models":
    st.header("Feature selection and model comparison")
    scope_note()
    curve = read("B", "model_size_results")
    best = curve.loc[curve.mean_fold_log_RMSE.idxmin()]
    cutoff = best.mean_fold_log_RMSE + best.standard_error
    chosen = curve.loc[curve.selected_by_one_se.astype(str).str.lower() == "true"].iloc[0]
    fig = px.line(curve, x="total_variables", y="mean_fold_log_RMSE", error_y="standard_error",
                  markers=True, hover_data=["added_variable"], labels=LABELS)
    fig.add_hline(y=cutoff, line_dash="dot", annotation_text=f"One-SE cutoff: {cutoff:.6f}")
    fig.add_vline(x=int(chosen.total_variables), line_dash="dash")
    chart(fig)
    st.write(f"The 18-block model minimizes mean fold error ({best.mean_fold_log_RMSE:.6f}). "
             f"The one-standard-error rule selects the smallest eligible model: {int(chosen.total_variables)} predictor blocks.")
    st.write("Selected inputs: " + ", ".join(protocol["expanded_features"]) + ".")
    st.caption("The selection curve uses the mean of fold RMSEs. The model panel below uses pooled OOF RMSE, so the values differ slightly.")
    metric = metric_selector("Development metric", "models_metric")
    bar(dev, "model", metric)
    results_table(dev, "development_metrics")
    definitions = pd.DataFrame({
        "Model": MODEL_ORDER,
        "Purpose": ["Three-variable OLS reference", "Add five information blocks to the same linear method",
                    "Shrink coefficients", "Allow thresholds and interactions", "Allow smooth additive effects"],
        "Specification": ["3 standardized numeric inputs", "5 numeric + 3 one-hot categorical blocks",
                          "Expanded inputs; tuned Ridge penalty", "150 trees; tuned leaf size and feature fraction",
                          "Cubic splines + categorical terms; Ridge penalty; no explicit interactions"],
    })
    with st.expander("Model definitions"):
        table(definitions)
        st.caption("GAM here is the project's specified spline-plus-Ridge pipeline. No neural network was fitted in the final panel.")
    st.subheader("Nested selection evaluates the full OLS selection procedure")
    table(read("B", "robustness/nested_selection_metrics"))
    table(read("B", "robustness/nested_selection_folds")[["fold", "n_predictors", "log_RMSE", "MAE_USD"]])
    st.warning("The eight-input panel is conditional on selection using the whole development sample. "
               "Nested selection repeats the OLS search inside each outer training fold; it does not evaluate selection among all five model families.")
    source("task_b/model_size_results.csv, task_c/overall_metrics.csv, and task_b/robustness/nested_selection_*.")

elif page == "Task C · Diagnostics":
    st.header("Model diagnostics and interpretation")
    scope_note()
    model = st.selectbox("Select model", MODEL_ORDER, index=MODEL_ORDER.index("GAM"))
    oof = read("B", "oof_predictions")
    d = oof.loc[oof.model == model].copy()
    d["log_residual"] = d.actual_log_price - d.predicted_log_price
    m = dev.set_index("model").loc[model]
    for column, label, value in zip(st.columns(3), ["Development log-RMSE", "Development MAE", "Development MAPE"],
                                    [f"{m.log_RMSE:.4f}", f"${m.MAE_USD:,.0f}", f"{m.MAPE_pct:.2f}%"]):
        column.metric(label, value)
    t1, t2, t3, t4 = st.tabs(["Residuals & calibration", "Price groups", "Neighborhoods", "Feature stability"])
    with t1:
        a, b = st.columns(2)
        with a:
            f = px.scatter(d, x="predicted_log_price", y="log_residual", hover_data=["Id"], opacity=.5, labels=LABELS)
            f.add_hline(y=0, line_dash="dash")
            chart(f)
        with b:
            g = read("C", "calibration_bins")
            g = g.loc[g.model == model]
            f = px.line(g, x="mean_predicted", y="mean_actual", markers=True, hover_data=["n"], labels=LABELS)
            lo = min(g.mean_predicted.min(), g.mean_actual.min())
            hi = max(g.mean_predicted.max(), g.mean_actual.max())
            f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], name="Ideal", line=dict(dash="dash")))
            chart(f)
        st.caption("Calibration bins use predicted prices. Grouping by actual prices can induce regression-to-the-mean patterns. "
                   "A positive log residual means the actual price exceeded the prediction.")
    with t2:
        metric = metric_selector("Price-group metric", "price_metric", ["MAE_USD", "MAPE_pct", "log_RMSE"])
        g = read("C", "actual_price_groups")
        bar(g, "price_group", metric, "model")
        table(g.loc[g.model == model])
        st.caption("The chart compares all five models; the table shows the selected model. "
                   "Dollar error and relative error answer different questions. Groups use realized prices.")
        st.subheader("Development prediction accuracy coverage")
        table(read("C", "prediction_accuracy_coverage"))
        st.caption("Shares within relative-error tolerances are not prediction intervals.")
    with t3:
        g = read("C", "neighborhood_oof_errors")
        g = g.loc[g.model == model]
        metric = metric_selector("Neighborhood metric", "neighborhood_metric", ["MAE_USD", "MAPE_pct", "log_RMSE"])
        chart(px.bar(g.sort_values(metric), x="Neighborhood", y=metric, hover_data=["n"], labels=LABELS))
        st.caption("These OOF subgroup errors describe observed neighborhoods. See Robustness for transfer to a neighborhood excluded from training.")
    with t4:
        frequency = read("B", "robustness/selection_frequency")
        selected_frequency = frequency.set_index("predictor").reindex(protocol["expanded_features"]).reset_index()
        bar(selected_frequency, "predictor", "folds_selected")
        st.write("Neighborhood, OverallCond, and GarageCars were selected in all five nested searches; "
                 "MSZoning appeared three times and BsmtExposure zero times. The three baseline features were mandatory.")
        st.caption("This chart includes the zero-frequency BsmtExposure row. Frequency is not the same as conditional predictive contribution.")
        table(read("C", "categorical_level_counts"))
        image("C", "C7_numeric_coefficient_stability.png")
    with st.expander("All original Task C figures"):
        names = sorted(p.name for p in (ROOT / "C").glob("*.png"))
        image("C", st.selectbox("Figure", names))
        st.caption("These retained figures show development diagnostics, not final holdout results.")
    source("Latest task_c aggregate tables; original saved development OOF predictions retained for the residual plot.")

elif page == "Robustness":
    st.header("Uncertainty and generalization")
    scope_note()
    metric = metric_selector("Robustness metric", "robustness_metric", ["log_RMSE", "MAE_USD"])
    paired_plot(read("C", "bootstrap_original"), metric)
    st.write("The expanded-minus-GAM development intervals include zero on both scales. This does not establish equivalence.")
    st.caption("10,000 paired row resamples with saved OOF predictions fixed. Fits and feature selection are not repeated, so their full uncertainty is omitted.")
    st.subheader("Leave-one-neighborhood-out")
    lono = read("C", "lono_pooled")
    bar(lono, "model", metric)
    table(lono[["model", "n_evaluated", "log_RMSE", "MAE_USD"]])
    st.write("Removing Neighborhood improves expanded OLS under LONO. Compared with baseline, "
             "the reduced model has slightly higher log-RMSE and slightly lower dollar MAE.")
    st.caption("This development sensitivity combines geographic shift, unseen-category handling, and a development-selected specification. "
               "It does not isolate the causal effect of location or encoding.")
    st.subheader("Drop one added predictor")
    drop = read("C", "drop_one")
    bar(drop, "removed", "delta_" + metric)
    table(drop)
    st.caption("Positive change means deletion worsened the fixed-eight-predictor model. "
               "BsmtExposure contributes conditionally despite its zero nested-selection frequency.")
    st.subheader("Sensitivity scenarios")
    scenarios = read("C", "robustness_metrics")
    scenario = st.selectbox("Scenario", scenarios.scenario.drop_duplicates().tolist())
    subset = scenarios.loc[scenarios.scenario == scenario]
    bar(subset, "model", metric)
    table(subset)
    st.caption("Nine saved scenarios compare four model families. GAM leads their point estimates; no scenario-specific uncertainty intervals are available.")
    with st.expander("Target and quality-coding sensitivity"):
        table(read("C", "modeling_choices"))
        st.write("Dollar-target OLS with numeric quality produced two nonpositive predictions. "
                 "Full-sample dollar MAE and log error on the 1,166 common positive predictions answer different questions; predictions were not silently clipped.")
    with st.expander("Six-predictor exploratory OLS"):
        table(read("C", "secondary_core"))
        st.caption("Development-only secondary analysis; neither this model nor the wider-grid forest was included in the final holdout panel.")
    source("task_c/bootstrap_original.csv, lono_pooled.csv, drop_one.csv, and robustness_metrics.csv.")

elif page == "Final Holdout":
    st.header("Final assessment: 292 reserved sales")
    st.success("Completed final assessment · Original five models · Specifications frozen before scoring")
    st.write("Final models were trained on all 1,168 development sales. Tuning used development folds only. "
             "All 292 holdout sales were retained, with no holdout-driven feature, tuning, exclusion, or calibration changes.")
    st.subheader("Recorded holdout performance")
    metric = metric_selector("Holdout metric", "holdout_metric")
    if metric in ["log_RMSE", "MAE_USD"]:
        ci = read("D", "holdout_metric_intervals")
        ci = ci.loc[ci.metric == metric].set_index("model").reindex(MODEL_ORDER).reset_index()
        ci["upper_error"] = ci.ci_high - ci.point_estimate
        ci["lower_error"] = ci.point_estimate - ci.ci_low
        f = px.bar(ci, x="model", y="point_estimate", color="model", error_y="upper_error",
                   error_y_minus="lower_error", color_discrete_map=MODEL_COLORS,
                   labels={"model": "Model", "point_estimate": LABELS[metric]})
        chart(f)
        st.caption("Bars show point estimates; error bars show individual 95% bootstrap intervals. "
                   "Use the paired differences below to assess the planned comparisons.")
    else:
        bar(holdout, "model", metric)
    results_table(holdout, "final_holdout_metrics")
    st.subheader("Development OOF versus final holdout")
    comparison_metric = metric_selector("Comparison metric", "development_holdout_metric", ["log_RMSE", "MAE_USD"])
    comparison = read("D", "development_vs_holdout")
    long = comparison[["model", "development_OOF_" + comparison_metric, comparison_metric]].rename(
        columns={"development_OOF_" + comparison_metric: "Development OOF", comparison_metric: "Final holdout"})
    long = long.melt(id_vars="model", var_name="Assessment", value_name="Error")
    chart(px.bar(long, x="model", y="Error", color="Assessment", barmode="group",
                 labels={"model": "Model", "Error": LABELS[comparison_metric]},
                 color_discrete_map={"Development OOF": "#94a3b8", "Final holdout": "#2563eb"}))
    st.caption("Different assessment rows and training sample sizes contribute to these differences. "
               "Higher holdout error alone does not quantify overfitting. Fixed-input OOF scores also condition on selection.")
    st.subheader("Planned paired comparisons")
    pair_metric = metric_selector("Paired-difference metric", "final_paired_metric", ["log_RMSE", "MAE_USD"])
    paired_plot(primary, pair_metric, final=True)
    paired_table = primary.loc[primary.metric == pair_metric, ["comparison_role", "candidate", "reference", "metric", "difference", "ci_low", "ci_high", "interval_contains_zero"]].copy()
    for column in ["difference", "ci_low", "ci_high"]:
        paired_table[column] = paired_table[column].map(lambda v: f"${v:,.2f}" if pair_metric == "MAE_USD" else f"{v:+.6f}")
    table(paired_table)
    st.info(f"Primary: expanded OLS improves on baseline (MAE reduction ${baseline.MAE_USD - expanded.MAE_USD:,.0f}). "
            f"Secondary: GAM's additional ${expanded.MAE_USD - gam.MAE_USD:,.0f} MAE reduction remains uncertain; both paired intervals include zero.")
    st.caption("5,000 paired house resamples with fitted predictions fixed. These intervals omit refitting, "
               "selection uncertainty, neighborhood dependence, and multiplicity adjustment. An interval containing zero does not establish equivalence.")
    st.subheader("What do the accuracy percentages mean?")
    coverage = holdout[["model", "within_10pct", "within_20pct"]].copy()
    coverage["Sales within 10%"] = np.rint(coverage.within_10pct * holdout.n_holdout / 100).astype(int)
    coverage["Sales within 20%"] = np.rint(coverage.within_20pct * holdout.n_holdout / 100).astype(int)
    table(coverage)
    st.write("GAM's 11.64% MAPE is an average: 181 of 292 predictions were within 10% of the actual price, "
             "and 250 were within 20%. These shares are not prediction intervals or deployment guarantees.")
    with st.expander("Frozen specification and validation record"):
        table(read("D", "final_parameters")[["model", "training_rows", "selected_parameters"]])
        st.write("Log predictions were converted with exp, without smearing or clipping. "
                 "The secondary six-predictor model and wider-grid forest were excluded from this final panel.")
        st.write("No unseen levels occurred in the selected categorical inputs on this holdout. "
                 "This final test therefore does not replace the geographic LONO check.")
        audit = read_json("D", "independent_validation")
        st.caption(f"Source records: evaluation {status['status']}; independent saved-result audit {audit['audit_status']}. "
                   "This dashboard reads the recorded aggregate evidence and does not fit or retune models.")
    source("Latest GitHub task_d: holdout_metrics.csv, development_vs_holdout.csv, holdout_metric_intervals.csv, and holdout_pairwise_bootstrap.csv.")

elif page == "AI Integration":
    st.header("Human–AI research workflow")
    st.write("Generate → Question → Cross-review → Refine → Interpret")
    table(pd.DataFrame({
        "Initial analysis / question": ["Model ranking", "Dollar errors", "Actual-price groups", "Categorical interpretation", "Random cross-validation", "Final assessment"],
        "Refinement": ["Paired bootstrap uncertainty", "Compare log and relative errors", "Predicted-price calibration",
                       "Check sample counts and selection stability", "Leave-one-neighborhood-out validation", "Frozen protocol and saved-result verification"],
    }))
    st.write("ChatGPT and Claude supported iterative coding, review, and interpretation. "
             "Team members questioned assumptions, cross-checked evidence, and revised the analysis.")
    st.subheader("Task C's contribution")
    st.write("Task C reviewed the log target and dollar conversion, checked CV/OOF consistency, challenged claims of GAM superiority, "
             "compared error scales, requested predicted-price calibration, examined rare categories and coefficient stability, "
             "and added the 10% and 20% accuracy summaries. Task B supplied underlying robustness fits and bootstrap results; "
             "Task C checked, integrated, and interpreted them.")
    st.caption("The report, blog, and dashboard display saved results. Preparing these views does not constitute model retraining or a new holdout evaluation.")

else:
    st.header("Findings and limitations")
    st.write(f"• Adding the selected housing information improves the three-variable OLS reference: final holdout log-RMSE falls "
             f"from {baseline.log_RMSE:.4f} to {expanded.log_RMSE:.4f}, and MAE falls by ${baseline.MAE_USD - expanded.MAE_USD:,.0f}. Both planned intervals support the improvement.\n\n"
             f"• GAM has the lowest holdout point estimates ({gam.log_RMSE:.4f} log-RMSE; ${gam.MAE_USD:,.0f} MAE), "
             "but its paired intervals against expanded OLS include zero. Its superiority is not established.\n\n"
             "• Neighborhood information helps under random CV, while the LONO analysis reveals a separate transfer limitation.\n\n"
             "• The information bundle is supported within this sampled market. Individual features' causal effects and reliable deployment in new markets are not established.")
    results_table(holdout[["model"] + METRICS + ["within_10pct", "within_20pct"]], "conclusion_holdout_metrics")
    st.warning("One historical market, sparse categories, retrospective diagnostics, fixed-feature selection optimism, "
               "and conditional bootstrap uncertainty limit generalization. The now-observed holdout should not be reused for optimization.")
    st.write("Next steps require a new evaluation protocol: fresh geographic or temporal data, transferable location measures, "
             "model-specific feature searches, repeated nested assessment, and calibrated prediction intervals.")
    source("Final results and qualifications match the latest GitHub blog and task_d evidence.")
