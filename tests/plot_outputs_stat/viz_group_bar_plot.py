def plot_viz_group_bar(df):
    """
    Create a grouped bar chart with statistical annotations.
    
    Expected DataFrame columns: "group", "value", "subject"
    
    The function plots mean values per group as bars (with error bars)
    and annotates each non-baseline group (compared to baseline "A")
    with paired Wilcoxon test results (using Holm‐adjusted p-values)
    over repeated measurements (paired by "subject") and reports Cohen's d.
    
    Returns a matplotlib Figure.
    """
    # Import required libraries
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    # Verify that the required columns are present
    required_columns = {"group", "value", "subject"}
    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise RuntimeError(f"Missing required columns: {missing}")

    # -------------------------
    # Set font properties based on specification
    # fonts: base_pt = 11, weight = regular (map "regular" to "normal")
    plt.rcParams.update({
        "font.size": 11,
        "font.weight": "normal"
    })

    # -------------------------
    # Figure parameters from spec:
    # width_in:6, height_in:4, dpi:200 (clamped 100-300), tight_layout: true, constrained_layout:false
    width_in = 6
    height_in = 4
    dpi = 200
    dpi = max(100, min(dpi, 300))  # clamp dpi between 100 and 300

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    
    # Apply tight_layout because figure.constrained_layout is false and tight_layout is true.
    fig.tight_layout()
    
    # -------------------------
    # Prepare the data for plotting:
    # Use the provided mapping: x = "group", y = "value"
    # Order the groups alphabetically (or by natural order from data)
    groups = sorted(df["group"].unique())
    
    # Create the bar plot with seaborn. Here we plot the mean with error bars (95% CI by default).
    # Since no specific estimator is mentioned, we use the mean.
    sns.barplot(x="group", y="value", data=df, order=groups, ax=ax, ci="sd", capsize=0.1, errcolor="black", edgecolor="black")
    
    # Annotate sample sizes (show_n is true)
    sample_counts = df.groupby("group")["value"].count()
    
    # Create a mapping from group to x position and bar height
    pos_dict = {}
    # Seaborn returns patches for each bar in the same order as `groups`
    for patch, grp in zip(ax.patches, groups):
        x_center = patch.get_x() + patch.get_width()/2.
        height = patch.get_height()
        pos_dict[grp] = (x_center, height)
        # Annotate sample size above the bar
        ax.text(x_center, height, f"n={sample_counts[grp]}", ha='center', va='bottom', fontsize=9, color="black")
    
    # -------------------------
    # Compute overall statistical test (Friedman test) 
    # (only for subjects with complete data across groups)
    pivot = df.pivot(index="subject", columns="group", values="value")
    pivot_complete = pivot.dropna()
    overall_ptext = ""
    if pivot_complete.shape[0] > 0 and pivot_complete.shape[1] >= 2:
        # Arrange values in the same order as in "groups"
        try:
            values_for_test = [pivot_complete[g] for g in groups if g in pivot_complete.columns]
            if len(values_for_test) >= 2:
                stat, overall_p = stats.friedmanchisquare(*values_for_test)
                overall_ptext = f"Friedman test p = {overall_p:.3g}"
        except Exception as e:
            overall_ptext = "Friedman test error"
    
    # Optionally, set the title to include overall test result.
    if overall_ptext:
        ax.set_title(overall_ptext)
    else:
        ax.set_title("Group Comparison")
    
    # -------------------------
    # Statistical annotations for pairwise comparisons:
    # Pairwise test: Wilcoxon paired test comparing each group vs baseline
    # Baseline group as specified: "A"
    baseline = "A"
    paired_results = {}
    cohen_d_dict = {}
    # Only perform if baseline exists in the data
    if baseline not in pivot.columns:
        raise RuntimeError(f"Baseline group '{baseline}' not found in the data.")
    
    # For each other group, perform paired Wilcoxon test using subjects with both measurements.
    for grp in pivot.columns:
        if grp == baseline:
            continue
        # Select paired measurements and drop subjects with missing data in either group
        paired = pivot[[baseline, grp]].dropna()
        if paired.shape[0] < 1:
            continue  # Not enough data for the test
        try:
            stat_res = stats.wilcoxon(paired[baseline], paired[grp])
            paired_results[grp] = stat_res.pvalue
        except Exception as e:
            raise RuntimeError(f"Wilcoxon test failed for baseline '{baseline}' vs '{grp}': {str(e)}")
        # Compute Cohen's d for paired samples: mean(diff) / std(diff)
        diffs = paired[grp] - paired[baseline]
        std_diff = diffs.std(ddof=1)
        d = diffs.mean() / std_diff if std_diff != 0 else 0.0
        cohen_d_dict[grp] = d

    # Apply Holm correction for multiple comparisons if more than one test is performed
    if paired_results:
        m = len(paired_results)
        # Sort groups by their raw p-values (ascending)
        sorted_tests = sorted(paired_results.items(), key=lambda x: x[1])
        adjusted_p = {}
        # Holm correction: adjusted_p = min(1, raw_p*(m - rank))
        # And ensure monotonicity (non-decreasing order w.r.t. raw p-values)
        previous_adj = 0
        for i, (grp, raw_p) in enumerate(sorted_tests):
            # rank starts at 1; multiplier is (m - i)
            adj = raw_p * (m - i)
            # Ensure monotonicity: each adjusted p should be at least as large as the previous one.
            if adj < previous_adj:
                adj = previous_adj
            else:
                previous_adj = adj
            adjusted_p[grp] = min(adj, 1.0)
    else:
        adjusted_p = {}
    
    # -------------------------
    # Annotate the bars with significance brackets using the style "bracket_stars".
    # For each pair (baseline, grp), plot a bracket connecting the two bars.
    # Determine vertical offset based on the data range.
    y_max = df["value"].max()
    offset = y_max * 0.05 if y_max != 0 else 0.1

    for grp, raw_p in paired_results.items():
        # Use the Holm adjusted p-value for annotation.
        p_val = adjusted_p.get(grp, raw_p)
        
        # Determine star annotation based on star_thresholds [0.05, 0.01, 0.001]
        if p_val <= 0.001:
            stars = "***"
        elif p_val <= 0.01:
            stars = "**"
        elif p_val <= 0.05:
            stars = "*"
        else:
            stars = "n.s."
        
        # Determine x positions and bar heights for baseline and grp
        if baseline not in pos_dict or grp not in pos_dict:
            continue  # Skip if positions not available
        x1, h1 = pos_dict[baseline]
        x2, h2 = pos_dict[grp]
        # Get the bracket's horizontal span
        start_x, end_x = (x1, x2) if x1 < x2 else (x2, x1)
        # Determine bracket height: add an offset above the taller bar
        bracket_y = max(h1, h2) + offset
        # Increase bracket height slightly if needed to separate from other annotations:
        line_height = offset * 0.5
        
        # Draw the bracket lines
        ax.plot([start_x, start_x, end_x, end_x],
                [bracket_y, bracket_y + line_height, bracket_y + line_height, bracket_y],
                color='black', lw=1.5)
        # Place the text at the center of the bracket
        text_x = (start_x + end_x) / 2.
        text_y = bracket_y + line_height
        # Format the p-value based on p_format spec (".3g")
        p_text = f"{p_val:.3g}"
        # Also include effect size (Cohen's d) in the annotation
        d_val = cohen_d_dict.get(grp, None)
        if d_val is not None:
            effect_text = f", d={d_val:.2f}"
        else:
            effect_text = ""
        annotation = f"{stars} (p={p_text}{effect_text})"
        ax.text(text_x, text_y, annotation, ha='center', va='bottom', color='black', fontsize=9)
    
    # -------------------------
    # Final axis labeling and styling adjustments:
    ax.set_xlabel("Group")
    ax.set_ylabel("Value")
    
    # Use plain tick formatting if specified (tick_format "plain" for both x and y)
    # Since "plain" is the default, no additional transformation is needed.
    
    # Remove legend since color mapping is not used.
    ax.get_legend().remove() if ax.get_legend() is not None else None

    return fig
