def plot_inset_intracellular_barplot(df):
    """
    Creates an inset intracellular barplot from the provided DataFrame.
    
    The function expects at least the following columns:
      - "metabolite_2"
      - "x13c_area_1e6_cells"
      - "condition_2"
    
    For intracellular measurements (after 13C6-glucose labeling),
    a single representative row is selected per unique combination of 
    'metabolite_2' and 'condition_2' (using the first row encountered).
    
    A barplot is drawn with:
      - x-axis: metabolite_2 (categories)
      - y-axis: x13c_area_1e6_cells (numeric)
      - color/hue: condition_2, using the "plasma" palette.
    
    Additionally, if possible (i.e. if there are at least 2 replicates in the raw data),
    pairwise comparisons are conducted between the baseline group ("untreated")
    and each other condition for each metabolite. The Welch t-test is performed,
    Holm-Bonferroni correction is applied, and significant comparisons are annotated
    on the plot a bracket with stars. Counts ("n=") are also shown if available.

    The figure is constructed with the following specifications:
      - Size: 3 inches x 2.5 inches
      - DPI: 300 (clamped between 100 and 300)
      - Layout: tight_layout() is used.
      - Base font size: 10pt and weight "normal".
    
    Parameters:
        df (pandas.DataFrame): The input data with the expected columns.
    
    Returns:
        matplotlib.figure.Figure: The figure object with the generated plot.
    
    Raises:
        RuntimeError: If required columns are missing.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import ttest_ind

    # Verify required columns are present.
    required_cols = ["metabolite_2", "x13c_area_1e6_cells", "condition_2"]
    for col in required_cols:
        if col not in df.columns:
            raise RuntimeError(f"Required column '{col}' is missing from the dataframe.")

    # Drop rows with missing critical values.
    df_clean = df.dropna(subset=required_cols).copy()

    # Ensure that the y-variable is numeric. Convert (and drop failures).
    df_clean["x13c_area_1e6_cells"] = pd.to_numeric(df_clean["x13c_area_1e6_cells"], errors="coerce")
    df_clean = df_clean.dropna(subset=["x13c_area_1e6_cells"])

    # -------------------------------------------------------------------------
    # Selection rule: For intracellular measurements, select one representative
    # row per unique combination of 'metabolite_2' and 'condition_2'.
    # -------------------------------------------------------------------------
    df_rep = df_clean.groupby(["metabolite_2", "condition_2"], as_index=False).first()

    # -------------------------------------------------------------------------
    # Create the figure using the provided figure parameters.
    # Figure: width=3 in, height=2.5 in, dpi=300; using tight_layout.
    # -------------------------------------------------------------------------
    width_in = 3
    height_in = 2.5
    dpi = 300  # already within 100-300
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)

    # -------------------------------------------------------------------------
    # Configure publication-quality fonts according to the spec.
    # Base font size: 10pt; weight: normal.
    # -------------------------------------------------------------------------
    plt.rcParams.update({'font.size': 10, 'font.weight': 'normal'})

    # -------------------------------------------------------------------------
    # Determine the order for x and hue axes.
    # -------------------------------------------------------------------------
    x_categories = sorted(df_rep["metabolite_2"].unique())
    hue_categories = sorted(df_rep["condition_2"].unique())

    # -------------------------------------------------------------------------
    # Plot the bars using seaborn. 
    # - x: metabolite_2, y: x13c_area_1e6_cells
    # - hue: condition_2 with palette "plasma".
    # - Disable confidence interval (ci) as we show a representative value.
    # -------------------------------------------------------------------------
    barplot = sns.barplot(
        data=df_rep,
        x="metabolite_2",
        y="x13c_area_1e6_cells",
        hue="condition_2",
        order=x_categories,
        hue_order=hue_categories,
        palette="plasma",
        ci=None,
        ax=ax
    )

    # -------------------------------------------------------------------------
    # Annotate each bar with the count ("n") using the raw data (df_clean).
    # Use grouping on the raw data (df_clean) since replicates might be more than one.
    # -------------------------------------------------------------------------
    counts = df_clean.groupby(["metabolite_2", "condition_2"]).size().reset_index(name="count")
    count_dict = {(row["metabolite_2"], row["condition_2"]): row["count"] for _, row in counts.iterrows()}

    # Seaborn's barplot creates one rectangular patch per (x, hue)
    # Given our ordering, patches are drawn groupwise for each x category.
    patch_dict = {}
    num_hues = len(hue_categories)
    patches = ax.patches  # list of Rectangle objects
    for i, x_cat in enumerate(x_categories):
        for j, hue in enumerate(hue_categories):
            idx = i * num_hues + j
            if idx < len(patches):
                patch = patches[idx]
                patch_dict[(x_cat, hue)] = patch
                n = count_dict.get((x_cat, hue))
                if n is not None:
                    x_center = patch.get_x() + patch.get_width() / 2.0
                    # Place count text just above the bar.
                    ax.text(x_center, patch.get_height(),
                            f"n={n}", ha="center", va="bottom", fontsize=8)

    # -------------------------------------------------------------------------
    # STATISTICAL ANNOTATIONS:
    # If replicates permit (>=2 per group), perform pairwise Welch t-tests between
    # baseline group ("untreated") and each other condition for each metabolite.
    # Then correct p-values using Holm-Bonferroni and annotate with bracket_stars.
    # -------------------------------------------------------------------------
    # Use the raw cleaned data (df_clean) for statistical testing.
    comparisons = []  # to store each valid comparison along with computed p-value.
    baseline_label = "untreated"
    for x_cat in x_categories:
        group_data = df_clean[df_clean["metabolite_2"] == x_cat]
        baseline_vals = group_data[group_data["condition_2"] == baseline_label]["x13c_area_1e6_cells"]
        if len(baseline_vals) < 2:
            continue  # not enough samples for a reliable t-test
        for cond in hue_categories:
            if cond == baseline_label:
                continue
            test_vals = group_data[group_data["condition_2"] == cond]["x13c_area_1e6_cells"]
            if len(test_vals) < 2:
                continue
            # Perform Welch's t-test.
            stat, p_val = ttest_ind(baseline_vals, test_vals, equal_var=False)
            comparisons.append({
                "metabolite": x_cat,
                "condition": cond,
                "p_value": p_val
            })

    # Holm-Bonferroni correction for multiple comparisons.
    if comparisons:
        m = len(comparisons)
        # Sort comparisons by raw p-value.
        sorted_comps = sorted(enumerate(comparisons), key=lambda x: x[1]["p_value"])
        for rank, (idx, comp) in enumerate(sorted_comps, start=1):
            # Holm adjustment: multiply p-value by (m - rank + 1)
            comp["p_adjusted"] = min(comp["p_value"] * (m - rank + 1), 1.0)
        # Annotate each significant comparison.
        for comp in comparisons:
            p_adj = comp["p_adjusted"]
            # Determine stars according to thresholds: 0.05, 0.01, 0.001.
            if p_adj < 0.001:
                stars = '***'
            elif p_adj < 0.01:
                stars = '**'
            elif p_adj < 0.05:
                stars = '*'
            else:
                stars = ''
            if stars:
                # Get the corresponding patches from our dictionary.
                baseline_patch = patch_dict.get((comp["metabolite"], baseline_label))
                test_patch = patch_dict.get((comp["metabolite"], comp["condition"]))
                if baseline_patch is None or test_patch is None:
                    continue
                # Compute bar centers.
                x1 = baseline_patch.get_x() + baseline_patch.get_width() / 2.0
                x2 = test_patch.get_x() + test_patch.get_width() / 2.0
                y1 = baseline_patch.get_height()
                y2 = test_patch.get_height()
                # Determine the top among the two bars.
                y_max = max(y1, y2)
                # Offset relative to the current y-axis upper limit.
                offset = 0.05 * ax.get_ylim()[1]
                y_line = y_max + offset
                # Draw a bracket - using a step-like line.
                ax.plot([x1, x1, x2, x2],
                        [y_line, y_line + offset/2, y_line + offset/2, y_line],
                        lw=1.0, c="black")
                # Place significance stars above the bracket.
                x_text = (x1 + x2) / 2.0
                ax.text(x_text, y_line + offset/2 + 0.01 * ax.get_ylim()[1],
                        stars, ha="center", va="bottom", color="black", fontsize=8)

    # -------------------------------------------------------------------------
    # Final plot styling: set labels, title, and legend properties.
    # -------------------------------------------------------------------------
    ax.set_xlabel("Metabolite")
    ax.set_ylabel("x13C Area per 1e6 Cells")
    ax.set_title("Inset Intracellular Barplot")
    leg = ax.legend(title="Condition", fontsize=8, title_fontsize=8)
    if leg:
        leg.get_frame().set_edgecolor("black")
    
    # Use tight layout as specified.
    fig.tight_layout()

    return fig
