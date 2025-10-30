def plot_main_extracellular_barplot(df):
    """
    Creates a grouped bar plot of extracellular metabolite-to-glucose ratios,
    with statistical annotations comparing the "untreated" (baseline) and "ADR"
    conditions for each metabolite. Also performs an overall one‐way ANOVA across
    conditions.

    Parameters:
      df (pd.DataFrame): Input DataFrame containing at least the following columns:
          - "metabolite"
          - "ratio_metabolite_glucose_area_1e6_cells"
          - "condition"

    Returns:
      matplotlib.figure.Figure: The generated figure.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import ttest_ind, f_oneway

    # Required columns for this plot:
    required_cols = {"metabolite", "ratio_metabolite_glucose_area_1e6_cells", "condition"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing the following required columns: {missing}")

    # Selection rule: Filter for extracellular measurements:
    # "metabolite" defined and "condition" in {"untreated", "ADR"} 
    df_filtered = df.copy()
    df_filtered = df_filtered[df_filtered["metabolite"].notna()]
    df_filtered = df_filtered[df_filtered["condition"].isin(["untreated", "ADR"])]

    # If no data remains, raise an error.
    if df_filtered.empty:
        raise ValueError("No data available after filtering for extracellular measurements.")

    # Set a fixed hue order so that baseline always comes first.
    hue_order = ["untreated", "ADR"]

    # Determine the order of metabolites from the data
    order = sorted(df_filtered["metabolite"].unique())

    # Configure fonts (based on spec: base_pt=10, weight="normal")
    plt.rcParams.update({
        "font.size": 10,
        "font.weight": "normal"
    })

    # Figure parameters: width_in=5, height_in=4, dpi=300 (clamped between 100 and 300)
    dpi = int(300)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=dpi)

    # Create the barplot using Seaborn.
    # Use palette override as "viridis" for the "color" mapping.
    # Let the barplot show the mean with error bars (using standard deviation as ci).
    sns.barplot(
        data=df_filtered,
        x="metabolite",
        y="ratio_metabolite_glucose_area_1e6_cells",
        hue="condition",
        order=order,
        hue_order=hue_order,
        palette="viridis",
        ci="sd",
        ax=ax
    )

    # Set axis labels and title
    ax.set_xlabel("Metabolite")
    ax.set_ylabel("Extracellular Ratio (metabolite / glucose area per 1e6 cells)")
    ax.set_title("Extracellular Metabolite-to-Glucose Ratio")

    # Perform overall ANOVA test across conditions (ignoring metabolite grouping).
    # Extract values for each condition.
    groups = []
    for cond in hue_order:
        group_vals = df_filtered.loc[df_filtered["condition"] == cond, "ratio_metabolite_glucose_area_1e6_cells"]
        if len(group_vals) > 0:
            groups.append(group_vals)
    if len(groups) >= 2:
        try:
            f_stat, p_overall = f_oneway(*groups)
        except Exception as e:
            raise RuntimeError("Error during overall ANOVA computation: " + str(e))
    else:
        p_overall = np.nan

    # Append overall test result in the figure suptitle.
    if not np.isnan(p_overall):
        p_formatted = format(p_overall, ".3g")
        fig.suptitle(f"Overall ANOVA p = {p_formatted}", fontsize=10, weight="normal")

    # Now compute pairwise statistical comparisons per metabolite (untreated vs ADR)
    # as dictated by the stat_annotations: paired_by is empty, baseline_group is "untreated".
    # We will store one p-value per metabolite where both conditions are available.
    comparisons = []
    for met in order:
        sub_df = df_filtered[df_filtered["metabolite"] == met]
        # Ensure both conditions are present.
        if set(sub_df["condition"].unique()) >= set(hue_order):
            group1 = sub_df[sub_df["condition"] == "untreated"]["ratio_metabolite_glucose_area_1e6_cells"]
            group2 = sub_df[sub_df["condition"] == "ADR"]["ratio_metabolite_glucose_area_1e6_cells"]
            # Ensure non-empty groups
            if len(group1) > 0 and len(group2) > 0:
                t_stat, p_value = ttest_ind(group1, group2, equal_var=False)
                comparisons.append({
                    "metabolite": met,
                    "untreated_n": len(group1),
                    "ADR_n": len(group2),
                    "raw_p": p_value
                })

    # Adjust p-values using Holm correction if at least one comparison was made.
    m = len(comparisons)
    if m > 0:
        # Sort comparisons by raw p value.
        comparisons_sorted = sorted(comparisons, key=lambda x: x["raw_p"])
        # Apply Holm correction.
        for rank, comp in enumerate(comparisons_sorted, start=1):
            # Holm: multiply by (m - rank + 1)
            comp["adj_p"] = min(comp["raw_p"] * (m - rank + 1), 1.0)
        # To preserve order with respect to metabolites, create a lookup dict:
        p_adjust_lookup = {comp["metabolite"]: comp["adj_p"] for comp in comparisons_sorted}
    else:
        p_adjust_lookup = {}

    # Determine star annotations based on thresholds.
    def stars_from_p(p):
        # thresholds: 0.001 -> '***', 0.01 -> '**', 0.05 -> '*', otherwise 'ns'
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        else:
            return "ns"

    # For drawing the brackets, we need to know the x positions of bars.
    # Seaborn draws bars grouped by x category with dodge.
    # Assuming hue_order = ["untreated", "ADR"], the patches are ordered by group.
    patches = ax.patches
    # Compute a global maximum bar height to help determine bracket positions.
    global_max = max([patch.get_height() for patch in patches]) if patches else 0
    # Use an offset proportional to the overall maximum.
    offset = global_max * 0.05 if global_max > 0 else 0.1

    # Map each metabolite (in order) to the appropriate bar patches.
    # In a grouped plot with two hues, patches are drawn such that for the i-th metabolite,
    # the untreated bar is at patch index (i*2) and the ADR bar is at (i*2 + 1)
    n_hues = len(hue_order)
    for i, met in enumerate(order):
        # Only add annotation if a valid comparison exists for this metabolite.
        if met not in p_adjust_lookup:
            continue
        # Find the corresponding patches.
        base_index = i * n_hues
        if base_index + n_hues - 1 >= len(patches):
            continue  # safety check
        patch_untreated = patches[base_index]  # untreated assumed to be first
        patch_ADR = patches[base_index + 1]      # ADR assumed to be second

        # Get the center locations of each bar.
        x1 = patch_untreated.get_x() + patch_untreated.get_width()/2
        x2 = patch_ADR.get_x() + patch_ADR.get_width()/2
        # Heights of the bars.
        y1 = patch_untreated.get_height()
        y2 = patch_ADR.get_height()
        # Choose the top of the bracket a bit above the higher bar.
        bar_top = max(y1, y2)
        bracket_y = bar_top + offset
        bracket_height = offset * 0.5  # additional height for the bracket line

        # Draw a bracket: vertical line down from each bar and horizontal connector.
        # Coordinates for bracket: from (x1, bracket_y) vertical up then horizontal to (x2, bracket_y)
        ax.plot([x1, x1, x2, x2],
                [bracket_y, bracket_y + bracket_height, bracket_y + bracket_height, bracket_y],
                lw=1.5, c='black')

        # Determine star annotation from adjusted p.
        adj_p = p_adjust_lookup[met]
        star_text = stars_from_p(adj_p)
        # Optionally include sample sizes as (n1, n2)
        # Find the corresponding counts from comparisons
        n_text = ""
        for comp in comparisons:
            if comp["metabolite"] == met:
                n_text = f" (n={comp['untreated_n']}, {comp['ADR_n']})"
                break

        # Combined text.
        annotation = star_text + n_text

        # Place the annotation text above the bracket.
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, bracket_y + bracket_height + (offset * 0.1), annotation,
                ha="center", va="bottom", color="black", fontsize=10, weight="normal")

    # Adjust layout: tight_layout is true per spec.
    fig.tight_layout()

    # Add legend title if desired.
    ax.legend(title="Condition")

    return fig
