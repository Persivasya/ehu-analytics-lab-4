import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_baby_weight_anova_test(story):
    """
    Perform a one-way ANOVA test to check if there is a significant difference 
    in average monthly weight gain between three feeding groups, and perform 
    post-hoc analysis if significant.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data from scenario
    only_breast = [794.1, 716.9, 993., 724.7, 760.9, 908.2, 659.3, 690.8, 768.7, 
                   717.3, 630.7, 729.5, 714.1, 810.3, 583.5, 679.9, 865.1]
    only_formula = [898.8, 881.2, 940.2, 966.2, 957.5, 1061.7, 1046.2, 980.4, 895.6, 
                    919.7, 1074.1, 952.5, 796.3, 859.6, 871.1, 1047.5, 919.1, 1160.5, 996.9]
    both = [976.4, 656.4, 861.2, 706.8, 718.5, 717.1, 759.8, 894.6, 867.6, 805.6, 
            765.4, 800.3, 789.9, 875.3, 740., 799.4, 790.3, 795.2, 823.6, 818.7, 
            926.8, 791.7, 948.3]
    
    # Convert to numpy arrays
    group1 = np.array(only_breast)
    group2 = np.array(only_formula)
    group3 = np.array(both)
    
    groups = [group1, group2, group3]
    group_names = ['Only Breast', 'Only Formula', 'Both']
    
    # Calculate descriptive statistics
    n1, n2, n3 = len(group1), len(group2), len(group3)
    mean1, mean2, mean3 = np.mean(group1), np.mean(group2), np.mean(group3)
    std1, std2, std3 = np.std(group1, ddof=1), np.std(group2, ddof=1), np.std(group3, ddof=1)
    
    # Perform one-way ANOVA
    f_statistic, p_value = stats.f_oneway(group1, group2, group3)
    
    # Calculate degrees of freedom
    k = 3  # number of groups
    df_between = k - 1
    df_within = (n1 + n2 + n3) - k
    df_total = (n1 + n2 + n3) - 1
    
    # Calculate sum of squares (for additional information)
    grand_mean = np.mean(np.concatenate([group1, group2, group3]))
    ss_between = n1 * (mean1 - grand_mean)**2 + n2 * (mean2 - grand_mean)**2 + n3 * (mean3 - grand_mean)**2
    ss_within = (n1 - 1) * std1**2 + (n2 - 1) * std2**2 + (n3 - 1) * std3**2
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    
    # Check assumptions
    # Normality test (Shapiro-Wilk for each group)
    shapiro1_stat, shapiro1_p = stats.shapiro(group1)
    shapiro2_stat, shapiro2_p = stats.shapiro(group2)
    shapiro3_stat, shapiro3_p = stats.shapiro(group3)
    
    # Homogeneity of variances (Levene's test)
    levene_stat, levene_p = stats.levene(group1, group2, group3)
    
    # Significance level
    alpha = 0.05
    is_significant = p_value < alpha
    
    # Post-hoc analysis if significant (Tukey's HSD or pairwise t-tests)
    posthoc_results = []
    if is_significant:
        # Perform pairwise t-tests with Bonferroni correction
        pairs = list(combinations([(0, group1, 'Only Breast'), 
                                  (1, group2, 'Only Formula'), 
                                  (2, group3, 'Both')], 2))
        bonferroni_alpha = alpha / len(pairs)  # Bonferroni correction
        
        for (idx1, data1, name1), (idx2, data2, name2) in pairs:
            t_stat, p_val = stats.ttest_ind(data1, data2)
            is_sig = p_val < bonferroni_alpha
            posthoc_results.append({
                'Group1': name1,
                'Group2': name2,
                'Mean1': np.mean(data1),
                'Mean2': np.mean(data2),
                'Difference': np.mean(data2) - np.mean(data1),
                't-statistic': t_stat,
                'p-value': p_val,
                'Bonferroni α': bonferroni_alpha,
                'Significant': is_sig
            })
    
    # Add heading
    add_heading(story, "One-Way ANOVA: Baby Weight Gain Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> A pediatrician wants to see the effect of formula consumption "
        "on the average monthly weight gain (in grams) of babies. Data was collected from "
        "three different groups: exclusively breastfed children, children fed only with "
        "formula, and children fed with both formula and breast milk."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Only Breast': [
            f"{n1}",
            f"{mean1:.2f}",
            f"{std1:.2f}",
            f"{np.min(group1):.2f}",
            f"{np.max(group1):.2f}"
        ],
        'Only Formula': [
            f"{n2}",
            f"{mean2:.2f}",
            f"{std2:.2f}",
            f"{np.min(group2):.2f}",
            f"{np.max(group2):.2f}"
        ],
        'Both': [
            f"{n3}",
            f"{mean3:.2f}",
            f"{std3:.2f}",
            f"{np.min(group3):.2f}",
            f"{np.max(group3):.2f}"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Mean (x̄)', 'Std Dev (s)', 'Minimum', 'Maximum']
    )
    add_statistics_table(story, summary_df)
    
    # Add assumptions check
    add_heading(story, "Assumptions Check")
    
    assumptions_data = {
        'Only Breast': [
            f"{shapiro1_stat:.4f}",
            f"{shapiro1_p:.4f}",
            "Normal" if shapiro1_p > 0.05 else "Not normal"
        ],
        'Only Formula': [
            f"{shapiro2_stat:.4f}",
            f"{shapiro2_p:.4f}",
            "Normal" if shapiro2_p > 0.05 else "Not normal"
        ],
        'Both': [
            f"{shapiro3_stat:.4f}",
            f"{shapiro3_p:.4f}",
            "Normal" if shapiro3_p > 0.05 else "Not normal"
        ]
    }
    assumptions_df = pd.DataFrame(
        assumptions_data,
        index=['Shapiro-Wilk Statistic', 'p-value', 'Normality']
    )
    add_statistics_table(story, assumptions_df)
    
    # Levene's test for homogeneity of variances
    levene_data = {
        'Value': [
            f"{levene_stat:.4f}",
            f"{levene_p:.4f}",
            "Equal variances" if levene_p > 0.05 else "Unequal variances"
        ]
    }
    levene_df = pd.DataFrame(
        levene_data,
        index=['Levene\'s Test Statistic', 'p-value', 'Variance Assumption']
    )
    add_statistics_table(story, levene_df)
    
    # Add ANOVA results
    add_heading(story, "ANOVA Test Results")
    
    anova_results_data = {
        'Value': [
            f"{f_statistic:.4f}",
            f"{df_between}",
            f"{df_within}",
            f"{df_total}",
            f"{ms_between:.2f}",
            f"{ms_within:.2f}",
            f"{p_value:.4f}",
            f"{alpha}"
        ]
    }
    anova_results_df = pd.DataFrame(
        anova_results_data,
        index=['F-statistic', 'df (Between)', 'df (Within)', 'df (Total)',
               'MS (Between)', 'MS (Within)', 'p-value', 'Significance Level (α)']
    )
    add_statistics_table(story, anova_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ₁ = μ₂ = μ₃ (no difference between groups)<br/>"
        f"• Alternative Hypothesis (H₁): At least one group mean differs<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: One-way ANOVA<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• F-statistic: {f_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• Degrees of freedom (Between): {df_between}<br/>"
        f"• Degrees of freedom (Within): {df_within}<br/>"
        f"• Mean Square (Between): {ms_between:.2f}<br/>"
        f"• Mean Square (Within): {ms_within:.2f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that there is a significant difference in average monthly "
            f"weight gain between at least two of the three feeding groups."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that there is a significant difference in average "
            f"monthly weight gain between the three feeding groups."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Post-hoc analysis if significant
    if is_significant and posthoc_results:
        add_heading(story, "Post-Hoc Analysis (Pairwise Comparisons)")
        
        posthoc_note = (
            "<b>Note:</b> Since the ANOVA test revealed a significant difference, "
            "pairwise comparisons were performed using independent t-tests with "
            "Bonferroni correction to control for multiple comparisons."
        )
        story.append(Paragraph(posthoc_note, getSampleStyleSheet()['Normal']))
        story.append(Spacer(1, 0.15*inch))
        
        # Create post-hoc results table
        posthoc_data = []
        for result in posthoc_results:
            posthoc_data.append([
                result['Group1'],
                result['Group2'],
                f"{result['Mean1']:.2f}",
                f"{result['Mean2']:.2f}",
                f"{result['Difference']:+.2f}",
                f"{result['t-statistic']:.4f}",
                f"{result['p-value']:.4f}",
                f"{result['Bonferroni α']:.4f}",
                "Yes" if result['Significant'] else "No"
            ])
        
        posthoc_table_data = [['Group 1', 'Group 2', 'Mean 1', 'Mean 2', 'Difference', 
                               't-statistic', 'p-value', 'Bonferroni α', 'Significant']] + posthoc_data
        
        posthoc_table = Table(posthoc_table_data)
        posthoc_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
        ]))
        
        story.append(posthoc_table)
        story.append(Spacer(1, 0.15*inch))
        
        # Summary of post-hoc results
        significant_pairs = [r for r in posthoc_results if r['Significant']]
        if significant_pairs:
            posthoc_summary = "<b>Significant Differences Found:</b><br/>"
            for result in significant_pairs:
                posthoc_summary += (
                    f"• {result['Group1']} vs {result['Group2']}: "
                    f"Difference = {result['Difference']:+.2f} grams "
                    f"(p = {result['p-value']:.4f})<br/>"
                )
        else:
            posthoc_summary = (
                "<b>No significant pairwise differences found after Bonferroni correction.</b>"
            )
        
        story.append(Paragraph(posthoc_summary, getSampleStyleSheet()['Normal']))
        story.append(Spacer(1, 0.2*inch))
    elif is_significant:
        story.append(Spacer(1, 0.2*inch))

