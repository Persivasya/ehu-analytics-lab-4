import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_transportation_test(story):
    """
    Perform a two-sample z-test for proportions to see if the proportion of people 
    using public transportation differs significantly between City X and City Y.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data from scenario
    # City X
    n1 = 1000
    x1 = 250  # number using public transportation
    p1 = x1 / n1  # proportion
    
    # City Y
    n2 = 1200
    x2 = 320  # number using public transportation
    p2 = x2 / n2  # proportion
    
    # Calculate difference in proportions
    proportion_difference = p2 - p1
    
    # Calculate pooled proportion (under null hypothesis that p1 = p2)
    pooled_proportion = (x1 + x2) / (n1 + n2)
    
    # Calculate standard error for two-sample proportion test
    # SE = sqrt(p_pooled(1-p_pooled)(1/n1 + 1/n2))
    standard_error = np.sqrt(pooled_proportion * (1 - pooled_proportion) * (1/n1 + 1/n2))
    
    # Calculate z-statistic
    # z = (p1 - p2) / SE
    z_statistic = proportion_difference / standard_error
    
    # Calculate p-value (two-tailed test)
    # For z-test, we use standard normal distribution
    p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
    
    # Calculate 95% confidence interval for difference in proportions using z-distribution
    confidence_level = 0.95
    z_critical = stats.norm.ppf((1 + confidence_level) / 2)
    margin_of_error = z_critical * standard_error
    ci_lower = proportion_difference - margin_of_error
    ci_upper = proportion_difference + margin_of_error
    
    # Calculate numbers not using public transportation
    x1_not = n1 - x1
    x2_not = n2 - x2
    
    # Add heading
    add_heading(story, "Two-Sample Z-Test for Proportions: Public Transportation Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> Two cities, City X and City Y, have recently implemented "
        "different public transportation campaigns. A survey finds that in City X, "
        "250 out of 1,000 people now use public transportation, while in City Y, "
        "320 out of 1,200 people use public transportation."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'City X': [
            f"{n1}",
            f"{x1}",
            f"{x1_not}",
            f"{p1*100:.2f}%",
            f"{(1-p1)*100:.2f}%"
        ],
        'City Y': [
            f"{n2}",
            f"{x2}",
            f"{x2_not}",
            f"{p2*100:.2f}%",
            f"{(1-p2)*100:.2f}%"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Use Public Transportation', 'Do Not Use Public Transportation',
               'Proportion Using (p̂)', 'Proportion Not Using']
    )
    add_statistics_table(story, summary_df)
    
    # Add note about z-test for proportions
    note_text = (
        "<b>Note:</b> A two-sample z-test for proportions is appropriate here because "
        "both sample sizes are large (n₁=1000 and n₂=1200, both > 30) and the conditions "
        "for using the normal approximation are met. The standard error is calculated "
        "using the pooled proportion under the null hypothesis that the proportions are equal."
    )
    story.append(Paragraph(note_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Check conditions
    condition1_cityx = n1 * p1
    condition2_cityx = n1 * (1 - p1)
    condition1_cityy = n2 * p2
    condition2_cityy = n2 * (1 - p2)
    
    conditions_text = (
        f"<b>Conditions Check:</b><br/>"
        f"<b>City X:</b><br/>"
        f"• n₁p₁ = {n1} × {p1:.3f} = {condition1_cityx:.1f} ≥ 10 ✓<br/>"
        f"• n₁(1-p₁) = {n1} × {1-p1:.3f} = {condition2_cityx:.1f} ≥ 10 ✓<br/>"
        f"<b>City Y:</b><br/>"
        f"• n₂p₂ = {n2} × {p2:.3f} = {condition1_cityy:.1f} ≥ 10 ✓<br/>"
        f"• n₂(1-p₂) = {n2} × {1-p2:.3f} = {condition2_cityy:.1f} ≥ 10 ✓<br/>"
        f"All conditions are satisfied, so the normal approximation is valid."
    )
    story.append(Paragraph(conditions_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add test results
    add_heading(story, "Test Results")
    
    # Create test results DataFrame
    test_results_data = {
        'Value': [
            f"{z_statistic:.4f}",
            f"{p_value:.4f}",
            f"{pooled_proportion*100:.2f}%",
            f"{proportion_difference*100:+.2f}%",
            f"{standard_error:.4f}",
            f"{ci_lower*100:.2f}% - {ci_upper*100:.2f}%",
            f"{confidence_level*100:.0f}%",
            f"{z_critical:.4f}"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['z-statistic', 'p-value', 'Pooled Proportion (p̂_pooled)', 
               'Proportion Difference (City Y - City X)', 'Standard Error', 
               '95% Confidence Interval', 'Confidence Level', 'z-critical (α=0.05)']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): p₁ = p₂ (no difference between cities)<br/>"
        f"• Alternative Hypothesis (H₁): p₁ ≠ p₂ (proportions differ)<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: Two-tailed two-sample z-test for proportions<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• City X proportion: {p1*100:.2f}% ({x1} out of {n1})<br/>"
        f"• City Y proportion: {p2*100:.2f}% ({x2} out of {n2})<br/>"
        f"• Proportion difference (City Y - City X): {proportion_difference*100:+.2f} percentage points<br/>"
        f"• Pooled proportion: {pooled_proportion*100:.2f}%<br/>"
        f"• z-statistic: {z_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval for difference: [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%]<br/>"
        f"• z-critical value (α=0.05, two-tailed): ±{z_critical:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that the proportion of people using public transportation "
            f"differs significantly between City X and City Y. City Y has a "
            f"{'higher' if proportion_difference > 0 else 'lower'} proportion of "
            f"{abs(proportion_difference)*100:.2f} percentage points compared to City X."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the proportion of people using public transportation "
            f"differs significantly between City X and City Y. The observed difference "
            f"of {proportion_difference*100:+.2f} percentage points is not statistically significant."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

