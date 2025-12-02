import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_shopping_preference_test(story):
    """
    Perform a one-sample z-test for proportions to check if the preference for 
    online shopping in the sample is significantly different from the claimed 60%.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data from scenario
    sample_size = 500
    number_prefer_online = 290
    claimed_proportion = 0.60  # 60%
    
    # Calculate sample proportion
    sample_proportion = number_prefer_online / sample_size
    
    # Calculate standard error for proportion
    # SE = sqrt(p₀(1-p₀)/n)
    standard_error = np.sqrt(claimed_proportion * (1 - claimed_proportion) / sample_size)
    
    # Calculate z-statistic
    # z = (p̂ - p₀) / SE
    z_statistic = (sample_proportion - claimed_proportion) / standard_error
    
    # Calculate p-value (two-tailed test)
    # For z-test, we use standard normal distribution
    p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
    
    # Calculate 95% confidence interval for proportion using z-distribution
    confidence_level = 0.95
    z_critical = stats.norm.ppf((1 + confidence_level) / 2)
    margin_of_error = z_critical * standard_error
    ci_lower = sample_proportion - margin_of_error
    ci_upper = sample_proportion + margin_of_error
    
    # Ensure confidence interval is within [0, 1]
    ci_lower = max(0, ci_lower)
    ci_upper = min(1, ci_upper)
    
    # Calculate number who prefer in-store
    number_prefer_instore = sample_size - number_prefer_online
    proportion_instore = number_prefer_instore / sample_size
    
    # Add heading
    add_heading(story, "One-Sample Z-Test for Proportions: Shopping Preference Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> A survey claims that 60% of adults prefer online shopping "
        "to in-store shopping. A sample of 500 adults was collected, and 290 of them "
        "prefer online shopping."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Value': [
            f"{sample_size}",
            f"{number_prefer_online}",
            f"{number_prefer_instore}",
            f"{claimed_proportion*100:.1f}%",
            f"{sample_proportion*100:.2f}%",
            f"{proportion_instore*100:.2f}%"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Prefer Online Shopping', 'Prefer In-Store Shopping',
               'Claimed Proportion (p₀)', 'Sample Proportion (p̂)', 'In-Store Proportion']
    )
    add_statistics_table(story, summary_df)
    
    # Add note about z-test for proportions
    note_text = (
        "<b>Note:</b> A z-test for proportions is appropriate here because the sample "
        "size is large (n=500 > 30) and the conditions for using the normal approximation "
        "are met: np₀ ≥ 10 and n(1-p₀) ≥ 10. The standard error is calculated using "
        "the claimed proportion p₀ under the null hypothesis."
    )
    story.append(Paragraph(note_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Check conditions
    condition1 = sample_size * claimed_proportion
    condition2 = sample_size * (1 - claimed_proportion)
    
    conditions_text = (
        f"<b>Conditions Check:</b><br/>"
        f"• np₀ = {sample_size} × {claimed_proportion} = {condition1:.1f} ≥ 10 ✓<br/>"
        f"• n(1-p₀) = {sample_size} × {1-claimed_proportion:.2f} = {condition2:.1f} ≥ 10 ✓<br/>"
        f"Both conditions are satisfied, so the normal approximation is valid."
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
            f"{sample_proportion*100:.2f}%",
            f"{standard_error:.4f}",
            f"{ci_lower*100:.2f}% - {ci_upper*100:.2f}%",
            f"{confidence_level*100:.0f}%",
            f"{z_critical:.4f}"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['z-statistic', 'p-value', 'Sample Proportion (p̂)', 
               'Standard Error', '95% Confidence Interval', 
               'Confidence Level', 'z-critical (α=0.05)']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    # Calculate difference from claimed proportion
    difference = sample_proportion - claimed_proportion
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): p = {claimed_proportion} (60% prefer online shopping)<br/>"
        f"• Alternative Hypothesis (H₁): p ≠ {claimed_proportion} (proportion differs from 60%)<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: Two-tailed one-sample z-test for proportions<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Sample proportion: {sample_proportion*100:.2f}% ({number_prefer_online} out of {sample_size})<br/>"
        f"• Claimed proportion: {claimed_proportion*100:.1f}%<br/>"
        f"• Difference: {difference*100:+.2f} percentage points<br/>"
        f"• z-statistic: {z_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval: [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%]<br/>"
        f"• z-critical value (α=0.05, two-tailed): ±{z_critical:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that the preference for online shopping in the sample "
            f"({sample_proportion*100:.2f}%) is significantly different from the claimed "
            f"{claimed_proportion*100:.0f}%. The sample shows a {'higher' if difference > 0 else 'lower'} "
            f"preference for online shopping than claimed."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the preference for online shopping differs "
            f"significantly from the claimed {claimed_proportion*100:.0f}%. The sample "
            f"proportion of {sample_proportion*100:.2f}% is consistent with the survey's claim."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

