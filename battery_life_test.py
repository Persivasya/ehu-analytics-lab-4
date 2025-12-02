import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_battery_life_test(story):
    """
    Perform a one-sample z-test to check if the actual mean battery life differs 
    from the claimed 10 hours.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data from scenario
    sample_size = 50
    sample_mean = 9.5  # hours
    sample_std = 1.2  # hours
    claimed_mean = 10  # hours
    
    # Calculate standard error (using sample std as estimate of population std for large sample)
    standard_error = sample_std / np.sqrt(sample_size)
    
    # Calculate z-statistic manually
    z_statistic = (sample_mean - claimed_mean) / standard_error
    
    # Calculate p-value (two-tailed test)
    # For z-test, we use standard normal distribution
    p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
    
    # Calculate 95% confidence interval using z-distribution
    confidence_level = 0.95
    z_critical = stats.norm.ppf((1 + confidence_level) / 2)
    margin_of_error = z_critical * standard_error
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error
    
    # Add heading
    add_heading(story, "One-Sample Z-Test: Battery Life Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> A smartphone company claims that their phone batteries "
        "last an average of 10 hours. To verify this, a sample of 50 phones was "
        "tested, and the sample had a mean battery life of 9.5 hours with a "
        "standard deviation of 1.2 hours."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Value': [
            f"{sample_size}",
            f"{claimed_mean} hours",
            f"{sample_mean} hours",
            f"{sample_std} hours",
            f"{standard_error:.4f} hours"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Claimed Mean (μ₀)', 'Sample Mean (x̄)', 
               'Sample Std Dev (s)', 'Standard Error (SE)']
    )
    add_statistics_table(story, summary_df)
    
    # Add note about z-test vs t-test
    note_text = (
        "<b>Note:</b> A z-test is appropriate here because the sample size (n=50) "
        "is large (n > 30), allowing us to use the sample standard deviation as "
        "an estimate of the population standard deviation and apply the Central "
        "Limit Theorem."
    )
    story.append(Paragraph(note_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add test results
    add_heading(story, "Test Results")
    
    # Create test results DataFrame
    test_results_data = {
        'Value': [
            f"{z_statistic:.4f}",
            f"{p_value:.4f}",
            f"{ci_lower:.2f} - {ci_upper:.2f}",
            f"{confidence_level*100:.0f}%",
            f"{z_critical:.4f}"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['z-statistic', 'p-value', '95% Confidence Interval', 
               'Confidence Level', 'z-critical (α=0.05)']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    # Calculate difference from claimed mean
    difference = sample_mean - claimed_mean
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ = {claimed_mean} hours<br/>"
        f"• Alternative Hypothesis (H₁): μ ≠ {claimed_mean} hours<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: Two-tailed z-test<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Sample mean: {sample_mean} hours<br/>"
        f"• Claimed mean: {claimed_mean} hours<br/>"
        f"• Difference: {difference:+.2f} hours<br/>"
        f"• z-statistic: {z_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval: [{ci_lower:.2f}, {ci_upper:.2f}] hours<br/>"
        f"• z-critical value (α=0.05, two-tailed): ±{z_critical:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that the actual mean battery life differs significantly "
            f"from the claimed {claimed_mean} hours. The sample mean of {sample_mean} hours "
            f"is {'higher' if difference > 0 else 'lower'} than the claimed value, "
            f"indicating that the company's claim may not be accurate."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the actual mean battery life differs "
            f"significantly from the claimed {claimed_mean} hours. The sample data "
            f"does not provide enough evidence to dispute the company's claim."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))


