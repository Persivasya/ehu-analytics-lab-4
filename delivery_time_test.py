import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_delivery_time_test(story):
    """
    Perform a one-sample t-test to check if average delivery time differs 
    significantly from the claimed 30 minutes.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data
    delivery_times = [32, 28, 30, 29, 31, 35, 33, 27, 29, 28, 30, 34, 31, 29, 30]
    claimed_mean = 30
    
    # Convert to numpy array for calculations
    data = np.array(delivery_times)
    n = len(data)
    sample_mean = np.mean(data)
    sample_std = np.std(data, ddof=1)  # ddof=1 for sample standard deviation
    standard_error = sample_std / np.sqrt(n)
    
    # Perform one-sample t-test
    t_statistic, p_value = stats.ttest_1samp(data, claimed_mean)
    
    # Calculate degrees of freedom
    df = n - 1
    
    # Calculate 95% confidence interval
    confidence_level = 0.95
    t_critical = stats.t.ppf((1 + confidence_level) / 2, df)
    margin_of_error = t_critical * standard_error
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error
    
    # Add heading
    add_heading(story, "One-Sample T-Test: Delivery Time Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> A company claims that the average time it takes for "
        "their delivery service to reach a customer is 30 minutes. "
        "A sample of 15 delivery times was collected to test if this claim holds."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Value': [
            f"{n}",
            f"{claimed_mean} minutes",
            f"{sample_mean:.2f} minutes",
            f"{sample_std:.2f} minutes",
            f"{standard_error:.2f} minutes"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Claimed Mean (μ₀)', 'Sample Mean (x̄)', 
               'Sample Std Dev (s)', 'Standard Error (SE)']
    )
    add_statistics_table(story, summary_df)
    
    # Add test results
    add_heading(story, "Test Results")
    
    # Create test results DataFrame
    test_results_data = {
        'Value': [
            f"{t_statistic:.4f}",
            f"{df}",
            f"{p_value:.4f}",
            f"{ci_lower:.2f} - {ci_upper:.2f}",
            f"{confidence_level*100:.0f}%"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['t-statistic', 'Degrees of Freedom (df)', 'p-value', 
               '95% Confidence Interval', 'Confidence Level']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ = {claimed_mean} minutes<br/>"
        f"• Alternative Hypothesis (H₁): μ ≠ {claimed_mean} minutes<br/>"
        f"• Significance Level (α): {alpha}<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Sample mean: {sample_mean:.2f} minutes<br/>"
        f"• t-statistic: {t_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval: [{ci_lower:.2f}, {ci_upper:.2f}] minutes<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that the average delivery time differs significantly "
            f"from the claimed {claimed_mean} minutes."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the average delivery time differs "
            f"significantly from the claimed {claimed_mean} minutes."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

