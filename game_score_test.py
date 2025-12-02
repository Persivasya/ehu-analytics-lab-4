import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_game_score_test(story):
    """
    Perform a one-sample t-test to check if the mean game score differs 
    significantly from 500. Generates a sample of 30 scores from a normal distribution.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate sample of 30 scores from normal distribution
    # Using mean=500 and std=50 to generate realistic game scores around 500
    sample_size = 30
    population_mean = 500
    population_std = 50
    
    scores = np.random.normal(loc=population_mean, scale=population_std, size=sample_size)
    # Round to integers since scores are typically whole numbers
    scores = np.round(scores).astype(int)
    
    # Target mean to test against
    target_mean = 500
    
    # Convert to numpy array for calculations
    data = np.array(scores)
    n = len(data)
    sample_mean = np.mean(data)
    sample_std = np.std(data, ddof=1)  # ddof=1 for sample standard deviation
    standard_error = sample_std / np.sqrt(n)
    
    # Perform one-sample t-test
    t_statistic, p_value = stats.ttest_1samp(data, target_mean)
    
    # Calculate degrees of freedom
    df = n - 1
    
    # Calculate 95% confidence interval
    confidence_level = 0.95
    t_critical = stats.t.ppf((1 + confidence_level) / 2, df)
    margin_of_error = t_critical * standard_error
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error
    
    # Perform Shapiro-Wilk test for normality (since we're testing with normally distributed data)
    shapiro_stat, shapiro_p = stats.shapiro(data)
    
    # Add heading
    add_heading(story, "One-Sample T-Test: Game Score Analysis (Normally Distributed Data)")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> Running an online game and ensuring players' average score "
        "is close to 500. A sample of 30 scores was generated from a normal distribution "
        "to test if the sample mean differs from 500."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Value': [
            f"{n}",
            f"{target_mean}",
            f"{sample_mean:.2f}",
            f"{sample_std:.2f}",
            f"{standard_error:.2f}",
            f"{np.min(data):.0f}",
            f"{np.max(data):.0f}",
            f"{np.median(data):.2f}"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Target Mean (μ₀)', 'Sample Mean (x̄)', 
               'Sample Std Dev (s)', 'Standard Error (SE)', 'Minimum', 
               'Maximum', 'Median']
    )
    add_statistics_table(story, summary_df)
    
    # Add normality test
    add_heading(story, "Normality Test")
    
    normality_data = {
        'Value': [
            f"{shapiro_stat:.4f}",
            f"{shapiro_p:.4f}",
            "Data appears normal" if shapiro_p > 0.05 else "Data may not be normal"
        ]
    }
    normality_df = pd.DataFrame(
        normality_data,
        index=['Shapiro-Wilk Statistic', 'p-value', 'Interpretation']
    )
    add_statistics_table(story, normality_df)
    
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
    
    # Calculate difference from target
    difference = sample_mean - target_mean
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ = {target_mean}<br/>"
        f"• Alternative Hypothesis (H₁): μ ≠ {target_mean}<br/>"
        f"• Significance Level (α): {alpha}<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Sample mean: {sample_mean:.2f}<br/>"
        f"• Target mean: {target_mean}<br/>"
        f"• Difference: {difference:+.2f}<br/>"
        f"• t-statistic: {t_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval: [{ci_lower:.2f}, {ci_upper:.2f}]<br/>"
        f"• Shapiro-Wilk normality test p-value: {shapiro_p:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that the average game score differs significantly "
            f"from {target_mean}. The sample mean of {sample_mean:.2f} is "
            f"{'higher' if difference > 0 else 'lower'} than the target value."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the average game score differs significantly "
            f"from {target_mean}. The sample mean of {sample_mean:.2f} is not "
            f"significantly different from the target value."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

