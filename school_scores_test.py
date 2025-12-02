import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_school_scores_test(story):
    """
    Perform a two-sample z-test to determine if there is a significant difference 
    in the average exam scores between School A and School B.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data from scenario
    # School A
    n1 = 80
    mean1 = 75
    std1 = 10
    
    # School B
    n2 = 100
    mean2 = 78
    std2 = 8
    
    # Calculate mean difference
    mean_difference = mean2 - mean1
    
    # Calculate standard error for two-sample z-test
    # SE = sqrt(σ1²/n1 + σ2²/n2)
    standard_error = np.sqrt((std1**2 / n1) + (std2**2 / n2))
    
    # Calculate z-statistic
    # z = (x̄1 - x̄2) / SE
    z_statistic = mean_difference / standard_error
    
    # Calculate p-value (two-tailed test)
    # For z-test, we use standard normal distribution
    p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
    
    # Calculate 95% confidence interval for mean difference using z-distribution
    confidence_level = 0.95
    z_critical = stats.norm.ppf((1 + confidence_level) / 2)
    margin_of_error = z_critical * standard_error
    ci_lower = mean_difference - margin_of_error
    ci_upper = mean_difference + margin_of_error
    
    # Add heading
    add_heading(story, "Two-Sample Z-Test: School Exam Scores Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> A researcher wants to know if the average exam score for "
        "students at School A is different from the average score at School B. "
        "Data was collected from two large samples: School A (n=80, mean=75, std=10) "
        "and School B (n=100, mean=78, std=8)."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'School A': [
            f"{n1}",
            f"{mean1}",
            f"{std1}",
            f"{std1/np.sqrt(n1):.4f}"
        ],
        'School B': [
            f"{n2}",
            f"{mean2}",
            f"{std2}",
            f"{std2/np.sqrt(n2):.4f}"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Mean Score (x̄)', 'Std Dev (σ)', 'Standard Error']
    )
    add_statistics_table(story, summary_df)
    
    # Add note about z-test vs t-test
    note_text = (
        "<b>Note:</b> A z-test is appropriate here because both sample sizes are large "
        "(n₁=80 > 30 and n₂=100 > 30), allowing us to use the sample standard deviations "
        "as estimates of the population standard deviations and apply the Central Limit Theorem."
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
            f"{mean_difference:+.2f}",
            f"{standard_error:.4f}",
            f"{ci_lower:.2f} - {ci_upper:.2f}",
            f"{confidence_level*100:.0f}%",
            f"{z_critical:.4f}"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['z-statistic', 'p-value', 'Mean Difference (School B - School A)', 
               'Standard Error', '95% Confidence Interval', 
               'Confidence Level', 'z-critical (α=0.05)']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ₁ = μ₂ (no difference between schools)<br/>"
        f"• Alternative Hypothesis (H₁): μ₁ ≠ μ₂ (schools differ)<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: Two-tailed two-sample z-test<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• School A mean: {mean1}<br/>"
        f"• School B mean: {mean2}<br/>"
        f"• Mean difference (School B - School A): {mean_difference:+.2f}<br/>"
        f"• z-statistic: {z_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval for difference: [{ci_lower:.2f}, {ci_upper:.2f}]<br/>"
        f"• z-critical value (α=0.05, two-tailed): ±{z_critical:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that there is a significant difference in the average exam "
            f"scores between School A and School B. School B has a {'higher' if mean_difference > 0 else 'lower'} "
            f"average score of {abs(mean_difference):.2f} points compared to School A."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that there is a significant difference in the "
            f"average exam scores between School A and School B. The observed "
            f"difference of {mean_difference:+.2f} points is not statistically significant."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

