import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_teaching_method_test(story):
    """
    Perform an independent two-sample t-test to check if there is a significant 
    difference in test scores between traditional and new teaching methods.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data
    traditional_scores = [78, 85, 88, 92, 76, 80, 84, 75, 83, 89]
    new_method_scores = [90, 88, 85, 93, 95, 87, 84, 91, 92, 90]
    
    # Convert to numpy arrays for calculations
    group1 = np.array(traditional_scores)
    group2 = np.array(new_method_scores)
    
    n1 = len(group1)
    n2 = len(group2)
    mean1 = np.mean(group1)
    mean2 = np.mean(group2)
    std1 = np.std(group1, ddof=1)  # ddof=1 for sample standard deviation
    std2 = np.std(group2, ddof=1)
    
    # Calculate pooled standard error (for equal variances assumption)
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
    pooled_se = pooled_std * np.sqrt(1/n1 + 1/n2)
    
    # Perform independent two-sample t-test
    # Using equal_var=True assumes equal variances (standard t-test)
    t_statistic, p_value = stats.ttest_ind(group1, group2, equal_var=True)
    
    # Also perform Welch's t-test (unequal variances) for comparison
    t_statistic_welch, p_value_welch = stats.ttest_ind(group1, group2, equal_var=False)
    
    # Calculate degrees of freedom
    df_pooled = n1 + n2 - 2  # For pooled t-test
    df_welch = (std1**2/n1 + std2**2/n2)**2 / ((std1**2/n1)**2/(n1-1) + (std2**2/n2)**2/(n2-1))  # Welch's df
    
    # Calculate mean difference
    mean_difference = mean2 - mean1
    
    # Calculate 95% confidence interval for mean difference (pooled)
    confidence_level = 0.95
    t_critical = stats.t.ppf((1 + confidence_level) / 2, df_pooled)
    margin_of_error = t_critical * pooled_se
    ci_lower = mean_difference - margin_of_error
    ci_upper = mean_difference + margin_of_error
    
    # Perform Levene's test to check for equal variances
    levene_stat, levene_p = stats.levene(group1, group2)
    
    # Add heading
    add_heading(story, "Two-Sample Independent T-Test: Teaching Method Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> Testing a new teaching method to see if it has a different "
        "effect on test scores compared to the traditional method. Test scores were "
        "collected from two independent groups of students: one taught using the "
        "traditional method and one taught with the new method."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame for both groups
    summary_data = {
        'Traditional Method': [
            f"{n1}",
            f"{mean1:.2f}",
            f"{std1:.2f}",
            f"{np.min(group1):.2f}",
            f"{np.max(group1):.2f}"
        ],
        'New Method': [
            f"{n2}",
            f"{mean2:.2f}",
            f"{std2:.2f}",
            f"{np.min(group2):.2f}",
            f"{np.max(group2):.2f}"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Mean (x̄)', 'Std Dev (s)', 'Minimum', 'Maximum']
    )
    add_statistics_table(story, summary_df)
    
    # Add variance test
    add_heading(story, "Variance Assumption Check")
    
    variance_test_data = {
        'Value': [
            f"{levene_stat:.4f}",
            f"{levene_p:.4f}",
            "Equal variances assumed" if levene_p > 0.05 else "Equal variances not assumed"
        ]
    }
    variance_test_df = pd.DataFrame(
        variance_test_data,
        index=['Levene\'s Test Statistic', 'Levene\'s p-value', 'Variance Assumption']
    )
    add_statistics_table(story, variance_test_df)
    
    # Add test results
    add_heading(story, "Test Results")
    
    # Create test results DataFrame
    test_results_data = {
        'Pooled t-test': [
            f"{t_statistic:.4f}",
            f"{df_pooled:.0f}",
            f"{p_value:.4f}",
            f"{mean_difference:.2f}",
            f"{ci_lower:.2f} - {ci_upper:.2f}",
            f"{confidence_level*100:.0f}%"
        ],
        'Welch\'s t-test': [
            f"{t_statistic_welch:.4f}",
            f"{df_welch:.2f}",
            f"{p_value_welch:.4f}",
            f"{mean_difference:.2f}",
            "-",
            f"{confidence_level*100:.0f}%"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['t-statistic', 'Degrees of Freedom (df)', 'p-value', 
               'Mean Difference (New - Traditional)', '95% CI for Difference', 'Confidence Level']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance (use pooled test result)
    alpha = 0.05
    is_significant = p_value < alpha
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ₁ = μ₂ (no difference between methods)<br/>"
        f"• Alternative Hypothesis (H₁): μ₁ ≠ μ₂ (methods differ)<br/>"
        f"• Significance Level (α): {alpha}<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Traditional method mean: {mean1:.2f}<br/>"
        f"• New method mean: {mean2:.2f}<br/>"
        f"• Mean difference (New - Traditional): {mean_difference:.2f}<br/>"
        f"• t-statistic: {t_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval for difference: [{ci_lower:.2f}, {ci_upper:.2f}]<br/>"
        f"• Levene's test p-value (variance equality): {levene_p:.4f}<br/><br/>"
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that there is a significant difference in test scores "
            f"between the traditional and new teaching methods. "
            f"The new method shows a {'higher' if mean_difference > 0 else 'lower'} "
            f"average score of {abs(mean_difference):.2f} points."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that there is a significant difference in test "
            f"scores between the traditional and new teaching methods."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

