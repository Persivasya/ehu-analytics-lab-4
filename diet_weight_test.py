import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_diet_weight_test(story):
    """
    Perform a paired t-test to check if there is a significant difference 
    in weights before and after following a diet.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Data
    weights_before = [70, 82, 85, 90, 88, 76, 95, 78, 84, 72, 80, 86]
    weights_after = [68, 80, 83, 85, 86, 74, 90, 76, 82, 70, 78, 85]
    
    # Convert to numpy arrays for calculations
    before = np.array(weights_before)
    after = np.array(weights_after)
    
    # Calculate differences (after - before)
    differences = after - before
    
    n = len(before)
    mean_before = np.mean(before)
    mean_after = np.mean(after)
    mean_difference = np.mean(differences)
    
    std_before = np.std(before, ddof=1)  # ddof=1 for sample standard deviation
    std_after = np.std(after, ddof=1)
    std_difference = np.std(differences, ddof=1)
    
    # Standard error of the mean difference
    se_difference = std_difference / np.sqrt(n)
    
    # Perform paired t-test
    t_statistic, p_value = stats.ttest_rel(after, before)
    
    # Calculate degrees of freedom
    df = n - 1
    
    # Calculate 95% confidence interval for mean difference
    confidence_level = 0.95
    t_critical = stats.t.ppf((1 + confidence_level) / 2, df)
    margin_of_error = t_critical * se_difference
    ci_lower = mean_difference - margin_of_error
    ci_upper = mean_difference + margin_of_error
    
    # Add heading
    add_heading(story, "Paired T-Test: Diet Weight Loss Analysis")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> Determining if a specific diet has an effect on weight loss. "
        "The weights of 12 participants were measured before and after following the "
        "diet for a month."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add data summary
    add_heading(story, "Data Summary")
    
    # Create summary statistics DataFrame
    summary_data = {
        'Before Diet': [
            f"{n}",
            f"{mean_before:.2f}",
            f"{std_before:.2f}",
            f"{np.min(before):.2f}",
            f"{np.max(before):.2f}"
        ],
        'After Diet': [
            f"{n}",
            f"{mean_after:.2f}",
            f"{std_after:.2f}",
            f"{np.min(after):.2f}",
            f"{np.max(after):.2f}"
        ],
        'Difference (After - Before)': [
            f"{n}",
            f"{mean_difference:.2f}",
            f"{std_difference:.2f}",
            f"{np.min(differences):.2f}",
            f"{np.max(differences):.2f}"
        ]
    }
    summary_df = pd.DataFrame(
        summary_data,
        index=['Sample Size (n)', 'Mean', 'Std Dev (s)', 'Minimum', 'Maximum']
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
            f"{mean_difference:.2f}",
            f"{std_difference:.2f}",
            f"{se_difference:.2f}",
            f"{ci_lower:.2f} - {ci_upper:.2f}",
            f"{confidence_level*100:.0f}%"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['t-statistic', 'Degrees of Freedom (df)', 'p-value', 
               'Mean Difference', 'Std Dev of Differences', 'Standard Error',
               '95% Confidence Interval', 'Confidence Level']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    # Determine significance
    alpha = 0.05
    is_significant = p_value < alpha
    
    # Calculate percentage change
    percent_change = (mean_difference / mean_before) * 100
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): μ<sub>d</sub> = 0 (no difference in weights)<br/>"
        f"• Alternative Hypothesis (H₁): μ<sub>d</sub> ≠ 0 (diet affects weight)<br/>"
        f"• Significance Level (α): {alpha}<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Mean weight before: {mean_before:.2f} kg<br/>"
        f"• Mean weight after: {mean_after:.2f} kg<br/>"
        f"• Mean difference (After - Before): {mean_difference:.2f} kg<br/>"
        f"• Percentage change: {abs(percent_change):.2f}% {'decrease' if mean_difference < 0 else 'increase'}<br/>"
        f"• t-statistic: {t_statistic:.4f}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• 95% Confidence Interval for difference: [{ci_lower:.2f}, {ci_upper:.2f}] kg<br/><br/>"
    )
    
    if is_significant:
        if mean_difference < 0:
            conclusion = (
                f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
                f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
                f"to conclude that the diet has a significant effect on weight loss. "
                f"Participants lost an average of {abs(mean_difference):.2f} kg "
                f"({abs(percent_change):.2f}% reduction) after following the diet."
            )
        else:
            conclusion = (
                f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
                f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
                f"to conclude that the diet has a significant effect on weight. "
                f"Participants gained an average of {mean_difference:.2f} kg "
                f"({percent_change:.2f}% increase) after following the diet."
            )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that the diet has a significant effect on weight. "
            f"The observed difference of {mean_difference:.2f} kg is not statistically significant."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.2*inch))

