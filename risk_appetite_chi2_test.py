import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from pdf_functions import add_heading, add_text, add_statistics_table


def perform_risk_appetite_chi2_test(story):
    """
    Perform a chi-squared test for independence to check if risk appetite 
    is independent of gender.
    
    Parameters:
    -----------
    story : list
        The PDF story list to which results will be added
    """
    # Read data from CSV file
    df = pd.read_csv('chi-squared-test.csv', index_col=0)
    
    # Extract observed frequencies (excluding totals)
    observed = df.loc[['Female', 'Male'], ['Very Low', 'Low', 'Medium', 'High', 'Very High']].values
    
    # Perform chi-squared test for independence
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(observed)
    
    # Calculate critical value
    alpha = 0.01
    chi2_critical = stats.chi2.ppf(1 - alpha, dof)
    
    # Create DataFrames for display
    observed_df = df.loc[['Female', 'Male'], ['Very Low', 'Low', 'Medium', 'High', 'Very High']].copy()
    expected_df = pd.DataFrame(expected, 
                              index=['Female', 'Male'],
                              columns=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    
    # Calculate residuals (observed - expected) and standardized residuals
    residuals = observed - expected
    standardized_residuals = residuals / np.sqrt(expected)
    
    # Calculate contribution to chi-squared for each cell
    contributions = (observed - expected)**2 / expected
    
    # Determine significance
    is_significant = p_value < alpha
    
    # Add heading
    add_heading(story, "Chi-Squared Test for Independence: Gender and Risk Appetite")
    
    # Add scenario description
    scenario_text = (
        "<b>Scenario:</b> An analyst of a financial investment company is curious about "
        "the relationship between gender and risk appetite. A random sample of 660 customers "
        "was taken from the database. The customers were classified according to their gender "
        "and their risk appetite."
    )
    story.append(Paragraph(scenario_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add observed frequencies table
    add_heading(story, "Observed Frequencies")
    
    # Convert observed DataFrame to table format
    observed_table_data = [['Gender'] + list(observed_df.columns)]
    for idx in observed_df.index:
        row = [idx] + [str(int(val)) for val in observed_df.loc[idx]]
        observed_table_data.append(row)
    
    observed_table = Table(observed_table_data)
    observed_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
    ]))
    story.append(observed_table)
    story.append(Spacer(1, 0.15*inch))
    
    # Add expected frequencies table
    add_heading(story, "Expected Frequencies")
    
    # Convert expected DataFrame to table format
    expected_table_data = [['Gender'] + list(expected_df.columns)]
    for idx in expected_df.index:
        row = [idx] + [f"{val:.2f}" for val in expected_df.loc[idx]]
        expected_table_data.append(row)
    
    expected_table = Table(expected_table_data)
    expected_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
    ]))
    story.append(expected_table)
    story.append(Spacer(1, 0.15*inch))
    
    # Add test results
    add_heading(story, "Test Results")
    
    # Calculate row and column totals for context
    row_totals = observed.sum(axis=1)
    col_totals = observed.sum(axis=0)
    grand_total = observed.sum()
    
    test_results_data = {
        'Value': [
            f"{chi2_stat:.4f}",
            f"{dof}",
            f"{p_value:.4f}",
            f"{chi2_critical:.4f}",
            f"{alpha}"
        ]
    }
    test_results_df = pd.DataFrame(
        test_results_data,
        index=['Chi-squared statistic (χ²)', 'Degrees of Freedom (df)', 
               'p-value', 'Critical Value (χ²_critical)', 'Significance Level (α)']
    )
    add_statistics_table(story, test_results_df)
    
    # Add interpretation
    add_heading(story, "Interpretation")
    
    interpretation_text = (
        f"<b>Hypothesis Test:</b><br/>"
        f"• Null Hypothesis (H₀): Risk appetite and gender are independent<br/>"
        f"• Alternative Hypothesis (H₁): Risk appetite and gender are dependent (not independent)<br/>"
        f"• Significance Level (α): {alpha}<br/>"
        f"• Test Type: Chi-squared test for independence<br/><br/>"
        f"<b>Results:</b><br/>"
        f"• Chi-squared statistic: {chi2_stat:.4f}<br/>"
        f"• Degrees of freedom: {dof}<br/>"
        f"• p-value: {p_value:.4f}<br/>"
        f"• Critical value (χ²_{alpha}): {chi2_critical:.4f}<br/>"
        f"• Total sample size: {int(grand_total)}<br/><br/>"
    )
    
    # Add note about expected frequencies
    expected_note = (
        f"<b>Note on Expected Frequencies:</b><br/>"
        f"Expected frequencies are calculated under the assumption of independence: "
        f"E = (row total × column total) / grand total. All expected frequencies should be ≥ 5 "
        f"for the chi-squared test to be valid. Minimum expected frequency: {expected.min():.2f}."
    )
    
    if is_significant:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) < α ({alpha}), "
            f"we <b>reject the null hypothesis</b>. There is sufficient evidence "
            f"to conclude that risk appetite and gender are <b>not independent</b>. "
            f"There is a significant association between gender and risk appetite "
            f"among the customers in this company."
        )
    else:
        conclusion = (
            f"<b>Conclusion:</b> Since p-value ({p_value:.4f}) ≥ α ({alpha}), "
            f"we <b>fail to reject the null hypothesis</b>. There is insufficient "
            f"evidence to conclude that risk appetite and gender are dependent. "
            f"The data suggests that risk appetite may be independent of gender "
            f"among the customers in this company."
        )
    
    story.append(Paragraph(interpretation_text, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(expected_note, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(conclusion, getSampleStyleSheet()['Normal']))
    story.append(Spacer(1, 0.15*inch))
    
    # Add contribution to chi-squared table if significant
    if is_significant:
        add_heading(story, "Cell Contributions to Chi-Squared")
        
        contributions_note = (
            "<b>Note:</b> This table shows the contribution of each cell to the overall "
            "chi-squared statistic. Larger values indicate cells where observed and "
            "expected frequencies differ more substantially."
        )
        story.append(Paragraph(contributions_note, getSampleStyleSheet()['Normal']))
        story.append(Spacer(1, 0.1*inch))
        
        # Convert contributions to table format
        contributions_table_data = [['Gender'] + list(expected_df.columns)]
        for i, idx in enumerate(expected_df.index):
            row = [idx] + [f"{val:.2f}" for val in contributions[i]]
            contributions_table_data.append(row)
        
        contributions_table = Table(contributions_table_data)
        contributions_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
        ]))
        story.append(contributions_table)
        story.append(Spacer(1, 0.2*inch))
    else:
        story.append(Spacer(1, 0.2*inch))

