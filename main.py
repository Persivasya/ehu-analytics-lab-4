import pandas as pd
from reportlab.lib.pagesizes import elevenSeventeen, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate
from delivery_time_test import perform_delivery_time_test
from teaching_method_test import perform_teaching_method_test
from diet_weight_test import perform_diet_weight_test
from game_score_test import perform_game_score_test
from battery_life_test import perform_battery_life_test
from school_scores_test import perform_school_scores_test
from shopping_preference_test import perform_shopping_preference_test
from transportation_test import perform_transportation_test
from baby_weight_anova_test import perform_baby_weight_anova_test
from risk_appetite_chi2_test import perform_risk_appetite_chi2_test

# Create PDF report
doc = SimpleDocTemplate("statistics_report.pdf", pagesize=elevenSeventeen)
styles = getSampleStyleSheet()
story = []

# Generate PDF report
perform_delivery_time_test(story)
perform_teaching_method_test(story)
perform_diet_weight_test(story)
perform_game_score_test(story)
perform_battery_life_test(story)
perform_school_scores_test(story)
perform_shopping_preference_test(story)
perform_transportation_test(story)
perform_baby_weight_anova_test(story)
perform_risk_appetite_chi2_test(story)

# Build PDF
doc.build(story)
print(f"PDF report generated: statistics_report.pdf")
