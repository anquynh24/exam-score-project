# Predicting Student Exam Outcomes

Binary classification project comparing logistic regression and a decision tree to predict pass/fail outcomes from behavioural and background factors.

**Data:** 6,607 records, 20 variables (public dataset)  
**Tools:** Python — pandas, scikit-learn, matplotlib, seaborn

## Approach
- Imputed missing values (mode for categorical, median for numeric)
- Created a binary target from exam score
- Checked correlations and multicollinearity
- Compared distributions across pass/fail groups
- Trained logistic regression and a depth-limited decision tree
- Evaluated with confusion matrix, precision/recall, ROC-AUC

## Key findings
- Attendance and hours studied were the dominant predictors
- Logistic regression performed better; the decision tree was more interpretable
- Model choice depends on whether accuracy or explainability matters more for the use case

## Files
- `results_summary.pdf` — full results and figures
- `exam_project.py` — analysis code

## Notes
The dataset is publicly available and appears to be partly synthetic, which likely explains the unusually strong model performance. 
Findings should be read as a modelling exercise rather than substantive claims about student outcomes.
