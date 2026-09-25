# Viva Questions — Credit Card Fraud Detection

1. What is the objective?
   - Identify whether a credit-card transaction is legitimate or potentially fraudulent.

2. What is the target variable?
   - `Class`: 0 = legitimate, 1 = fraud.

3. Why is this an imbalanced classification problem?
   - Only 492 of 284,807 transactions are fraud.

4. Why not use accuracy alone?
   - With a rare fraud class, a model can get very high accuracy while still missing many frauds.

5. What are V1–V28?
   - Anonymized PCA-transformed numerical features.

6. Why standardization?
   - It puts numeric features on comparable scales and is especially useful for scale-sensitive models.

7. Why stratified train/test split?
   - It preserves the rare fraud proportion in both splits.

8. Why Decision Tree?
   - It is easy to explain, fast to train on this dataset, and captures non-linear decision rules.

9. What is ROC-AUC?
   - A ranking metric measuring how well the model separates positive and negative classes across thresholds.

10. What is Average Precision?
   - A summary of the precision-recall curve and useful for rare positive classes.

11. What is the decision threshold?
   - The probability cutoff used to flag a transaction as suspicious. The demo uses 0.153846.

12. What are false positives and false negatives?
   - False positive: legitimate transaction flagged as fraud.
   - False negative: fraudulent transaction missed by the system.

13. What are the limitations?
   - Features are anonymized, the dataset covers only a limited period, and real fraud systems face concept drift and operational constraints.

14. What can be future work?
   - Real-time API, alerting, explainable AI, cost-sensitive learning, better validation, ensemble models, drift monitoring and secure deployment.

15. Is this production-ready?
   - No. It is an academic prototype.
