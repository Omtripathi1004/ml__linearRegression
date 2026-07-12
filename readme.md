# Student Performance Predictor (My Machine Learning Project)

Hey! This is my project where I built a machine learning model to predict a student's final **Exam Score**. I used Python and scikit-learn to do this.

---

## What I wanted to achieve (Objectives)

1. **Predict the Exam Score:** Teach a Linear Regression model how to guess what score a student will get.

2. **Clean up the messy dataset:** Remove missing values, drop duplicate rows, and filter out outlier data so the model doesn't get confused.

3. **See if it actually works:** Check the error metrics (MAE, MSE) and the $R^2$ score to see how good the predictions are.

4. **Make plots:** Draw charts to show what the model predicted vs. the actual scores.

---

## How the code works (Step-by-Step)

Here's the workflow of what my script does:

1. **Load the data:** Reads the student performance data from the `student_performance.csv` file.

2. **Clean up nulls:** Converts the `StudyHours` column into numbers. If there are any text errors (like letters instead of numbers), it turns them into empty spaces (`NaN`) and drops those rows.

3. **Filter outliers:** Keeps only the rows where students studied at least 18 hours and got an exam score of 39 or more.

4. **Remove duplicates:** Deletes any identical repeating rows so the model doesn't cheat by memorizing the exact same student twice.

5. **Split the data:** Separates the data into 80% for training (teaching the model) and 20% for testing (checking how well it learned).

6. **Train the model:** Fits a `LinearRegression` model to the training data.

7. **Predict and score:** Predicts scores for the test set and prints the $R^2$ score, then shows a scatter plot of predicted vs. actual scores.

---

## Cool things I learned (My Insights)

* **Linear Regression has limits:** Predicting `ExamScore` using only `StudyHours` gives an $R^2 \approx 0$ due to very low correlation ($0.004$). Linear models need actual linear relationships to make good predictions.

* **The "FinalGrade" proxy:** Including `FinalGrade` as a feature gives a strong linear relationship with `ExamScore`, boosting the $R^2$ score to **0.9404** (94% accuracy).

* **Data cleaning is key:** Dropping empty/invalid rows (`NaN`) prevents scikit-learn from crashing, and removing duplicates keeps our evaluation results honest.
