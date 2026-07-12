import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv('student_performance.csv')

print(df.head())
print(df.describe())
print(df.info())
print(df.isnull().sum())

df['StudyHours'] = pd.to_numeric(df['StudyHours'], errors='coerce')
df = df.dropna()
df = df[(df['StudyHours'] >= 18) & (df['ExamScore'] >= 39)]
df = df.drop_duplicates()

X = df.drop(columns=['ExamScore'])
y = df['ExamScore']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Absolute Error: {round(mae, 2)}')
print(f'Mean Squared Error: {round(mse, 2)}')
print(f'R-squared: {round(r2, 4)}')

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.7)
plt.xlabel('Actual Exam Scores')
plt.ylabel('Predicted Exam Scores')
plt.title('Actual vs Predicted Exam Scores')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.hist(df['ExamScore'], bins=30, color='blue', alpha=0.7, edgecolor='black')
plt.xlabel('Actual Exam Scores')
plt.ylabel('Number of students')
plt.title('Distribution of Actual Exam Scores')
plt.grid(True)
plt.show()
