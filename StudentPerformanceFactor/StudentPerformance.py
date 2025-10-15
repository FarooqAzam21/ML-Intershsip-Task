import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
df = pd.read_csv(r'C:\Users\Farooq\Desktop\New folder (4)\InternshipTask\StudentPerformanceFactor\StudentPerformanceFactors.csv')
print(df.head())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.nunique())
numeric_cols=['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores', 'Exam_Score']
for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)
categorical_cols = ['Teacher_Quality', 'Parental_Education_Level', 'Distance_from_Home']
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0] , inplace=True)
df.drop_duplicates(inplace=True)
print("Missing values after cleaning: " ,df.isnull().sum())
print("Shape after cleaning: " , df.shape)
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['Hours_Studied'] , y = df['Exam_Score'])
plt.title("Hours Studied VS Exam Scores")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Scores")
plt.show()
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['Attendance'] , y = df['Exam_Score'])
plt.title("Attendance VS Exam Scores")
plt.xlabel("Attendance")
plt.ylabel("Exam Scores")
plt.show()
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['Previous_Scores'] , y = df['Exam_Score'])
plt.title("Previous Score VS Current Scores")
plt.xlabel("Previous Scores")
plt.ylabel("Exam Scores")
plt.show()
x = df.drop("Exam_Score" , axis=1)
y = df['Exam_Score']
x = pd.get_dummies(x , drop_first = True)
x_train ,x_test , y_train , y_test = train_test_split(
    x , y ,test_size = 0.2 , random_state = 42
) 
model = LinearRegression()
model.fit(x_train , y_train)
y_pred = model.predict(x_test)
print("Mean Square Error" , mean_squared_error(y_test , y_pred))
print("R2 Score" , r2_score(y_test , y_pred))
plt.figure(figsize=(8,5))
plt.scatter(y_test , y_pred , alpha = 0.6 ,color='blue')
plt.plot([y_test.min() , y_test.max()] , [y_test.min() , y_test.max()] , 'r--')
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Actual Exam Score vs Predicted Exam Score")
plt.show()