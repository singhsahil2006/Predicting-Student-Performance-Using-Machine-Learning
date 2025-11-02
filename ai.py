import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

data = pd.read_csv('C:\\Users\\Sahil Singh\\Downloads\\archive\\training_data_student_perf.csv')
x=data[['Hours Studied']]
y=data['Previous Scores']
model=LogisticRegression()
model.fit(x,y)
predicted_scores=model.predict(x)

mae=mean_absolute_error(y,predicted_scores)
mse=mean_squared_error(y,predicted_scores)
rmse=mse**0.5
r2=r2_score(y,predicted_scores)

print(f'Mean Absolute Error:' , round(mae, 2))
print(f'Mean Squared Error:' , round(mse, 2))
print(f'Root Mean Squared Error:' , round(rmse, 2))
print(f'R^2 Score:' , round(r2, 2))

plt.figure(figsize=(10,6))
plt.hist(y, bins=20, alpha=0.5, label='Actual Scores')
plt.title('Distribution of Actual Scores')
plt.xlabel('Scores')
plt.ylabel('Number of Students')
plt.grid(True)
plt.show()