import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
X = np.array([[25], [30], [35], [40], [45],[50],
              [55], [60], [65], [70], [75], [80]]) # размер квартиры (м^2)

y = np.array([2.8, 3.1, 3.9, 4.2, 4.8, 5.0,
              5.7, 6.4, 6.7, 7.3, 7.6, 8.4]) # стоимость квартиры (млн)

X_train, X_test, y_train, y_test = train_test_split(X,y, train_size = 0.8, random_state=42)
model= LinearRegression()
model.fit(X_train, y_train)

y_pred=model.predict(X_test)
print(mean_squared_error(y_test, y_pred))

plt.scatter(X, y)
plt.axline((X_test[1][0], y_pred[1]), slope=model.coef_[0])
plt.xlabel("размер квартиры")
plt.ylabel("стоимость квартиры")
plt.show()