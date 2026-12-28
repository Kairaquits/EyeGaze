from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler



def train_model(X,y):
    lin_model = LinearRegression().fit(X, y)
    return lin_model

