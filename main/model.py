from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline



def train_model(X,y):

    #lin_model = LinearRegression().fit(X, y)

    ridge_model = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),StandardScaler(), Ridge(alpha = 1.0))
    ridge_model.fit(X,y)

    return ridge_model

