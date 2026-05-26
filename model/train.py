from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle


def train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    k,
    metric,
    weights
):
    model = KNeighborsRegressor(
        n_neighbors=k,
        metric=metric,
        weights=weights
    )

    model.fit(X_train, y_train)

    with open("model/knn_model.pkl", "wb") as f:
        pickle.dump(model, f)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, y_pred, mse, r2