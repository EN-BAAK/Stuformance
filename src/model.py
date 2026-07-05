from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
def get_models():
    models = {
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    return models