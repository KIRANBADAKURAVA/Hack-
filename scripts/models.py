from sklearn.base import BaseEstimator, RegressorMixin

class HurdleRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, classifier, regressor):
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        # Stage 1: Classifier (Spend vs No Spend)
        y_binary = (y > 0).astype(int)
        self.classifier.fit(X, y_binary)
        
        # Stage 2: Regressor (Only on positive spend)
        X_pos = X[y > 0]
        y_pos = y[y > 0]
        self.regressor.fit(X_pos, y_pos)
        return self

    def predict(self, X):
        # Probability of spending * Predicted amount
        probs = self.classifier.predict_proba(X)[:, 1]
        amounts = self.regressor.predict(X)
        return probs * amounts
