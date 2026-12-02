"""Train-only preprocessing and small, explicit model search spaces."""
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .features import CATEGORICAL

SEED = 42
SEARCH = {
    'logistic': [dict(C=c, class_weight=w) for c in (0.1, 1., 10.) for w in (None, 'balanced')],
    'forest': [dict(max_depth=d, min_samples_leaf=l, max_features=f, class_weight=w)
               for d, l, f in [(12, 10, 'sqrt'), (20, 5, 0.7), (None, 20, 0.7)]
               for w in (None, 'balanced_subsample')],
    'lightgbm': [dict(learning_rate=r, num_leaves=n, min_child_samples=l,
                      reg_lambda=reg, reg_alpha=0.1, class_weight=w)
                 for r, n, l, reg in [(.05, 15, 40, 2.), (.05, 31, 80, 5.), (.1, 31, 40, 2.)]
                 for w in (None, 'balanced')],
}


class Model:
    """Serializable estimator with its training vocabulary and preprocessing."""
    def __init__(self, family, columns, params=None, threads=4):
        self.family, self.columns = family, list(columns)
        self.params, self.threads = params or {}, threads

    def fit(self, train, labels, validation=None, validation_labels=None, rounds=None):
        x = train[self.columns]
        self.categorical = [c for c in self.columns if c in CATEGORICAL]
        self.numeric = [c for c in self.columns if c not in CATEGORICAL]
        if self.family == 'lightgbm':
            self.categories = {c: sorted(x[c].dropna().unique().tolist()) for c in self.categorical}
            self.estimator = LGBMClassifier(
                n_estimators=rounds or 600, random_state=SEED, n_jobs=self.threads,
                verbosity=-1, deterministic=True, force_col_wise=True,
                subsample=1., colsample_bytree=1., **self.params)
            kwargs = {}
            if rounds is None and validation is not None:
                kwargs = dict(eval_set=[(self.transform(validation), validation_labels)],
                              eval_metric='average_precision', callbacks=[early_stopping(40, first_metric_only=True, verbose=False), log_evaluation(0)])
                self.estimator.set_params(metric='average_precision')
            self.estimator.fit(self.transform(train), labels, categorical_feature=self.categorical, **kwargs)
        else:
            numeric = [('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
            if self.family == 'logistic':
                numeric.append(('scale', StandardScaler()))
            self.preprocessor = ColumnTransformer([
                ('numeric', Pipeline(numeric), self.numeric),
                ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), self.categorical),
            ], sparse_threshold=1.)
            transformed = self.preprocessor.fit_transform(x)
            if self.family == 'logistic':
                self.estimator = LogisticRegression(solver='lbfgs', max_iter=1500, tol=1e-5, random_state=SEED, **self.params)
            elif self.family == 'forest':
                self.estimator = RandomForestClassifier(n_estimators=120, n_jobs=self.threads, random_state=SEED, **self.params)
            elif self.family == 'dummy':
                self.estimator = DummyClassifier(strategy='prior')
            else:
                raise ValueError(self.family)
            self.estimator.fit(transformed, labels)
        return self

    def transform(self, frame):
        x = frame[self.columns].copy()
        if self.family == 'lightgbm':
            for c, categories in self.categories.items():
                # Unknown levels become missing, never new ordinal integer values.
                x[c] = pd.Categorical(x[c].where(x[c].isin(categories)), categories=categories, ordered=False)
            return x
        return self.preprocessor.transform(x)

    def score(self, frame):
        return self.estimator.predict_proba(self.transform(frame))[:, 1]

    @property
    def rounds(self):
        return getattr(self.estimator, 'best_iteration_', None) or getattr(self.estimator, 'n_estimators', None)
