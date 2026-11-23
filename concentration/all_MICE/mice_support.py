"""Deterministic chained Bayesian regressions, matching original IterativeImputer."""
from pathlib import Path
import warnings
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
import numpy as np

def fit_mice(X,max_iter):
    # Every continuous variable here is nonnegative. The lower bound makes
    # imputed physiological values compatible with the fixed log1p PRL pipeline.
    imputer=IterativeImputer(estimator=BayesianRidge(),max_iter=max_iter,
        random_state=42,sample_posterior=False,min_value=0.,keep_empty_features=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        imputer.fit(X)
    imputer.source_input_=np.asarray(X).copy()
    imputer.audit_warnings_=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
    return imputer

def imputer_audit(m):
    return {'method':'BayesianRidge IterativeImputer','max_iter':m.max_iter,
        'iterations_used':m.n_iter_,'sample_posterior':False,'random_state':42,
        'min_value':0.,'max_value':'infinity','initial_strategy':m.initial_strategy,
        'tol':m.tol,'imputation_order':m.imputation_order,'warnings':m.audit_warnings_,
        'multiple_stochastic_datasets':False,'uses_outcome_or_ID':False}
