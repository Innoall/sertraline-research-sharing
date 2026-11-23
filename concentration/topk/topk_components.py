"""Fold-local original-variable Lasso ranking and selected-input MICE preprocessing."""
from components import *
import warnings
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning

SEED=20261026
FEATURES=NUM_FULL+CAT
TRANSFORMS=['minmax','standard','quantile','power','skew']
REQUESTED_K=[5,10,15,20,25,30,35,40,45]
KS=REQUESTED_K+[49]

def ordered_features(selected):
    chosen=set(selected)
    assert chosen<=set(FEATURES) and len(chosen)==len(selected)
    return [n for n in FEATURES if n in chosen]

class SubsetImputer(BaseEstimator,TransformerMixin):
    """Same deterministic MICE as run29, using ONLY selected prediction inputs.

    Refitting on each raw subset matters: chained imputation regressions must
    not use excluded predictors. The imputer is refitted on each selected continuous-variable subset.
    """
    def __init__(self, selected=None):self.selected=selected
    def fit(self,X,y=None):
        self.features_=ordered_features(self.selected)
        self.numeric_=[n for n in NUM_FULL if n in self.features_]
        self.categorical_cols_=[n for n in CAT if n in self.features_]
        self.fit_indices_=list(X.index)
        if self.numeric_:
            self.mice_=fit_mice(X[self.numeric_],20)
        if self.categorical_cols_:
            self.categorical_=SimpleImputer(strategy='most_frequent',keep_empty_features=True).fit(X[self.categorical_cols_])
            self.encoder_=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            self.encoder_.fit(self.categorical_.transform(X[self.categorical_cols_]))
        self.blocks_={n:[i] for i,n in enumerate(self.numeric_)}
        offset=len(self.numeric_)
        if self.categorical_cols_:
            for name,categories in zip(self.categorical_cols_,self.encoder_.categories_):
                self.blocks_[name]=list(range(offset,offset+len(categories)));offset+=len(categories)
        self.encoded_count_=offset
        return self
    def transform(self,X):
        if self.numeric_:
            a=self.mice_.transform(X[self.numeric_])
            assert (a>=0).all()
        else:a=np.empty((len(X),0))
        b=self.encoder_.transform(self.categorical_.transform(X[self.categorical_cols_])) if self.categorical_cols_ else np.empty((len(X),0))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        return a,b

class SubsetTransform:
    def __init__(self,imputer,method):self.imputer=imputer;self.method=method
    def fit(self,X):
        a,b=self.imputer.transform(X)
        self.numeric_=NumericTransform(self.method).fit(a) if a.shape[1] else None
        self.fit_indices_=list(X.index);return self
    def transform(self,X):
        a,b=self.imputer.transform(X)
        z=np.column_stack([self.numeric_.transform(a) if self.numeric_ is not None else a,b])
        assert np.isfinite(z).all();return z

def fit_lasso(alpha,z,y,w):
    model=Lasso(alpha=alpha,max_iter=100000,tol=1e-5,random_state=SEED)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(z,y,sample_weight=w)
    if any(issubclass(c.category,ConvergenceWarning) for c in caught):
        raise ValueError(f'Lasso did not converge: alpha={alpha}')
    return model

class TopKLassoModel(RegressorMixin,BaseEstimator):
    def __init__(self,selected=None,alpha=.001,transform='standard'):
        self.selected=selected;self.alpha=alpha;self.transform=transform
    def fit(self,X,y,sample_weight=None):
        self.selected_features_=list(self.selected)
        self.feature_names_in_=ordered_features(self.selected)
        self.n_features_in_=len(self.feature_names_in_)
        self.fit_indices_=list(X.index)
        self.training_weights_=np.asarray(sample_weight).copy()
        self.imputer_=SubsetImputer(self.selected).fit(X[self.feature_names_in_])
        self.design_=SubsetTransform(self.imputer_,self.transform).fit(X[self.feature_names_in_])
        z=self.design_.transform(X[self.feature_names_in_])
        yy=training_target(y)
        self.training_target_changes_=int(np.count_nonzero(yy!=np.log1p(y)))
        self.estimator_=fit_lasso(self.alpha,z,yy,self.training_weights_)
        return self
    def predict_log(self,X):
        pred=self.estimator_.predict(self.design_.transform(X[self.feature_names_in_]))
        assert np.isfinite(pred).all();return pred
    def predict(self,X):return np.expm1(self.predict_log(X))

def rank_features(X,y,w):
    """Original v5 Lasso alpha .001 + minmax; sum |coef| within each raw variable."""
    model=TopKLassoModel(FEATURES,.001,'minmax').fit(X,y,w)
    coef=np.asarray(model.estimator_.coef_)
    imp=np.array([np.abs(coef[model.imputer_.blocks_[n]]).sum() for n in FEATURES])
    order=np.argsort(-imp,kind='stable')
    result={'method':'sum of absolute Lasso coefficients per original variable',
        'alpha':.001,'transform':'minmax','training_ids':list(X.index),'weight_sum':float(w.sum()),
        'ranking':[FEATURES[i] for i in order],'importance':imp[order].tolist(),
        'encoded_coefficients':coef.tolist(),'blocks':model.imputer_.blocks_,
        'zero_importance_count':int((imp==0).sum()),'training_target_changes':model.training_target_changes_}
    assert len(result['ranking'])==len(set(result['ranking']))==49
    return result,model
