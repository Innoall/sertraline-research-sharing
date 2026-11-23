"""Paper-style preprocessing fitted exclusively on the current training rows.

The original sklearn KNN algorithm has no patient-weight interface. Its donor
geometry, subsequent transformations and categorical modes remain unweighted.
Patient weights apply to model loss and evaluation, not an invented weighted KNN.
"""
from definitions import *
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, QuantileTransformer, PowerTransformer, PolynomialFeatures
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


class PaperImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        assert list(X.columns) == NUM_FULL + CAT
        self.fit_indices_ = list(X.index)
        self.scaler_ = StandardScaler().fit(X[NUM_FULL])
        self.knn_ = KNNImputer(n_neighbors=10, weights='distance', keep_empty_features=True)
        self.knn_.fit(self.scaler_.transform(X[NUM_FULL]))
        self.categorical_ = SimpleImputer(strategy='most_frequent', keep_empty_features=True).fit(X[CAT])
        self.encoder_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.encoder_.fit(self.categorical_.transform(X[CAT]))
        return self

    def transform(self, X):
        num = self.scaler_.inverse_transform(self.knn_.transform(self.scaler_.transform(X[NUM_FULL])))
        # An entirely missing training column has no estimable mean. It is kept
        # as zero for that fit only, without consulting validation observations.
        empty = np.isnan(self.scaler_.mean_)
        num[:, empty] = 0.
        cat = self.encoder_.transform(self.categorical_.transform(X[CAT]))
        assert np.isfinite(num).all() and np.isfinite(cat).all()
        return num, cat

    def audit(self):return {'fit_ids':self.fit_indices_,'method':'KNN','n_neighbors':10,'weights':'distance','numeric_standardization':'training-fitted before KNN'}


class NumericTransform(BaseEstimator, TransformerMixin):
    def __init__(self, method='standard'):
        self.method = method

    def fit(self, a, y=None):
        self.active_ = np.ptp(a, axis=0) > 1e-12
        self.power_mask_ = np.zeros(a.shape[1], dtype=bool)
        if self.method == 'tree':
            self.transformer_ = None
        elif self.method == 'minmax':
            self.transformer_ = MinMaxScaler().fit(a)
        elif self.method == 'standard':
            self.transformer_ = StandardScaler().fit(a)
        elif self.method == 'poly':
            self.standard_ = StandardScaler().fit(a)
            self.transformer_ = PolynomialFeatures(degree=2, include_bias=False).fit(a)
        elif self.method == 'quantile':
            self.transformer_ = QuantileTransformer(n_quantiles=min(200, len(a)), output_distribution='normal', random_state=42).fit(a)
        elif self.method in ['power', 'skew']:
            self.power_mask_ = self.active_ if self.method == 'power' else (pd.DataFrame(a).skew().abs().to_numpy() >= 1.) & self.active_
            self.standard_ = StandardScaler().fit(a)
            self.transformer_ = PowerTransformer(method='yeo-johnson', standardize=True).fit(a[:, self.power_mask_]) if self.power_mask_.any() else None
        else:
            raise ValueError(self.method)
        return self

    def transform(self, a):
        if self.method == 'tree':
            out = a.copy()
        elif self.method == 'poly':
            out = self.transformer_.transform(self.standard_.transform(a))
        elif self.method in ['power', 'skew']:
            out = self.standard_.transform(a)
            if self.transformer_ is not None:
                out[:, self.power_mask_] = self.transformer_.transform(a[:, self.power_mask_])
        else:
            out = self.transformer_.transform(a)
        assert np.isfinite(out).all()
        return out


def training_target(y):
    """Original MAD rule, estimated on training labels only; never clip test labels."""
    z = np.log1p(np.asarray(y, dtype=float))
    m = np.median(z)
    mad = np.median(abs(z-m))
    return np.clip(z, m-5/0.6745*mad, m+5/0.6745*mad) if mad > 0 else z


class PaperModel(RegressorMixin, BaseEstimator):
    def __init__(self, estimator=None, transform='standard'):
        self.estimator = estimator
        self.transform = transform

    def fit(self, X, y, sample_weight=None):
        self.imputer_ = PaperImputer().fit(X)
        a, b = self.imputer_.transform(X)
        self.numeric_ = NumericTransform(self.transform).fit(a)
        self.estimator_ = clone(self.estimator).fit(np.column_stack([self.numeric_.transform(a), b]), training_target(y), sample_weight=sample_weight)
        self.fit_indices_ = list(X.index)
        self.feature_names_in_ = list(X.columns)
        self.n_features_in_ = len(X.columns)
        self.training_target_changes_ = int(np.count_nonzero(training_target(y) != np.log1p(y)))
        return self

    def predict_log(self, X):
        a, b = self.imputer_.transform(X)
        p = np.asarray(self.estimator_.predict(np.column_stack([self.numeric_.transform(a), b])), dtype=float)
        assert np.isfinite(p).all()
        # Paper predictions are not clipped to training min/max or smearing-adjusted.
        return p

    def predict(self, X):
        return np.expm1(self.predict_log(X))


def metrics(y, p, w):
    result = {}
    for suffix, a, b in [('raw', np.asarray(y), np.asarray(p)), ('log', np.log1p(y), np.log1p(p))]:
        mse = np.average((a-b)**2, weights=w)
        center = np.average(a, weights=w)
        den = np.average((abs(b-center)+abs(a-center))**2, weights=w)
        result.update({f'R2_{suffix}':float(r2_score(a,b,sample_weight=w)),
                       f'MAE_{suffix}':float(mean_absolute_error(a,b,sample_weight=w)),
                       f'MRE_{suffix}':float(np.average(abs(a-b)/a,weights=w)),
                       f'RMSE_{suffix}':float(np.sqrt(mse)),
                       f'agreement_{suffix}':float(1-mse/den)})
    return result


class PatientWeightedKNNRegressor(RegressorMixin, BaseEstimator):
    """KNN regression with training-record base weights, distinct from imputation.

    Each selected neighbor contributes its training weight times the usual KNN
    distance/uniform factor. With all training weights one this is standard KNN.
    The neighbor count still counts records, not unique patients. Consequently
    equal total base weight per patient is not equal influence in every local
    neighborhood. Zero-distance ties follow sklearn's exact-match-only rule.
    """
    def __init__(self, n_neighbors=5, weights='uniform', p=2, leaf_size=30):
        self.n_neighbors=n_neighbors
        self.weights=weights
        self.p=p
        self.leaf_size=leaf_size

    def fit(self, X, y, sample_weight=None):
        a=np.asarray(X,dtype=float);self.y_=np.asarray(y,dtype=float)
        self.sample_weight_=np.ones(len(a)) if sample_weight is None else np.asarray(sample_weight,dtype=float).copy()
        assert len(a)==len(self.y_)==len(self.sample_weight_)
        assert np.isfinite(a).all() and np.isfinite(self.y_).all()
        assert np.isfinite(self.sample_weight_).all() and (self.sample_weight_>0).all()
        if self.weights not in ['uniform','distance']:raise ValueError(self.weights)
        self.neighbors_=NearestNeighbors(n_neighbors=self.n_neighbors,p=self.p,metric='minkowski',algorithm='brute',n_jobs=1,leaf_size=self.leaf_size).fit(a)
        self.n_features_in_=a.shape[1]
        return self

    def predict(self, X):
        distance,index=self.neighbors_.kneighbors(np.asarray(X,dtype=float))
        factor=np.ones_like(distance)
        if self.weights=='distance':
            with np.errstate(divide='ignore'):
                factor=1./distance
            zero=distance==0
            tied=zero.any(axis=1)
            factor[tied]=zero[tied].astype(float)
        combined=factor*self.sample_weight_[index]
        result=np.sum(combined*self.y_[index],axis=1)/combined.sum(axis=1)
        assert np.isfinite(result).all()
        return result
