"""Frozen five supplied variables; fit preprocessing only on training rows."""
from prl_components import np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

FEATURES = ['年龄', '日剂量', '身高', '体重', 'BMI', '尿酸', '尿素', '肌酐', 'AST(天)', 'ALT（丙）', 'AST/ALT', '血糖', '球蛋白', '白蛋白', '总蛋白', '直接胆红素', '间接胆红素', '总胆红素', 'LDL', 'HDL', '总胆固醇', '甘油三酯', 'LBM', '肌酐清除率', '性别', '给药频次', '吸烟（0=不吸烟，1=吸烟）', '饮酒（0=不饮酒，1=饮酒）', '喹硫平', '丙戊酸', '劳拉西泮', '利培酮', '奥氮平', '普萘洛尔', '阿托伐他汀钙', '阿普唑仑', '氯氮平', '苯海索', '谷维素', '碳酸锂', '右佐匹克隆', '阿立哌唑', '米氮平', '奥沙西泮', '拉莫三嗪', '氯硝西泮', '加巴喷丁', '鲁拉西酮', '血药浓度']
CAT = ['性别', '给药频次', '吸烟（0=不吸烟，1=吸烟）', '饮酒（0=不饮酒，1=饮酒）', '喹硫平', '丙戊酸', '劳拉西泮', '利培酮', '奥氮平', '普萘洛尔', '阿托伐他汀钙', '阿普唑仑', '氯氮平', '苯海索', '谷维素', '碳酸锂', '右佐匹克隆', '阿立哌唑', '米氮平', '奥沙西泮', '拉莫三嗪', '氯硝西泮', '加巴喷丁', '鲁拉西酮']

class FixedKNNPreprocessor:
    def __init__(self, kind, feature_set='all49'):
        self.kind = kind
        self.feature_set = feature_set

    def fit(self, X, y=None, groups=None):
        assert list(X) == FEATURES and self.feature_set == 'all49'
        self.columns_ = list(X)
        self.fit_ids_ = list(X.index)
        self.selected_features_ = list(X)
        self.numeric_ = [c for c in X if c not in CAT]
        self.categorical_ = CAT.copy()
        assert X.notna().any().all()
        self.knn_ = KNNImputer(n_neighbors=10, weights='uniform', keep_empty_features=True).fit(X[self.numeric_])
        filled = self.knn_.transform(X[self.numeric_])
        assert (filled >= 0).all()
        self.scale_ = StandardScaler().fit(np.log1p(filled))
        self.mode_ = SimpleImputer(strategy='most_frequent', keep_empty_features=True).fit(X[CAT])
        self.encoder_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(self.mode_.transform(X[CAT]))
        self.encoded_features_ = self.numeric_ + list(self.encoder_.get_feature_names_out(CAT))
        return self

    def transform(self, X):
        assert list(X) == self.columns_
        z = np.column_stack([
            self.scale_.transform(np.log1p(self.knn_.transform(X[self.numeric_]))),
            self.encoder_.transform(self.mode_.transform(X[CAT]))
        ])
        assert z.shape == (len(X), len(self.encoded_features_)) and np.isfinite(z).all()
        return z

    def audit(self):
        return {'fit_ids': self.fit_ids_, 'kind': self.kind, 'feature_set': self.feature_set,
                'selected_features': self.selected_features_, 'encoded_features': self.encoded_features_,
                'numeric_KNN_columns': self.numeric_, 'categorical_mode_columns': self.categorical_,
                'knn_neighbors': 10, 'knn_weights': 'uniform', 'knn_units': 'raw original units',
                'numerical_transform': 'log1p then StandardScaler fitted to training records',
                'categorical_transform': 'training most_frequent then full one-hot; unknown ignored',
                'preprocessing_weights': 'unweighted, as prior run',
                'selection': '49 supplied predictors fixed; no new p-value screening'}
