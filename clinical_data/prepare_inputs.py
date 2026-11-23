"""Build model matrices and record/weight tables from the six clinical analysis exports."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent
PRESCRIPTIONS = {
    '100mg qd': (100, 1), '150mg qd': (150, 1), '200mg qd': (200, 1),
    '50mg qd': (50, 1), '75mg qd': (75, 1), '100mg bid': (200, 2),
    '125mg qd': (125, 1), '50mg qd，50mg qn': (100, 2), '150mg qn': (150, 1),
}
DRUGS = ('喹硫平','丙戊酸','劳拉西泮','利培酮','奥氮平','普萘洛尔','阿托伐他汀钙','阿普唑仑',
         '氯氮平','苯海索','谷维素','碳酸锂','右佐匹克隆','阿立哌唑','米氮平','奥沙西泮','拉莫三嗪','氯硝西泮','加巴喷丁','鲁拉西酮')


def derive_full(frame):
    frame = frame.copy()
    height = frame['身高'].where(frame['身高'] > 0)
    weight = frame['体重'].where(frame['体重'] > 0)
    female = frame['性别'].eq(0)
    creatinine = frame['肌酐'].where(frame['肌酐'] > 0)
    frame['BMI'] = weight / (height / 100) ** 2
    frame['LBM'] = np.where(female, 1.07, 1.10) * weight - np.where(female, 148., 128.) * (weight / height) ** 2
    frame['肌酐清除率'] = (140 - frame['年龄']) * weight / (72 * (creatinine / 88.4)) * np.where(female, .85, 1.)
    frame['AST/ALT'] = frame['AST(天)'] / frame['ALT（丙）'].where(frame['ALT（丙）'] > 0)
    for total, a, b in [('总蛋白','球蛋白','白蛋白'), ('总胆红素','直接胆红素','间接胆红素')]:
        frame.loc[frame[total].eq(0) & frame[a].isna() & frame[b].isna(), total] = np.nan
    return frame


def build():
    specifications = json.loads((DATA/'feature_order.json').read_text(encoding='utf8'))
    results = {}
    for name, columns in specifications.items():
        table = pd.read_csv(DATA/(name+'.csv'), index_col='record_id', float_precision='round_trip')
        assert table.index.is_unique and table.sample_code.is_unique
        pairs = table[['patient_code','patient_id']].drop_duplicates()
        assert pairs.patient_code.is_unique and pairs.patient_id.is_unique
        records = table[['patient_id']].copy()
        counts = table.groupby('patient_code').sample_code.transform('size')
        records['patient_weight'] = 1. / counts
        np.testing.assert_allclose(records.groupby('patient_id').patient_weight.sum(),1.)
        if name.startswith('prolactin'):
            assert set(table.outcome)=={1,2}
            records['target'] = table.outcome - 1
        else:
            records['observed'] = table.outcome
        if name == 'concentration_external':
            table[['日剂量', '给药频次']] = [PRESCRIPTIONS[t] for t in table['给药方案']]
            medications = table['合并用药'].fillna('').str.split('、')
            for drug in DRUGS:
                table[drug] = medications.map(lambda terms: float(drug in terms))
        if name.endswith('_all') or name == 'concentration_external':
            table = derive_full(table)
        if name == 'concentration_development_p':
            # The reduced dataset borrows derived columns from the same-row corrected full table.
            full = results['concentration_development_all'][0].loc[table.index]
            for column in ['肌酐清除率','总蛋白','总胆红素']:
                table[column] = full[column]
        features = table[columns].astype(float)
        results[name] = features, records
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name, (features, records) in build().items():
        dest = args.output / name
        dest.mkdir(parents=True, exist_ok=True)
        features.to_csv(dest/'features.csv')
        records.to_csv(dest/'records.csv')
        print(f'{name}: {len(records)} records, {records.patient_id.nunique()} patients, {len(features.columns)} features')
