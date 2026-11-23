# 舍曲林研究数据与分析代码

本仓库供获得访问权限的研究人员复核最终论文。它包括血清舍曲林浓度预测、同期泌乳素升高分类、同中心时间验证，以及体重变化的探索性分析。[最终稿](manuscript.docx)

## 数据在哪里

[临床分析表](clinical_data/)提供六份 CSV。血药浓度开发集有 455 次检测、324 名患者，全特征和精简方案分别使用 49 和 20 个预测变量。泌乳素开发集有 368 次实测记录、272 名患者，两种方案分别使用 49 和 5 个预测变量。时间测试集分别有 44 次检测（40 名患者）和 32 次检测（29 名患者）。

六份表中的 `patient_code` 对应患者，`sample_code` 对应一次检测，两项任务可通过这些数字编码关联。`record_id` 和 `patient_id` 是原分析用于固定行序、患者分组和复核预测的研究键。读取分析表时应保留这些字段的原始类型。模型特征由各表的变量清单显式指定。给药与检验变量保留临床单位和缺失值。血药浓度结局单位为 ng/mL。泌乳素原表的 1 表示未升高、2 表示升高，模型标签相应为 0 和 1。[变量顺序](clinical_data/feature_order.json)

## 快速复算

以下示例使用 Python 3.12 和新建的虚拟环境。在仓库根目录运行。在 macOS 上，XGBoost 和 LightGBM 需要 OpenMP 运行库，例如通过 Homebrew 安装 `libomp`。重画论文版图件需要 Times New Roman。预训练 TabPFN 权重由下载程序从上游固定版本获取，并按 SHA-256 校验。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python weights/fetch_tabpfn.py
python clinical_data/verify_inputs.py
python external/reproduce.py
```

输入核验会从六份临床表重建模型矩阵，检查缺失位置、变量顺序、结局、训练与测试间的患者独立性及每名患者的总权重。要另存重建的输入，运行 `python clinical_data/prepare_inputs.py --output rebuilt`。外部验证会实际载入开发集模型，逐条预测，并执行 5,000 次有效患者整组 bootstrap。

## 按研究问题复现

- **血药浓度**。十种算法、四种特征与插补组合、Lasso 的十个 Top K、选定的 Top25 模型，以及 SHAP 图和逐条预测。提供按各折选定参数重训和从头搜索参数的命令。[血药浓度说明](concentration/README.md)
- **泌乳素**。六种分类器、四种特征与插补组合、选定的五特征 MICE–TabPFN，以及 SHAP 图和逐条预测。旧版 TabPFN 拟合时不使用患者权重，所有分类评价均按患者加权。[泌乳素说明](prolactin/README.md)
- **时间验证**。浓度 Top25 的 ln 尺度 R² 为 0.5066，bootstrap SD 为 0.1225。泌乳素的患者加权准确率为 0.7816，SD 为 0.0744。两项的中心值均直接在完整测试队列上计算。[时间验证说明](external/README.md)
- **体重变化及 Table 1**。提供逐条研究数据、描述性统计和组间比较的复算代码。[体重与描述性分析说明](exploratory/README.md)

## 核对论文数字时

内部建模沿用三次重复、外层五折和内层五折的患者分组划分。每次重复合并五个外层测试折的预测重新计算指标，论文汇总使用三次指标的均值和总体标准差。精简变量方案沿用开发集中已筛出的列。数据文件及分折可以重建模型实际使用的人群与方法。

外部验证段将中心值描述为 bootstrap 均值，发表数值对应于完整队列的点估计，配套标准差来自患者整组重抽样。两项测试表有 32 次相同条码的检测，因此在 44 次浓度检测内有 12 次未列入泌乳素测试表。稿中写为 14 次。文稿在此按原件保存。
