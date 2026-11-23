# 泌乳素分类及 SHAP 复现

泌乳素开发队列有 368 次观测、272 名患者，274 次观测标记为升高。每一个方案的 `inputs/features.csv` 保存原单位的特征和缺失值，`inputs/records.csv` 保存记录和患者的研究编号、观测标签和患者权重。泌乳素升高编码为 1。建模矩阵中保留模型实际使用的字段，标签、记录和患者编号另列。两个特征方案分别包含全部 49 个候选变量以及同一开发队列之前筛出的 5 个变量。后者为固定输入集。

从仓库根目录运行以下命令。

```bash
python weights/fetch_tabpfn.py
python prolactin/verify_final.py
python prolactin/reproduce.py all
```

第一步下载与原研究完全相同的公开预训练权重，并校验 SHA-256。上游文件名含 `epoch_42`，研究运行环境使用的文件名含 `epoch_100`。下载脚本为同一份已验证文件建立两个名称，兼容研究环境和公开发行版。第二步在开发数据上重新拟合最终 MICE 和五特征 TabPFN，核对每份预测概率及 SHAP 加和。第三步在四个方案中分别按保存的划分和每折选定参数重新训练六个分类器，逐条核对外层预测和每次重复的完整折外指标。

## 从头搜索超参数

```bash
python prolactin/reproduce.py all --retune --workers 2
```

可以把 `all` 改为 `all_KNN`、`all_MICE`、`p_KNN` 或 `p_MICE`。完整搜索会在各方案目录生成缓存、调参记录、模型及结果，可从已跑完的折继续。每个方案使用三次重复、五折患者分组外层验证及五折患者分组内层调参。插补、缩放和编码均在相应训练折拟合。调参以合并内层验证预测后计算的患者加权准确率为准。TabPFN 使用旧版接口无权重拟合，其他五个模型用患者 1/n 权重训练。所有模型都用患者 1/n 权重评价。均值与总体标准差来自三次完整折外评价。每个模型各折的参数、预测、四项性能指标和混淆矩阵位于各自的 `reference` 目录。

## 最终模型 SHAP 与论文图

```bash
python prolactin/shap/explain_trained_model.py
python prolactin/shap/export_pdf_figures.py
```

解释对象为 `p_MICE/models/fixed5_patient_final_TabPFN.joblib`，即在 368 条开发记录上拟合的最终模型。分析使用全部 368 条观测作为患者加权背景，遍历五个特征的 32 种组合。性别和两种用药的独热列以整组为单位替换。SHAP 值的单位是预测泌乳素升高概率的绝对变化。

原论文两张单独的 PDF、逐记录 SHAP 值及全局重要性已保存在 `shap/reference`。只重画图可运行 `python prolactin/shap/export_pdf_figures.py --reference`。作图需要本机已安装 Times New Roman。
