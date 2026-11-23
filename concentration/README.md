# 血药浓度模型复现

开发队列包含 324 名患者的 455 次检测。全特征模型有 49 个预测变量，P 特征模型有 20 个。四个目录 all_KNN、all_MICE、p_KNN、p_MICE 分别包含对应的训练脚本、候选参数、划分、建模输入和参考结果。topk 目录包含在全特征数据上按折筛选变量的 Lasso 模型与结果。记录和患者研究编号分别用于核对记录和患者分组，两个编号均排除在预测变量之外。

## 环境

在 Python 3.12 环境中，从本目录执行以下命令。macOS 的 LightGBM 和 XGBoost 需要可用的 OpenMP 运行库。单独重画论文版 PDF 需要安装 Times New Roman，也可在环境变量 `TIMES_NEW_ROMAN_TTF` 中指定该字体文件。

```sh
python -m pip install -r requirements.txt
python verify_inputs.py
```

## 快速复核

以下命令在本机重新拟合所选参数下的所有外层模型和最终模型，对照归档的单次预测，再按患者权重重算论文指标。每个方案计算三次完整外层五折预测的均值与总体标准差。患者的每条记录权重为该患者在相应数据分区内记录数的倒数。MICE 使用确定性链式插补。P 方案使用研究已经给定的变量列。

```sh
for arm in all_KNN all_MICE p_KNN p_MICE topk; do
  python verify_refit.py "$arm" && python summarize.py "$arm" || exit 1
done
```

发布核验中，这五组共重新拟合 800 个模型，核对 68,250 条折外预测，并比对 50 个最终模型在全开发队列的预测。各组最大原始尺度差异小于 0.000000000001 ng/mL。所有论文汇总单元格均与归档表格一致。Top K 的 160 次变量和参数选择也由完整候选搜索重新验证。

## 从头调参和训练

原工作流重复三次患者分组外层五折，每个外层训练集内按患者五折选择配置。每个模型族各自搜索候选参数。全队列另用患者五折选择最终模型参数。全特征与 P 特征目录的十种模型分别为线性回归、Ridge、Lasso、KNN、SVR、XGBoost、LightGBM、随机森林、梯度提升及直方图梯度提升。

```sh
for arm in all_KNN all_MICE p_KNN p_MICE; do
  python "$arm/train_compare.py" train --workers 4 || exit 1
  python "$arm/verify_publish.py" || exit 1
  python summarize.py "$arm" --source training || exit 1
done
python topk/train_topk.py train --workers 4
python summarize.py topk --source training
```

每个目录的 `reference` 保存发表分析所用的参考预测和结果。普通模型与 Top K 拟合后的最终模型位于相应的 `reference/models` 目录。重新调参后，模型写入该方案的 `models`，论文口径汇总写入 `results/paper_metrics.csv`。四组十种模型汇总见 `reference/method_summary.csv`，各固定 K 的结果见 `topk/reference/method_summary.csv`。原始浓度单位为 ng/mL，模型训练使用 ln(1+C)。原始尺度报告 IR30，ln 尺度报告一致性指数 d。

## SHAP

四组解释均来自各自已保存的最终 Lasso 模型。每组展示患者加权绝对 SHAP 均值最高的 9 个变量。Others 在每条记录内对其余变量的有符号贡献求和。下面的命令分别生成单独的 PDF，原论文图件保存在各组的 `reference/figures`。

```sh
for k in 15 20 25 30; do
  python "shap/Top$k/explain_trained_model.py" || exit 1
  python "shap/Top$k/export_pdf_figures.py" || exit 1
done
```

