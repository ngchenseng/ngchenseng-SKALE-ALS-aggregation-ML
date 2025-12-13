# SKALE: Multiscale Machine Learning for ALS Protein Aggregation

This repository contains the Python script, a complete implementation of the **Scalable Kinetics and Aggregation Learning Engine (SKALE)**.  
The pipeline integrates sequence motifs, AlphaFold-derived structural descriptors, and experimental kinetics to predict and interpret aggregation propensity of ALS-linked proteins such as **SOD1**, **TDP-43**, **PRNP** and **MAPT**.

---

## ✨ Key Features
- **Data Integration**: Combines sequence, physicochemical, structural, and kinetic descriptors.
- **Machine Learning**: Implements classification and regression using **XGBoost** and **LightGBM**.
- **Balancing**: Uses **SMOTE** for class balancing in amyloid vs non-amyloid datasets.
- **Interpretability**: SHAP values for global and local feature contributions.
- **Visualization**:
  - PCA plots with KDE ellipses
  - UMAP/t-SNE embeddings (robust to version conflicts)
  - Aggregation kinetics analysis
- **Reproducibility**: Version-controlled environment with fixed library dependencies.

---

## ⚙️ Dependencies
Installed automatically via:
```bash
pip install biopython matplotlib pandas==2.2.2 scikit-learn==1.4.2 umap-learn==0.5.5 scipy xgboost==1.7.6 shap imbalanced-learn lightgbm --upgrade --force-reinstall
