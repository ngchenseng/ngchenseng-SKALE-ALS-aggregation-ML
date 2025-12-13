# SKALE: Multiscale Machine Learning for ALS Protein Aggregation

This repository provides a complete Python implementation of the Scalable Kinetics and Aggregation Learning Engine (SKALE). The pipeline integrates sequence motifs, AlphaFold-derived structural descriptors, and experimental kinetics to predict aggregation propensity and support mechanistic interpretation across ALS-linked proteins, including SOD1, TDP-43, PRNP, and MAPT.

## ✨ Key Features

- **Data integration** Combines sequence, physicochemical, structural, and kinetic descriptors.  
- **Machine learning** Supports classification and regression using XGBoost and LightGBM.  
- **Class imbalance handling** Applies SMOTE for balancing amyloid versus non-amyloid datasets.  
- **Interpretability** Uses SHAP to quantify global and local feature contributions.  
- **Reproducibility** Provides a version-controlled environment with pinned dependencies.  

---

## ⚙️ Dependencies
Installed automatically via:
```bash
pip install biopython matplotlib pandas==2.2.2 scikit-learn==1.4.2 umap-learn==0.5.5 scipy xgboost==1.7.6 shap imbalanced-learn lightgbm --upgrade --force-reinstall
