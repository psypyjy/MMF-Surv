KiTS Renal Tumor Postoperative Survival Prediction README
A complete deep learning pipeline for KiTS21/KiTS23 renal tumor postoperative survival prediction, including model training, inference, multi-metric evaluation, and survival curve visualization.
1. Project Overview
This project focuses on postoperative prognosis prediction for patients with renal tumors. It fuses clinical features and tumor/peritumoral imaging radiomic features to model patient survival outcomes.
Core Functions:
•5-fold cross-validation training and evaluation
•Generation and smoothing of survival probability curves
•Comprehensive metric calculation: C-index / IBS / Dynamic AUC / 1/3/5-year ROC
•Results saved in .mat format for MATLAB visualization and statistical analysis
•Support for customized survival prediction models

2. File Structure
plain text
├── train_survival_mtlr_progrnc.py     # Model training (5-fold CV + ProgRNC loss)
├── infer_smooth_save_survival.py     # Model inference, survival curve smoothing & .mat result saving
├── Src/                              # Network architectures and loss functions
├── utils.py                          # General utility functions
├── data_loader.py                    # Data loading and preprocessing
├── tools/                            # Index files for 5-fold cross-validation
├── weights-*/                        # Saved model checkpoints
├── data/                             # Dataset storage directory

3. Environment Dependencies
plain text
torch==2.0.1
torchtuples==0.2.2
pycox==0.2.3
scikit-survival==0.21.0
scipy==1.10.1
pandas==1.5.3
numpy==1.24.3
matplotlib==3.7.1
tqdm==4.65.0
scikit-learn==1.2.2
One-click installation:
bash
pip install -r requirements.txt

4. Usage Pipeline
4.1 Model Training
bash
python train_survival_mtlr_progrnc.py
•Automatically load KiTS21/KiTS23 clinical and imaging data
•Perform 5-fold cross-validation
•Train MTLR model combined with ProgRNC contrastive loss
•Automatically save the optimal model weights
4.2 Inference & Survival Curve Generation
bash
python infer_smooth_save_survival.py
•Load pre-trained model weights
•Predict survival probabilities on test sets
•Save prediction results as .mat files
4.3 Model Evaluation
bash
python evaluate_survival_model.py
Output Metrics:
•Time-dependent concordance index (C-index)
•Integrated Brier Score (IBS)
•Cumulative dynamic AUC
•1/3/5-year ROC curves and AUC values
•Mean and standard deviation of metrics across 5 folds
•All quantitative results saved in result.mat

5. Evaluation Metrics Explanation
Metric	Full Name	Interpretation
C-index	Time-dependent Concordance Index	Evaluates survival risk ranking ability; higher is better (optimal = 1)
IBS	Integrated Brier Score	Measures overall survival probability prediction error; lower is better (optimal = 0)
Dynamic AUC	Cumulative Dynamic AUC	Reflects risk discrimination ability at different follow-up time points
1/3/5-year ROC	Time-specific Binary AUC	Evaluates clinical prognostic performance for fixed postoperative time endpoints

6. Dataset
•KiTS21 / KiTS23: Public renal tumor datasets
•Input: Clinical features + tumor/peritumoral radiomic features
•Labels: Postoperative survival time and event status (death / censored)

7. Output Results
•Model weights: weights-*/model_fold_{fold}.pt
•Survival prediction results: surv/{year}/result_*.mat
•Quantitative evaluation metrics:weights-*/result.mat
•Visualization figures: 21.png / 23.png