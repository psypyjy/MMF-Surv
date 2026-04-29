import tqdm
import train_survival_mtlr_progrnc
from pycox.evaluation import EvalSurv
from sksurv.metrics import cumulative_dynamic_auc
from utils import *
from Src import net
import sksurv
from scipy.io import savemat
from pycox.models import utils
from data_loader import surv_times, split_data_for_cv, clinical_feature
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# Set sharing strategy to avoid file descriptor issues in multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
# Use high precision for float32 matrix multiplications (TensorFloat32 on supported GPUs)
torch.set_float32_matmul_precision('high')


def transform_to_struct_array(times, events):
    """
    Convert time and event arrays to a structured array for scikit-survival.
    """
    return sksurv.util.Surv.from_arrays(events, times)


def get_times(test_struct_array):
    """
    Get the earliest event time from the structured array.
    Used to define the starting point for AUC evaluation.
    """
    time_list = []
    for i in test_struct_array:
        if i[0]:  # if event occurred
            time_list.append(i[1])
    return min(time_list) if time_list else 0


if __name__ == "__main__":
    # ----- Configuration -----
    use_year = '21'  # Data year identifier
    clinical_csv = './data/Clinical+Peritumoral/merged_{}.csv'.format(use_year)
    img_dir = './data/img/dataset_{}'.format(use_year)

    # Path to the folder containing pre-trained model weights

    weights_path = f"./weights-{use_year}-ours"
    print(weights_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load clinical and survival data
    Survival_df = pd.read_csv(clinical_csv)
    case_ids, surv_time, vital_status = surv_times(Survival_df)
    clinical_f = clinical_feature(Survival_df)

    # Initialize lists for storing evaluation metrics across folds
    ctd_scores = []       # Antolini's concordance index
    ibs_scores = []       # Integrated Brier Score
    auc_scores = []       # Time-dependent AUC (mean)
    all_auc_scores = []   # AUC arrays for each time point
    all_times = []        # Time grids for AUC

    # Target time points (in days) for time-dependent ROC analysis
    target_year_days = [365, 1095, 1825]  # 1 year, 3 years, 5 years
    # Dictionaries to store FPR/TPR per fold for each time horizon
    all_fprs = {365: [], 1095: [], 1825: []}
    all_tprs = {365: [], 1095: [], 1825: []}

    # Loop over 5-fold cross-validation
    for fold in range(1, 6):
        # Read train/val/test indices for this fold
        train_idx = list(open('./tools/{}/fold{}-train.txt'.format(use_year, fold), 'r').read().splitlines())
        val_idx = list(open('./tools/{}/fold{}-val.txt'.format(use_year, fold), 'r').read().splitlines())
        test_idx = list(open('./tools/{}/fold{}-test.txt'.format(use_year, fold), 'r').read().splitlines())
        train_idx = np.array(train_idx, dtype=np.int16)
        val_idx = np.array(val_idx, dtype=np.int16)
        test_idx = np.array(test_idx, dtype=np.int16)
        print(f"Fold {fold} cross-validation:")

        # Build the model and load pretrained weights
        model = net.Build_model(clinical_f.shape[1], n_depth=4).to(device)
        key = model.load_state_dict(torch.load(weights_path + f"/model_fold_{fold}.pt")['weights'])
        print(key)
        model.eval()

        # Prepare data loaders (images + clinical features) with MTLR label transform
        train_dataloaders, val_dataloaders, test_dataloaders, labtrans = train_survival_mtlr_progrnc.get_train_val_test_data(
            case_ids, surv_time, vital_status, clinical_f, train_idx, val_idx, test_idx, img_dir, 4
        )

        list_preds = []
        list_duration = []
        list_event = []
        train_list_duration = []
        train_list_event = []
        surv = []

        # Collect training durations and events (needed for time-dependent AUC)
        for _, y_train in tqdm.tqdm(train_dataloaders):
            train_list_duration.append(y_train[2].detach().cpu().numpy())
            train_list_event.append(y_train[3].cpu().numpy())

        # Inference on test set
        with torch.no_grad():
            for x_test, y_test in tqdm.tqdm(test_dataloaders):
                y_test = [t.to(device) for t in y_test]
                # Move input to device (handles both tensor and list of tensors)
                if isinstance(x_test, torch.Tensor):
                    x_test = x_test.to(device)
                elif isinstance(x_test, list):
                    x_test = [t.to(device) for t in x_test]
                else:
                    raise ValueError(f"x_test should be a tensor or a list of tensors (currently it is {type(x_test)})")

                # Forward pass (some models return embeddings + prediction, others only prediction)
                try:
                    _, y_pred = model(x_test)
                except:
                    y_pred = model(x_test)

                # Convert MTLR logits to interpolated survival probabilities
                s = y_pred
                # Sigmoid transformation and cumulative product to obtain survival
                s = (1 - s.sigmoid()).add(1e-7).log().cumsum(1).exp()
                n, m = s.shape
                sub = 40  # Interpolation factor (40 sub-intervals per original interval)

                # Linear interpolation between consecutive survival points
                diff = (s[:, 1:] - s[:, :-1]).contiguous().view(-1, 1).repeat(1, sub).view(n, -1)
                rho = torch.linspace(0, 1, sub + 1, device=device)[:-1].contiguous().repeat(n, m - 1)
                s_prev = s[:, :-1].contiguous().view(-1, 1).repeat(1, sub).view(n, -1)

                # Reconstruct the interpolated survival curve
                surv_ = torch.zeros(n, int((m - 1) * sub + 1))
                surv_[:, :-1] = diff * rho + s_prev
                surv_[:, -1] = s[:, -1]

                surv.append(surv_.cpu().numpy())
                list_preds.append(y_pred.cpu().numpy())
                list_duration.append(y_test[2].detach().cpu().numpy())
                list_event.append(y_test[3].cpu().numpy())

        # Create time index for the interpolated survival curves
        index = utils.make_subgrid(labtrans.cuts, 40)
        surv = np.concatenate(surv, axis=0)
        surv = pd.DataFrame(surv.transpose(), index)

        # Concatenate predictions, durations, events
        preds = np.concatenate(list_preds)
        pred_risk = mtlr_risk(torch.tensor(preds))  # Risk score (higher = greater risk)
        durations = np.concatenate(list_duration)
        events = np.concatenate(list_event)
        train_durations = np.concatenate(train_list_duration)
        train_events = np.concatenate(train_list_event)

        # ---------- Compute evaluation metrics ----------
        ev = EvalSurv(surv, durations, events, censor_surv='km')
        # Antolini's time-dependent concordance index
        ctd = ev.concordance_td('antolini')

        # Integrated Brier Score
        time_grid = np.linspace(durations.min(), durations.max(), 100)
        ibs = ev.integrated_brier_score(time_grid)

        # Time-dependent AUC (requires training set for the risk distribution)
        start_t = get_times(transform_to_struct_array(durations, events))
        end_t = max(durations)
        times = np.arange(start_t, end_t, ((end_t - start_t) / 15))
        if len(times) != 15:
            times = times[0:15]

        auc, mean_auc = cumulative_dynamic_auc(
            transform_to_struct_array(train_durations, train_events),
            transform_to_struct_array(durations, events),
            pred_risk,
            times)

        # Store metrics for this fold
        ctd_scores.append(ctd)
        ibs_scores.append(ibs)
        auc_scores.append(mean_auc)
        all_auc_scores.append(auc)
        all_times.append(times)

        # ---------- Compute time-dependent ROC at 1, 3, 5 years ----------
        for target_day in target_year_days:
            y_true_binary = []
            y_score_binary = []

            for i in range(len(durations)):
                time_i = durations[i]
                event_i = events[i]
                risk_i = pred_risk[i]

                # Binary label: 1 if event occurred within target_day, 0 if survived beyond target_day
                if time_i > target_day:
                    y_true_binary.append(0)
                    y_score_binary.append(risk_i)
                elif time_i <= target_day and event_i == 1:
                    y_true_binary.append(1)
                    y_score_binary.append(risk_i)

            # Compute ROC curve (only if both classes are present)
            if len(np.unique(y_true_binary)) == 2:
                fpr, tpr, _ = roc_curve(y_true_binary, y_score_binary)
            else:
                fpr = np.array([np.nan])
                tpr = np.array([np.nan])

            all_fprs[target_day].append(fpr)
            all_tprs[target_day].append(tpr)

        # Print per-fold results
        print(f'C-index for test: {ctd_scores[-1]:.4f}')
        print(f'IBS for test: {ibs_scores[-1]:.4f}')
        print(f'AUC for test: {auc_scores[-1]:.4f}')

    # Print average results across folds
    print(f'Avg C-index: {np.mean(ctd_scores):.4f} ± {np.std(ctd_scores):.4f}')
    print(f'Avg IBS:     {np.mean(ibs_scores):.4f} ± {np.std(ibs_scores):.4f}')
    print(f'Avg AUC:     {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}')

    # Average the AUC curves and time grids across folds
    mean_times = np.mean(all_times, axis=0)
    mean_auc = np.mean(all_auc_scores, axis=0)

    # Prepare dictionary for saving to .mat file
    save_dict = {
        'times': mean_times,       # Average time grid for AUC evaluation
        'aucs': mean_auc,          # Average time-dependent AUC values
        'C_index': ctd_scores,     # List of per-fold C-index scores
        'Ibs': ibs_scores,         # List of per-fold IBS scores
        'AUC': auc_scores,         # List of per-fold mean AUC
        'fpr_1yr': all_fprs[365],
        'tpr_1yr': all_tprs[365],
        'fpr_3yr': all_fprs[1095],
        'tpr_3yr': all_tprs[1095],
        'fpr_5yr': all_fprs[1825],
        'tpr_5yr': all_tprs[1825],
    }

    # Save results as a .mat file
    savemat(weights_path + '/result.mat', save_dict)
    print("Results saved, including FPR and TPR data.")