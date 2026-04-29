import copy
from tqdm import tqdm, trange
from torch.utils.data import DataLoader
from pycox.evaluation import EvalSurv
from Src.net import ProgRnCLoss
import torch.multiprocessing
from pycox.models import MTLR
from sksurv.metrics import cumulative_dynamic_auc
from Src import net
from pycox.models import utils
from utils import *
from torch.optim.lr_scheduler import StepLR
from pycox import models
import sksurv
from data_loader import surv_times, Dataset, clinical_feature

torch.multiprocessing.set_sharing_strategy('file_system')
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


def get_train_val_test_data(case_ids, surv_time, vital_status, clinical, train_idx,
                            val_idx, test_idx, img_dir, batch_size, shuffle=True,
                            read_img=True, time_point=15):
    """
    Prepare data loaders for training, validation, and testing.
    Also applies the MTLR label transform to discretize survival times.
    """
    # MTLR label transform: discretize continuous survival times into `time_point` equidistant intervals
    labtrans = MTLR.label_transform(time_point, scheme='equidistant')

    # ---------- Training set ----------
    train_case = case_ids.iloc[train_idx]
    train_time = surv_time[train_idx]
    train_status = vital_status[train_idx]
    train_clinical = clinical[train_idx]
    train_death_rate = np.mean(train_status) * 100
    print(f"Training set size: {len(train_idx)}, Proportion of death cases: {train_death_rate:.2f}%")

    # Transform times/events to discretized labels for MTLR
    train_time_t, train_status_t = labtrans.fit_transform(train_time, train_status)
    train_data = Dataset([train_time_t, train_status_t, train_time, train_status, train_clinical, train_case],
                         img_dir, read_img)
    train_dataloaders = DataLoader(train_data, batch_size=batch_size, shuffle=shuffle, num_workers=4)

    # ---------- Validation set ----------
    val_case = case_ids.iloc[val_idx]
    val_time = surv_time[val_idx]
    val_status = vital_status[val_idx]
    val_clinical = clinical[val_idx]
    val_death_rate = np.mean(val_status) * 100
    print(f"Validation set size: {len(val_idx)}, Proportion of death cases: {val_death_rate:.2f}%")

    # Transform validation times/events using the fitted labtrans
    val_time_t, val_status_t = labtrans.transform(val_time, val_status)
    val_data = Dataset([val_time_t, val_status_t, val_time, val_status, val_clinical, val_case], img_dir,
                       read_img)
    val_dataloaders = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=4)

    # ---------- Test set ----------
    test_case = case_ids.iloc[test_idx]
    test_time = surv_time[test_idx]
    test_status = vital_status[test_idx]
    test_clinical = clinical[test_idx]
    test_death_rate = np.mean(test_status) * 100
    print(f"Test set size: {len(test_idx)}, Proportion of death cases: {test_death_rate:.2f}%")

    test_time_t, test_status_t = labtrans.transform(test_time, test_status)
    test_data = Dataset([test_time_t, test_status_t, test_time, test_status, test_clinical, test_case],
                        img_dir, read_img)
    test_dataloaders = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=4)
    print("---")

    return train_dataloaders, val_dataloaders, test_dataloaders, labtrans


def validate(model: nn.Module, loader: DataLoader, device: torch.device,
             loss_fn: nn.Module, labtrans=None, train_list_duration=None, train_list_event=None) -> dict:
    """
    Evaluate the model on a given data loader.
    Computes loss, Integrated Brier Score (IBS), time-dependent AUC, and Antolini's C-index.
    """
    model.eval()
    meter_loss = AverageMeter()
    list_preds = []
    times, statuses = [], []
    surv = []

    with torch.no_grad():
        for x_val, y_val in loader:
            y_val = [t.to(device) for t in y_val]

            # Move input to device (handle both single tensor and list of tensors)
            if isinstance(x_val, torch.Tensor):
                x_val = x_val.to(device)
            elif isinstance(x_val, list):
                x_val = [t.to(device) for t in x_val]
            else:
                raise ValueError(f"x_val should be a tensor or a list of tensors (currently it is {type(x_val)})")

            embs, y_pred = model(x_val)

            # y_pred contains logits for each time interval (MTLR output)
            # Convert to survival probabilities via interpolation for smoother curves
            s = y_pred
            # Apply sigmoid, then compute cumulative log and exp to get survival function
            s = (1 - s.sigmoid()).add(1e-7).log().cumsum(1).exp()
            n, m = s.shape
            sub = 40  # interpolation factor: subdivide each interval into 40 subintervals
            # Compute differences between consecutive survival probabilities
            diff = (s[:, 1:] - s[:, :-1]).contiguous().view(-1, 1).repeat(1, sub).view(n, -1)
            # rho linearly interpolates between 0 and 1 for each subinterval
            rho = torch.linspace(0, 1, sub + 1, device=device)[:-1].contiguous().repeat(n, m - 1)
            # s_prev: survival probabilities at the start of each interval
            s_prev = s[:, :-1].contiguous().view(-1, 1).repeat(1, sub).view(n, -1)
            # Build interpolated survival curves
            surv_ = torch.zeros(n, int((m - 1) * sub + 1))
            surv_[:, :-1] = diff * rho + s_prev
            surv_[:, -1] = s[:, -1]  # last point unchanged
            surv.append(surv_.cpu().numpy())

            list_preds.append(y_pred.cpu().numpy())
            times.append(y_val[2].cpu().numpy())   # original continuous times
            statuses.append(y_val[3].cpu().numpy())  # event indicators
            # Compute loss (NLL for logistic hazard)
            meter_loss.update(val=loss_fn(y_pred, y_val[0].long(), y_val[1]), n=len(x_val))

    # Build a time index for the survival curves after interpolation
    index = utils.make_subgrid(labtrans.cuts, 40)
    surv = np.concatenate(surv, axis=0)
    surv = pd.DataFrame(surv.transpose(), index)

    # Compute risk score (expected time) from MTLR predictions
    preds = np.concatenate(list_preds)
    pred_risk = mtlr_risk(torch.tensor(preds))

    durations = np.concatenate(times)
    events = np.concatenate(statuses)
    # Training data for AUC evaluation (using events/durations from the current validation pass)
    train_durations = np.concatenate(train_list_duration)
    train_events = np.concatenate(train_list_event)

    # Evaluate survival predictions
    ev = EvalSurv(surv, durations, events, censor_surv='km')
    time_grid = np.linspace(durations.min(), durations.max(), 100)
    ibs = ev.integrated_brier_score(time_grid)

    # Time-dependent AUC: define evaluation times from min event time to max duration
    start_t = get_times(transform_to_struct_array(durations, events))
    end_t = max(durations)
    times = np.arange(start_t, end_t, ((end_t - start_t) / 15))
    if len(times) != 15:
        times = times[0:15]

    AUC_metric = cumulative_dynamic_auc(
        transform_to_struct_array(train_durations, train_events),
        transform_to_struct_array(durations, events),
        pred_risk,
        times)

    out = {'loss': meter_loss.avg, 'Ibs': ibs, 'AUC': AUC_metric[1]}
    # Antolini's time-dependent concordance index
    ci = ev.concordance_td('antolini')
    out['ci_antolini'] = ci

    return out


def train(train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader, model: nn.Module, loss_fn: nn.Module,
          optimizer: torch.optim.Optimizer, device: torch.device, fold, labtrans, a) -> tuple:
    """
    Main training loop.
    Returns the trained model, the best model weights, and a flag g indicating if an optimal model was saved.
    """
    model.to(device)

    # Additional ranking loss (ProgRnCLoss) to encourage correct ordering of risk
    loss_rnc_fn = ProgRnCLoss(temperature=2, label_diff='l1_vec', feature_sim='l2').to(device)

    # Learning rate scheduler: reduces lr every 50 epochs
    scheduler = StepLR(optimizer, step_size=50, gamma=0.1)

    pbar = trange(epochs, desc='Training', leave=True)

    best_loss = float('inf')
    best_weights = None
    g = False  # flag to indicate if best model was saved

    for epoch in pbar:
        model.train()
        loss_meter = AverageMeter()
        train_list_duration = []
        train_list_event = []

        for x_train, y_train in train_loader:
            y_train = [t.to(device) for t in y_train]

            # Move input to device
            if isinstance(x_train, torch.Tensor):
                x_train = x_train.to(device)
            elif isinstance(x_train, list):
                x_train = [t.to(device) for t in x_train]
            else:
                raise ValueError(f"x_train should be a tensor or a list of tensors (currently it is {type(x_train)})")

            embs, y_pred = model(x_train)

            optimizer.zero_grad()

            # Compute main NLL loss
            loss = loss_fn(y_pred, y_train[0].long(), y_train[1])
            # Add ranking loss if there are at least two events (to compute contrastive pairs)
            if sum(y_train[1].detach() == 1) > 2:
                loss_rnc = loss_rnc_fn(embs, y_train[0], y_train[1])
                loss = loss + loss_rnc * 0.2
            loss.backward()
            optimizer.step()

            loss_meter.update(val=loss.item(), n=len(x_train))
            # Store durations and events for AUC calculation during validation
            train_list_duration.append(y_train[2].detach().cpu().numpy())
            train_list_event.append(y_train[3].cpu().numpy())

        pbar.set_description(f"[epoch {epoch + 1:4}/{epochs}]")

        # Validation every `validation_epoch` epochs
        if (epoch + 1) % validation_epoch == 0:
            model.eval()
            val_out = validate(model, test_loader, device, loss_fn, labtrans=labtrans,
                               train_list_event=train_list_event, train_list_duration=train_list_duration)
            val_loss = val_out['loss']
            val_ci = val_out['ci_antolini']

            pbar.set_postfix_str(
                f" Training loss: {loss_meter.avg:.4f},"
                f" Validation loss: {val_loss:.4f},"
                f" Validation ci_antolini: {val_ci:.4f},"
                f" best loss :{best_loss: .4f}"
            )

            # Save best model based on validation loss
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                torch.save({'weights': best_weights},
                           save_weights + f'/model_fold_{fold}-{a}.pt')
                g = True  # mark that we saved a model

        scheduler.step()

    model.eval()
    return model, best_weights, g


def main() -> None:
    """
    Main entry point:
    - Loads clinical/survival data
    - Iterates over 5-fold cross-validation splits
    - Trains model and retrains up to 5 times if no best model is saved (g flag)
    """
    Survival_df = pd.read_csv(clinical_csv)
    case_ids, surv_time, vital_status = surv_times(Survival_df)
    clinical_f = clinical_feature(Survival_df)

    # Loop over 5 folds (predefined train/val/test splits)
    for fold in range(1, 6):
        # Read indices for current fold
        train_idx = list(open('./tools/{}/fold{}-train.txt'.format(use_year, fold), 'r').read().splitlines())
        val_idx = list(open('./tools/{}/fold{}-val.txt'.format(use_year, fold), 'r').read().splitlines())
        test_idx = list(open('./tools/{}/fold{}-test.txt'.format(use_year, fold), 'r').read().splitlines())
        train_idx = np.array(train_idx, dtype=np.int16)
        val_idx = np.array(val_idx, dtype=np.int16)
        test_idx = np.array(test_idx, dtype=np.int16)

        # Prepare data loaders and label transform
        train_dataloaders, val_dataloaders, test_dataloaders, labtrans = get_train_val_test_data(
            case_ids, surv_time, vital_status, clinical_f, train_idx, val_idx, test_idx, img_dir,
            batch_size, read_img=True, time_point=time_point
        )

        a = 0
        # Retry training up to 5 times if no best model was saved (g remains False)
        while True:
            # Build a fresh model for each attempt
            model = net.Build_model(clinical_f.shape[1], time_point, n_depth=4)
            # NLL loss for logistic hazard (discrete-time model)
            criterion = models.loss.NLLLogistiHazardLoss().to(device)

            # Optimizer: Adam with weight decay
            optimizer_name = getattr(torch.optim, 'Adam')
            optimizer = optimizer_name(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

            # Train; returns model, best weights, and flag g
            *_, g = train(train_dataloaders, val_dataloaders, test_dataloaders, model, criterion, optimizer, device, fold, labtrans, a)

            if g:
                break  # Successfully saved a model, stop retrying
            if a >= 4:
                break  # Maximum retries reached
            a += 1
            print('Again')


if __name__ == "__main__":
    # Configuration
    use_year = '23'
    time_point = 15  # Number of discrete time intervals for MTLR
    clinical_csv = './data/Clinical+Peritumoral/merged_{}.csv'.format(use_year)
    img_dir = './data/img/dataset_{}'.format(use_year)
    save_weights = './weights-{}-ours'.format(use_year)
    os.makedirs(save_weights, exist_ok=True)

    # Hyperparameters
    batch_size = 64
    epochs = 50
    validation_epoch = 1
    learning_rate = 1e-2
    weight_decay = 5e-3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    main()