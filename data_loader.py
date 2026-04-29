import SimpleITK
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import scale
from sklearn_pandas import DataFrameMapper
import torch.utils.data as data
from sklearn.model_selection import StratifiedShuffleSplit
from pycox.models import MTLR
from sklearn.preprocessing import StandardScaler


def normalize(img):
    """
    Min-max normalization to [0, 1] with a small epsilon to avoid division by zero.
    """
    img -= np.min(img)
    img = img / (np.max(img) + 1e-3)
    return img


def split_data_for_cv(Survival_df, n_splits=3, train_size=0.7, val_size=0.1, test_size=0.2):
    """
    Generate stratified cross-validation splits.
    First splits off the test set, then splits the remainder into train and val.

    Parameters:
        Survival_df: DataFrame containing at least 'vital_status'
        n_splits: number of cross-validation folds
        train_size, val_size, test_size: fractions

    Yields:
        (train_idx, val_idx, test_idx) for each fold
    """
    assert np.isclose(train_size + val_size + test_size, 1.0), "Proportions must sum to 1"

    labels = Survival_df['vital_status'].values

    # First split: separate test set
    sss1 = StratifiedShuffleSplit(n_splits=n_splits, train_size=test_size, random_state=42)

    # Calculate the validation ratio within the train+val pool
    val_ratio = val_size / (val_size + train_size)

    for test_idx, temp_idx in sss1.split(np.zeros_like(labels), labels):
        temp_labels = labels[temp_idx]
        # Second split: train / val within the temporary pool
        sss2 = StratifiedShuffleSplit(n_splits=1, train_size=val_ratio, random_state=42)

        val_idx, train_idx = next(sss2.split(np.zeros_like(temp_labels), temp_labels))

        # Map indices back to original DataFrame indices
        val_idx = temp_idx[val_idx]
        train_idx = temp_idx[train_idx]

        yield train_idx, val_idx, test_idx


def surv_times(Survival_df):
    """
    Extract case IDs, survival times (days), and vital status from the DataFrame.
    Returns:
        case_ids, surv_time (int), vital_status (int)
    """
    n_get_target = lambda Survival_df: (Survival_df['case_id'],
                                        Survival_df['vital_days_after_surgery'].values.astype(int),
                                        Survival_df['vital_status'].values.astype(int))
    raw_target = n_get_target(Survival_df)
    return raw_target


def clinical_feature(Survival_df):
    """
    Standardize all clinical columns (from the 4th column onwards) and return
    a float32 feature matrix using DataFrameMapper.
    """
    # cols_standardize = list(Survival_df.keys()[3:23])  # Original subset
    cols_standardize = list(Survival_df.keys()[3:])
    standardize = [([col], StandardScaler()) for col in cols_standardize]
    x_mapper = DataFrameMapper(standardize)
    fe = x_mapper.fit_transform(Survival_df).astype('float32')
    return fe


class Dataset(data.Dataset):
    """
    Custom Dataset for loading imaging (NIfTI) and clinical data.

    data_files: list containing [time_t, status_t, raw_time, raw_status, clinical, case_ids]
    paths: directory containing patient subfolders with 'imaging.nii.gz'
    read_img: whether to read the actual image or return a zero placeholder
    """
    def __init__(self, data_files, paths, read_img):
        self.path = paths
        self.read_img = read_img
        self.data_files = data_files.copy()
        # Ensure case IDs are a numpy array for easy indexing
        self.data_files[-1] = np.array(self.data_files[-1])

    def __getitem__(self, item):
        # Load image or create dummy
        if self.read_img:
            img = SimpleITK.ReadImage(self.path + '/' + self.data_files[-1][item] + '/imaging.nii.gz')
            img = SimpleITK.GetArrayFromImage(img)
            img = normalize(img)[None]  # add channel dimension
            img = torch.from_numpy(img).type(torch.FloatTensor)
        else:
            img = np.zeros(shape=(1,))
            img = torch.from_numpy(img).type(torch.FloatTensor)

        # Clinical features (already standardized)
        clinical_f = self.data_files[-2][item]
        clinical_f = torch.from_numpy(clinical_f).type(torch.FloatTensor)

        # MTLR transformed time (discretized)
        t = self.data_files[0][item]
        t = torch.tensor(t).type(torch.FloatTensor)
        # MTLR transformed event (for logistic hazard)
        event = self.data_files[1][item]
        event = torch.tensor(event).type(torch.FloatTensor)

        # Original continuous time
        time = self.data_files[2][item]
        time = torch.tensor(time).type(torch.FloatTensor)
        # Original status
        status = self.data_files[3][item]
        status = torch.tensor(status).type(torch.FloatTensor)

        return [img, clinical_f], [t, event, time, status]

    def __len__(self):
        return len(self.data_files[-1])