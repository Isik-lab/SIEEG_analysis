import inspect
from tqdm import tqdm 
import numpy as np
import pandas as pd
from src import stats
import gc
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import make_scorer
import torch 
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import SelectKBest, f_regression
from deepjuice.alignment import TorchRidgeGCV
from src.pca import PCA
from himalaya.ridge import GroupRidgeCV
from himalaya.backend import set_backend
from src.tools import to_torch
from kneed import KneeLocator
from sklearn.decomposition import PCA as sklearn_PCA


def T_torch(tensor):
    return torch.transpose(tensor, dim0=0, dim1=1)


def correlation_scorer(y_true, y_pred):
    """correlation_scorer

    Args:
        y_true (numpy.ndarray): 1d np vector from the actual data
        y_pred (numpy.ndarray): 1d np vector of predicted values

    Returns:
        numpy.ndarray: Pearson correlation between y_true and y_pred
    """
    return stats.corr(y_true, y_pred)


def train_test_split(behavior, neurals, behavior_categories=None):
    """split the data into train and test sets based on the simulus data

    Args:
        behavior (pandas.core.frame.DataFrame): ratings for each of the features with info about train/test split
        neurals (dictionary of pandas.core.frame.DataFrame or numpy.ndarray): ratings for each of the features with info about train/test split
        behavior_categories (dictionary, optional): dictionary that maps behavioral categories to columns in behavior. Default is None

    Returns:
        out (dictionary): returns a dictionary of the data that has been separated
    """
    def split(neural, train_idx, test_idx):
        if type(neural) is pd.core.frame.DataFrame: 
            return neural.iloc[train_idx].to_numpy(), neural.iloc[test_idx].to_numpy()
        else:
            return neural[train_idx], neural[test_idx]
        

    train_idx = behavior.loc[behavior['stimulus_set'] == 'train'].index
    test_idx = behavior.loc[behavior['stimulus_set'] == 'test'].index

    train = {}
    test = {}
    for key, neural in neurals.items():
        if type(neural) == dict:
            train[key], test[key] = {}, {}
            for inner_key, inner_neural in neural.items():
                train[key][inner_key], test[key][inner_key] = split(inner_neural, train_idx, test_idx)
        else:
            train[key], test[key] = split(neural, train_idx, test_idx)

    if behavior_categories is None:
        cols = [col for col in behavior.columns if 'rating-' in col]
        train['behavior'] = behavior.iloc[train_idx][cols].to_numpy()
        test['behavior'] = behavior.iloc[test_idx][cols].to_numpy()
    else:
        for key, cols in behavior_categories.items(): 
            train[key] = behavior.iloc[train_idx][cols].to_numpy()
            test[key] = behavior.iloc[test_idx][cols].to_numpy()
    return train, test


def feature_scaler(train, test=None, dim=0, device='cpu'):
    """Calculate the mean and std of the train set. 
    Normalize the train and test by this mean and std. 
    If the input is a numpy array, it is converted to a torch tensor to perform normalization. 

    Args:
        train (torch.Tensor or np.ndarray): 1 or 2D tensor of samples x features (or reversed).
                                            If np.ndarray, output will be a torch tensor. 
        test (torch.Tensor or np.ndarray): 1 or 2D tensor of samples x features (or reversed).
                                            If np.ndarray, output will be a torch tensor. 
        dim (int, optional): The dimension over which to calculate the mean and std. Defaults to 0.
        device (str, optional): whether on cpu or cuda. Default is cpu.

    Returns:
        train_scored (torch.Tensor): 1 or 2D tensor of samples x features normalized by train mean and std
        test_scored (torch.Tensor): 1 or 2D tensor of samples x features normalized by train mean and std
    """
    if type(train) == np.ndarray:
        # If the input is a numpy array, first convert to torch tensor
        [train] = to_torch([train], device=device)

    if (test is not None) and (type(test) == np.ndarray):
        [test] = to_torch([test], device=device)

    # First make sure that there are no features that are the same for all videos.
    # If there are, remove those features from the train and test data. 
    if train.ndim > 1: 
        idx = torch.squeeze(torch.std(train, dim=dim).nonzero())
        train_ = train[:, idx].to(torch.float64)
        if test is not None: 
            test_ = test[:, idx].to(torch.float64)

        # Calculate the mean and std of the modified train data
        train_mean = torch.mean(train_, dim=dim, keepdim=True)
        train_std = torch.std(train_, dim=dim, keepdim=True)
    else:
        train_ = torch.clone(train).to(torch.float64)
        if test is not None:
            test_ = torch.clone(test).to(torch.float64)
        train_mean = torch.mean(train)
        train_std = torch.std(train)

    train_normed = (train_-train_mean)/train_std
    if test is not None: 
        return train_normed, (test_-train_mean)/train_std
    else:
        return train_normed


def preprocess(X_train, X_test, y_train, y_test):
    """scales X_train, X_test, y_train, y_test inplace 

    Args:
        X_train (numpy.ndarray): 2D np array of samples x features (or reversed)
        X_test (numpy.ndarray): 2D np array of samples x features (or reversed)
        y_train (numpy.ndarray): 2D np array of samples x features (or reversed)
        y_test (numpy.ndarray): 2D np array of samples x features (or reversed)

    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test = feature_scaler(X_train, X_test)   
    y_train, y_test = feature_scaler(y_train, y_test)   
    return X_train, X_test, y_train, y_test


def pca_rotation(X_train, X_test, groups=None, n_components=None):
    """_summary_

    Args:
        X_train (torch.Tensor): X training data
        X_test (torch.Tensor): X test data
        groups (numpy.array, optional ): if not None a 1D np.array with length equal to dim 1 of 
                                         X_train and X_test that defines the groups of the features
                                         Default is None
        n_components: number of components to keeep from PCA

    Returns:
        X_train_rotated (torch.Tensor): rotated X train within group
        X_test_rotated (torch.Tensor): rotated X test based on components from X train within group
    """
    if groups is not None:
        X_train_, X_test_, groups_ = [], [], []
        for group in torch.unique(groups): 
            idx = groups == group #Get # of features 

            # In the regression, the # of features needs to differ from the # of samples
            # So this identifies the elbow if necessary with first PCA
            if n_components is None: 
                if torch.sum(idx) > X_train.size()[0]: 
                    pca = PCA()
                    pca.fit(X_train[:, idx])
                    ev_ratio = pca.explained_variance_ratio_
                    kneedle = KneeLocator(np.arange(len(ev_ratio))+1, ev_ratio,
                                        curve="convex", direction="decreasing",
                                        interp_method="polynomial")
                    n_components = kneedle.knee
                else:
                    n_components = int(torch.sum(idx))

            pca = PCA(n_components=n_components)
            X_train_.append(pca.fit_transform(X_train[:, idx]))
            X_test_.append(pca.transform(X_test[:, idx]))
            groups_.append(torch.ones(n_components)*group)
        return torch.cat(X_train_, dim=1), torch.cat(X_test_, dim=1), torch.cat(groups_)
    else:
        if n_components is None: 
            if X_train.size()[0] < X_train.size()[1]: 
                pca = PCA()
                pca.fit(X_train)
                ev_ratio = pca.explained_variance_ratio_
                kneedle = KneeLocator(np.arange(len(ev_ratio))+1, ev_ratio,
                                        curve="convex", direction="decreasing",
                                        interp_method="polynomial")
                n_components = kneedle.knee
            else:
                n_components = X_train.size()[1]

        pca = PCA(n_components=n_components)
        return pca.fit_transform(X_train), pca.transform(X_test), groups


def regression_model(method_name, X_train, y_train, X_test, **kwargs):
    method_dict = {
        'ols': ols,
        'ridge': ridge,
        'banded_ridge': banded_ridge
    }
    
    if method_name not in method_dict:
        raise ValueError(f"Unknown method name: {method_name}")
    regression_function = method_dict[method_name]

    # Filter kwargs to include only those that the function accepts
    params = inspect.signature(regression_function).parameters
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in params}
    
    return regression_function(X_train, y_train, X_test, **filtered_kwargs)


def banded_ridge(X_train, y_train, X_test, groups,
                 alpha_start=-2, alpha_stop=5,
                 device='cuda', rotate_x=True,
                 return_alpha=False, return_betas=False):
    """Use himalaya GroupRidgeCV to perform the regression 
    and predict the response in the held out data

    Args:
        X_train (torch.Tensor): training X data
        y_train (torch.Tensor): training y data
        X_test (torch.Tensor): testing X data
        alpha_start (int, optional): smallest power for alpha. Defaults to -2.
        alpha_stop (int, optional): largest power for alpha. Defaults to 5.
        device (str, optional): device location of tensors. Defaults to 'cuda'.
        rotate_x (bool, optional): rotate X using PCA prior to fitting regression
        return_alpha (bool, optional): return fitted alphas. Defaults to False.
        return_betas (bool, optional): return beta coefficients. Defaults to False.
    
    Returns: 
        y_hat (torch.Tensor): predicted y values
    """
    if device == 'cpu':
        backend = set_backend("torch")
    else:
        backend = set_backend("torch_cuda")

    alphas = np.logspace(alpha_start, alpha_stop, num=(alpha_stop-alpha_start)+1)

    if rotate_x:
        X_train, X_test, groups = pca_rotation(X_train, X_test, groups)
        print(f'X Size after rotation = {X_train.size()}')

    pipe = GroupRidgeCV(groups=groups,
                        solver_params={'alphas': alphas},
                        fit_intercept=False)
    pipe.fit(X_train, y_train)
    out = {'yhat': pipe.predict(X_test)}

    if return_alpha:
        out['alpha'] = pipe.best_alphas_
    if return_betas:
        out['betas'] = pipe.coef_
    return out


def ridge(X, y,
          X_test=None, groups=None, 
          alpha_start=-2, alpha_stop=5,
          scoring='pearsonr', device='cuda',
          n_components=None,
          rotate_x=False, return_alpha=False, return_betas=False):
    """Use deepjuice TorchRidgeGCV to perform the regression 
    and predict the response in the held out data

    Args:
        X_train (torch.Tensor): training X data
        y_train (torch.Tensor): training y data
        X_test (torch.Tensor): testing X data
        groups (torch.Tensor): defines groups for performing PCA rotation
        alpha_start (int, optional): smallest power for alpha. Defaults to -2.
        alpha_stop (int, optional): largest power for alpha. Defaults to 5.
        scoring (str, optional): type of scoring function. Defaults to 'pearsonr'.
        device (str, optional): device location of tensors. Defaults to 'cuda'.
        rotate_x (bool, optional): rotate X using PCA prior to fitting regression
        return_alpha (bool, optional): return fitted alphas. Defaults to False.
        return_betas (bool, optional): return beta coefficients. Defaults to False.
        n_components (int, optional): define the number of components to use in PCA. Defaults to None. 
    
    Returns: 
        y_hat (torch.Tensor): predicted y values
    """
    if rotate_x and X_test is not None:
        X, X_test, _ = pca_rotation(X, X_test, groups, n_components)

    pipe = TorchRidgeGCV(alphas=np.logspace(alpha_start, alpha_stop),
                        alpha_per_target=True,
                        device=device,
                        scale_X=False,
                        fit_intercept=False,
                        scoring=scoring)
    pipe.fit(X, y)

    out = dict()
    if X_test is not None: 
        out['yhat'] = pipe.predict(X_test)
    if return_alpha:
        out['alpha'] = pipe.alpha_
    if return_betas:
        out['betas'] = pipe.coef_.T
    return out


def ridge_gcv_batched(X_train, y_train, X_test, alphas, scoring='r2', return_coef=False):
    """Ridge regression with an unpenalized intercept, fit independently for a
    batch of datasets, with the penalty chosen per batch and target by efficient
    leave-one-out CV. With scoring='r2' this matches scikit-learn's
    RidgeCV(fit_intercept=True, alpha_per_target=True) (LOO squared error), as in
    the corrected ridge of the video_sentence_analysis project. DeepJuice's
    TorchRidgeCV instead picked alpha by the LOO Pearson r, which ignores scale.

    X and y are centered on the training data (the intercept). One thin SVD per
    batch, Xc = U S V^T, then every alpha costs only elementwise work:
        hat matrix      H = U diag(s^2 / (s^2 + a)) U^T + 11^T / n
        LOO residual    e_i = (y_i - (Hy)_i) / (1 - H_ii)
        coefficients    b = V diag(s / (s^2 + a)) U^T yc
    Zero singular values get zero weight, so rank deficiency is harmless.

    Args:
        X_train (np.ndarray): (batch, n_train, n_features), e.g. one batch per time point
        y_train (np.ndarray): (n_train, n_targets), shared across the batch
        X_test (np.ndarray): (batch, n_test, n_features)
        alphas (np.ndarray): candidate penalties
        scoring (str): 'r2' chooses the alpha with the lowest LOO squared error
            (= highest LOO R^2); 'pearsonr' the highest LOO Pearson r
            (what deepjuice TorchRidgeGCV did with scoring='pearsonr').

        return_coef (bool): also return the fitted weights

    Returns:
        yhat (np.ndarray): (batch, n_test, n_targets) test predictions
        best_alpha (np.ndarray): (batch, n_targets) chosen penalties
        coef (np.ndarray, only with return_coef): (batch, n_features, n_targets)
            weights at the chosen penalty, in the units of the X and y given
    """
    n = X_train.shape[1]
    x_mean = X_train.mean(axis=1, keepdims=True)              # (B,1,p)
    y_mean = y_train.mean(axis=0, keepdims=True)              # (1,t)
    X_train = X_train - x_mean
    X_test = X_test - x_mean
    y_train = y_train - y_mean
    U, s, Vt = np.linalg.svd(X_train, full_matrices=False)  # U (B,n,k) s (B,k) Vt (B,k,p)
    UTy = np.einsum('bnk,nt->bkt', U, y_train)                # (B,k,t)
    s2 = s ** 2
    best_score = np.full((X_train.shape[0], y_train.shape[1]), -np.inf)
    best_alpha = np.zeros_like(best_score)
    yhat = np.zeros((X_test.shape[0], X_test.shape[1], y_train.shape[1]))
    best_coef = np.zeros((X_train.shape[0], X_train.shape[2], y_train.shape[1]))
    for alpha in alphas:
        f = s2 / (s2 + alpha)                                  # shrinkage per component
        Hy = np.einsum('bnk,bkt->bnt', U, f[:, :, None] * UTy)
        h = np.einsum('bnk,bk->bn', U ** 2, f) + 1 / n         # diag of hat matrix (+ intercept)
        loo_pred = y_train - (y_train - Hy) / (1 - h)[:, :, None]
        if scoring == 'r2':
            score = -((y_train - loo_pred) ** 2).sum(axis=1)
        elif scoring == 'pearsonr':
            score = stats.batched_pearsonr(np.broadcast_to(y_train, loo_pred.shape), loo_pred)
        else:
            raise ValueError(f'Unknown scoring: {scoring}')
        better = score > best_score
        if better.any():
            coef = np.einsum('bkp,bkt->bpt', Vt, (s / (s2 + alpha))[:, :, None] * UTy)
            pred = np.einsum('bnp,bpt->bnt', X_test, coef)
            yhat = np.where(better[:, None, :], pred, yhat)
            best_coef = np.where(better[:, None, :], coef, best_coef)
            best_score = np.where(better, score, best_score)
            best_alpha = np.where(better, alpha, best_alpha)
    if return_coef:
        return yhat + y_mean, best_alpha, best_coef
    return yhat + y_mean, best_alpha


def ridge_gcv_torch(X_train, y_train, X_test, alphas, device='cpu', chunk=50000):
    """ridge_gcv_batched (scoring='r2') for one batch, in torch and chunked over
    targets: the same model (centering for the intercept, alpha per target by
    leave-one-out squared error, strict > on ties), for many targets on a GPU.

    Args:
        X_train (np.ndarray): (n_train, n_features)
        y_train (np.ndarray): (n_train, n_targets)
        X_test (np.ndarray): (n_test, n_features)

    Returns:
        yhat (np.ndarray): (n_test, n_targets); best_alpha (np.ndarray): (n_targets,)
    """
    dt = torch.float64
    to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
    n = X_train.shape[0]
    x_mean = X_train.mean(axis=0, keepdims=True)
    U, s, Vt = torch.linalg.svd(to(X_train - x_mean), full_matrices=False)
    XV = to(X_test - x_mean) @ Vt.T
    U2, s2 = U ** 2, s ** 2
    yhat = np.zeros((X_test.shape[0], y_train.shape[1]))
    best_alpha = np.zeros(y_train.shape[1])
    for a in range(0, y_train.shape[1], chunk):
        y = to(y_train[:, a:a + chunk])
        y_mean = y.mean(0, keepdim=True)
        UTy = U.T @ (y - y_mean)
        best = torch.full((y.shape[1],), -torch.inf, dtype=dt, device=device)
        pred_best = torch.zeros((XV.shape[0], y.shape[1]), dtype=dt, device=device)
        alpha_best = torch.zeros(y.shape[1], dtype=dt, device=device)
        for alpha in alphas:
            f = s2 / (s2 + alpha)
            h = U2 @ f + 1 / n
            resid = ((y - y_mean) - U @ (f[:, None] * UTy)) / (1 - h)[:, None]
            sc = -(resid ** 2).sum(0)
            better = sc > best
            if better.any():
                pred = XV @ ((s / (s2 + alpha))[:, None] * UTy)
                pred_best = torch.where(better[None], pred, pred_best)
                alpha_best = torch.where(better, torch.as_tensor(alpha, dtype=dt, device=device), alpha_best)
                best = torch.where(better, sc, best)
        yhat[:, a:a + chunk] = (pred_best + y_mean).cpu().numpy()
        best_alpha[a:a + chunk] = alpha_best.cpu().numpy()
    return yhat, best_alpha


def ridge_gcv_permuted(X_train, y_train, X_test, y_test, alphas, perms,
                       score='r2', device='cpu', chunk=1000, dtype='float64'):
    """Permutation null that refits the model: for each permutation, the training
    targets are shuffled across training stimuli (breaking the X-y pairing), the
    whole ridge procedure is rerun (centering, leave-one-out alpha choice per
    target, fit), and the held-out predictions are scored against the real test
    targets. Same model as ridge_gcv_batched, which is the identity permutation.

    A shuffle only reorders y, so each batch's SVD is computed once and every
    permutation is just more columns of y.

    Args:
        X_train (np.ndarray): (batch, n_train, n_features)
        y_train (np.ndarray): (n_train, n_targets)
        X_test (np.ndarray): (batch, n_test, n_features)
        y_test (np.ndarray): (n_test, n_targets)
        alphas (np.ndarray): candidate penalties
        perms (np.ndarray): (n_perm, n_train) row orders; the same for every batch
            (needed for cluster correction across time points)
        score (str): 'r2' or 'pearsonr' (also used for the alpha choice)
        device (str): torch device
        chunk (int): permutations processed together (memory/speed trade-off)
        dtype (str): 'float64' (default) or 'float32' for the permutation fits

    Returns:
        null (np.ndarray): (batch, n_targets, n_perm) test scores of the refit models
    """
    import torch
    dt = getattr(torch, dtype)   # float64 by default; float32 is faster on GPUs
    to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
    n, n_tgt = y_train.shape
    y_mean = y_train.mean(axis=0, keepdims=True)
    Yc = to(y_train - y_mean)
    Yte = to(y_test)
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum(0)                       # (t,)
    perms_t = torch.as_tensor(perms, device=device)
    n_perm = len(perms)
    null = np.zeros((X_train.shape[0], n_tgt, n_perm), dtype=np.float32)
    for b in range(X_train.shape[0]):
        x_mean = X_train[b].mean(axis=0, keepdims=True)
        U, s, Vt = torch.linalg.svd(to(X_train[b] - x_mean), full_matrices=False)
        Xte = to(X_test[b] - x_mean)
        XV = Xte @ Vt.T                                              # (m,k)
        U2 = U ** 2
        s2 = s ** 2
        for start in range(0, n_perm, chunk):
            P = perms_t[start:start + chunk]
            Yp = Yc[P].permute(1, 0, 2).reshape(n, -1)               # (n, p*t), cols (perm, target)
            UTY = U.T @ Yp                                           # (k, C)
            best = torch.full((Yp.shape[1],), -torch.inf, dtype=dt, device=device)
            yhat = torch.zeros((Xte.shape[0], Yp.shape[1]), dtype=dt, device=device)
            for alpha in alphas:
                f = s2 / (s2 + alpha)
                h = U2 @ f + 1 / n                                   # (n,)
                resid = (Yp - U @ (f[:, None] * UTY)) / (1 - h)[:, None]
                if score == 'r2':
                    sc = -(resid ** 2).sum(0)
                else:
                    loo = Yp - resid
                    lc = loo - loo.mean(0)
                    yc_ = Yp - Yp.mean(0)
                    sc = (lc * yc_).sum(0) / torch.sqrt((lc ** 2).sum(0) * (yc_ ** 2).sum(0))
                better = sc > best
                if better.any():
                    pred = XV @ ((s / (s2 + alpha))[:, None] * UTY)  # (m, C)
                    yhat = torch.where(better[None], pred, yhat)
                    best = torch.where(better, sc, best)
            yhat = (yhat + to(y_mean).repeat(1, len(P))).reshape(-1, len(P), n_tgt)  # (m, p, t)
            if score == 'r2':
                val = 1 - ((Yte[:, None, :] - yhat) ** 2).sum(0) / ss_tot
            else:
                yc_ = Yte - Yte.mean(0)
                pc = yhat - yhat.mean(0)
                val = (yc_[:, None] * pc).sum(0) / torch.sqrt((yc_ ** 2).sum(0) * (pc ** 2).sum(0))
            null[b, :, start:start + len(P)] = val.T.cpu().numpy()
    return null


def ols(X_train, y_train, X_test, rotate_x=True):
    """
    Fits an ordinary least squares regression model using torch.linalg.lstsq
    without an intercept and generates test predictions.
    
    Parameters:
    X_train (torch.Tensor): Training data features of shape (n_samples, n_features)
    y_train (torch.Tensor): Training data targets of shape (n_samples, n_targets)
    X_test (torch.Tensor): Test data features of shape (m_samples, n_features)
    rotate_x (bool, optional): rotate X using PCA prior to fitting regression
    
    Returns:
    torch.Tensor: Predictions for the test data of shape (m_samples, n_targets)
    """
    # Concatenate lists of tensors if needed
    if isinstance(X_train, list):
        X_train = torch.cat(X_train, dim=0)
    if isinstance(X_test, list):
        X_test = torch.cat(X_test, dim=0)

    if rotate_x:
        X_train, X_test, _ = pca_rotation(X_train, X_test)
    
    coeffs = torch.linalg.lstsq(X_train, y_train).solution
    y_pred = X_test @ coeffs
    return {'yhat': y_pred.squeeze()}


# def eeg_feature_decoding(neural_df, feature_df,
#                           features, channels):
#     """
#         inputs:
#             neural_df: pd.DataFrame of the EEG data in long format
#             feature_df: pd.DataFrame of videos by the annotated features
#             features: list of the features to predict in desired categorical order
#             channels: a list of channels present in the EEG data.
#                 This can vary between participants depending on preprocessing. 
#         output:
#             results: pd.DataFrame containing the Ridge results for each feature at each time point
#     """
#     # initialize pipe and kfold splitter
#     scorer = make_scorer(correlation_scorer, greater_is_better=True)
#     pipe = Pipeline([
#         ('scale', StandardScaler()),
#         ('rcv', RidgeCV(
#             fit_intercept=False,
#             alphas=[10.**power for power in np.arange(-5, 2)],
#             alpha_per_target=True,
#             scoring=scorer
#         ))
#     ])
#     results = []
#     time_groups = neural_df.groupby('time')
#     iterator = tqdm(time_groups, desc='Time')
#     for time, time_df in iterator:
#         # Split the data into train and test sets
#         X = {'train': time_df.loc[time_df.stimulus_set == 'train', channels].to_numpy(),
#              'test': time_df.loc[time_df.stimulus_set == 'test', channels].to_numpy()}
#         y = {'train': feature_df.loc[feature_df.stimulus_set == 'train', features].to_numpy(),
#              'test': feature_df.loc[feature_df.stimulus_set == 'test', features].to_numpy()}
#         # Perform the regression
#         pipe.fit(X['train'], y['train'])
#         y_hat = pipe.predict(X['test'])
#         # Compute significance and variance
#         r2s = stats.sign_square(stats.corr2d(y_hat, y['test']))
#         r2s_null = stats.perm(y_hat, y['test'], verbose=False)
#         r2s_var = stats.bootstrap(y_hat, y['test'], verbose=False)
#         # Append to the results
#         for feature, r2, r2_null, r2_var in zip(features, r2s, r2s_null.T, r2s_var.T): 
#             results.append([time, feature, r2, r2_null, r2_var])
#     # Turn list into dataframe with feature data as categorical
#     results = pd.DataFrame(results, columns=['time', 'feature', 'r2', 'r2_null', 'r2_var'])
#     cat_type = pd.CategoricalDtype(categories=features, ordered=True)
#     results['feature'] = results.feature.astype(cat_type)
#     return results

# def eeg_fmri_decoding(neural_df, benchmark, sid, 
#                       channels, feature_categories,
#                       device, out_file_prefix,
#                       verbose=True, scale_y=True,
#                       save_whole_brain=False,
#                       perform_sig_testing=True, 
#                       run_shared_variance=False,
#                       alphas=[10.**power for power in np.arange(-5, 2)]):
    
#     # get fmri in right format and then send to the gpu
#     inds = {'train': benchmark.stimulus_data.loc[benchmark.stimulus_data.stimulus_set == 'train'].reset_index()['index'], 
#             'test': benchmark.stimulus_data.loc[benchmark.stimulus_data.stimulus_set == 'test'].reset_index()['index']}
#     video_list = {'train': benchmark.stimulus_data.loc[inds['train'], 'video_name'].tolist(),
#                   'test': benchmark.stimulus_data.loc[inds['test'], 'video_name'].tolist()}
#     y = {'train': torch.from_numpy(benchmark.response_data.to_numpy().T[inds['train']]).to(torch.float32).to(device),
#          'test': torch.from_numpy(benchmark.response_data.to_numpy().T[inds['test']]).to(torch.float32).to(device)}
#     if scale_y: 
#         y['train'], y['test'] = feature_scaler(y['train'], y['test'])
#     rois = benchmark.metadata.roi_name.unique().tolist()
#     rois.remove('none')
#     print(rois)
#     roi_bool_idx = benchmark.metadata.roi_name != 'none'

#     # Define pipe 
#     pipe = TorchRidgeGCV(alphas=alphas, alpha_per_target=True,
#                     device=device, scale_X=False)

#     # Time iterator                
#     if verbose:
#         time_iterator = tqdm(neural_df.groupby('time'), desc='Time')
#     else:
#         time_iterator = neural_df.groupby('time')
#     # Time loop
#     category = 'none'
#     out = []
#     for i_time, (time, time_df) in enumerate(time_iterator):
#         time_df = time_df[channels+['video_name']].set_index('video_name')
#         # initialize pipe and kfold splitter
#         time_ind = str(i_time).zfill(3)
#         # Devide EEG time point into train and test, organize by fMRI, and send to the GPU
#         X = {}
#         statistics = {}
#         for stim_set in ['train', 'test']: 
#             set_arr = time_df.loc[video_list[stim_set]].to_numpy()
#             X[stim_set] = torch.from_numpy(set_arr).to(torch.float32).to(device)
#         X['train'], X['test'] = feature_scaler(X['train'], X['test'])

#         pipe.fit(X['train'], y['train'])
#         y_hat = pipe.predict(X['test'])
#         statistics['r2'] = stats.sign_square(stats.corr2d_gpu(y_hat, y['test'])).cpu().detach().numpy()

#         if save_whole_brain and (-.1 < time) and (time < .25):
#             # Put the results in each voxel in a dataframe
#             whole_brain_results = benchmark.metadata.copy()
#             whole_brain_results['time'] = time
#             whole_brain_results['eeg_sid'] = sid
#             whole_brain_results['feature_category'] = category
#             whole_brain_results['r2'] = statistics['r2']
#             pd.DataFrame(whole_brain_results).to_csv(f'{out_file_prefix}_time-{time_ind}_category-{category}_whole-brain-decoding.csv.gz', index=False)

#         # perform the significance testing in the eeg data only on the first category loop
#         if perform_sig_testing: 
#             statistics['r2_null'] = np.ones((len(roi_bool_idx), 5000))*np.nan
#             statistics['r2_var'] = np.ones((len(roi_bool_idx), 5000))*np.nan
#             statistics['r2_null'][roi_bool_idx] = stats.perm_gpu(y_hat[:, roi_bool_idx],
#                                                                  y['test'][:, roi_bool_idx],
#                                                                  verbose=False).cpu().detach().numpy().T
#             statistics['r2_var'][roi_bool_idx] = stats.bootstrap_gpu(y_hat[:, roi_bool_idx],
#                                                                      y['test'][:, roi_bool_idx],
#                                                                      verbose=False).cpu().detach().numpy().T

#         for fmri_sid in benchmark.metadata.subj_id.unique(): 
#             for roi in rois:
#                 bool_idx = (benchmark.metadata.roi_name == roi) & (benchmark.metadata.subj_id == fmri_sid)
#                 cur = {'fmri_sid': fmri_sid, 'time': time, 
#                         'roi': roi, 'regression_type': 'eeg',
#                         'category': category,
#                         'r2': statistics['r2'][bool_idx].mean()}
#                 if perform_sig_testing:
#                     cur['r2_null'] = statistics['r2_null'][bool_idx].mean(axis=0)
#                     cur['r2_var'] = statistics['r2_var'][bool_idx].mean(axis=0),
#                 out.append(cur)

#     if run_shared_variance: 
#         if verbose:
#             feature_iterator = tqdm(enumerate(feature_categories.items()),
#                                             total=len(feature_categories),
#                                             desc='Categories', leave=True)
#         else:
#             feature_iterator = feature_categories
#         # Feature category loop
#         for i_cat, (category, feature_list) in feature_iterator:
#             X = {'features': {}}
#             for stim_set in ['train', 'test']: 
#                 arr = benchmark.stimulus_data.iloc[inds[stim_set]][feature_list].to_numpy()
#                 X['features'][stim_set] = torch.from_numpy(arr).to(torch.float32).to(device)
#             X['features']['train'], X['features']['test'] = feature_scaler(X['features']['train'], X['features']['test'])

#             # Compute the regression for the features
#             pipe = TorchRidgeGCV(alphas=alphas, alpha_per_target=True,
#                                 device=device, scale_X=False)
#             pipe.fit(X['features']['train'], y['train'])

#             # Make the prediction and store in a dict 
#             y_hat = {'features': pipe.predict(X['features']['test'])}

#             # Score the prediction and store in a dict
#             statistics = {'r2': {}, 'r2_null': {}, 'r2_var': {}}
#             statistics['r2']['features'] = stats.sign_square(stats.corr2d_gpu(y_hat['features'],
#                                                                               y['test'])).cpu().detach().numpy()

#             if verbose:
#                 time_iterator = tqdm(neural_df.groupby('time'), desc='Time')
#             else:
#                 time_iterator = neural_df.groupby('time')
#             # Time loop
#             for i_time, (time, time_df) in enumerate(time_iterator):
#                 time_df = time_df[channels+['video_name']].set_index('video_name')
#                 # initialize pipe and kfold splitter
#                 time_ind = str(i_time).zfill(3)

#                 # Devide EEG time point into train and test, organize by fMRI, and send to the GPU
#                 X['eeg'] = {}
#                 for stim_set in ['train', 'test']: 
#                     set_arr = time_df.loc[video_list[stim_set]].to_numpy()
#                     X['eeg'][stim_set] = torch.from_numpy(set_arr).to(torch.float32).to(device)
#                 X['eeg']['train'], X['eeg']['test'] = feature_scaler(X['eeg']['train'], X['eeg']['test'])

#                 # Create also the values for the combination of the EEG and feature data
#                 X['full'] = {}
#                 for stim_set in ['train', 'test']: 
#                     X['full'][stim_set] = torch.cat([X['eeg'][stim_set], X['features'][stim_set]], dim=1)

#                 # Fit and score the regression for EEG and full model
#                 for regression_type in ['eeg', 'full']: 
#                     pipe.fit(X[regression_type]['train'], y['train']) 
#                     y_hat[regression_type] = pipe.predict(X[regression_type]['test'])
#                     r2 = stats.sign_square(stats.corr2d_gpu(y_hat[regression_type], y['test']))
#                     statistics['r2'][regression_type] = r2.cpu().detach().numpy()

#                 # Calculate the shared variance between EEG, fMRI, and the features
#                 statistics['r2']['shared'] = statistics['r2']['eeg'] + statistics['r2']['features'] - statistics['r2']['full']

#                 if save_whole_brain and (-.1 < time) and (time < .25):
#                     # Put the results in each voxel in a dataframe
#                     whole_brain_results = benchmark.metadata.copy()
#                     whole_brain_results['time'] = time
#                     whole_brain_results['eeg_sid'] = sid
#                     whole_brain_results['feature_category'] = category
#                     whole_brain_results['r2'] = statistics['r2']['shared']
#                     pd.DataFrame(whole_brain_results).to_csv(f'{out_file_prefix}_time-{time_ind}_category-{category}_whole-brain-decoding.csv.gz', index=False)

#                 # perform the significance testing in the eeg data only on the first category loop
#                 if perform_sig_testing: 
#                     statistics['r2_null'] = {'shared': np.ones((len(roi_bool_idx), 5000))*np.nan}
#                     statistics['r2_var'] = {'shared': np.ones((len(roi_bool_idx), 5000))*np.nan}
#                     statistics['r2_null']['shared'][roi_bool_idx] = stats.perm_shared_variance_gpu(y_hat_a=y_hat['eeg'][:, roi_bool_idx],
#                                                                                                     y_hat_b=y_hat['features'][:, roi_bool_idx],
#                                                                                                     y_hat_ab=y_hat['full'][:, roi_bool_idx],
#                                                                                                     y_true=y['test'][:, roi_bool_idx],
#                                                                                                     verbose=False).cpu().detach().numpy().T
#                     statistics['r2_var']['shared'][roi_bool_idx] = stats.bootstrap_shared_variance_gpu(y_hat_a=y_hat['eeg'][:, roi_bool_idx],
#                                                                                                         y_hat_b=y_hat['features'][:, roi_bool_idx],
#                                                                                                         y_hat_ab=y_hat['full'][:, roi_bool_idx],
#                                                                                                         y_true=y['test'][:, roi_bool_idx],
#                                                                                                         verbose=False).cpu().detach().numpy().T
                    
#                 for fmri_sid in benchmark.metadata.subj_id.unique(): 
#                     for roi in rois:
#                         bool_idx = (benchmark.metadata.roi_name == roi) & (benchmark.metadata.subj_id == fmri_sid)
#                         cur = {'fmri_sid': fmri_sid, 'time': time, 
#                                 'roi': roi, 'regression_type': 'shared',
#                                 'category': category,
#                                 'r2': statistics['r2']['shared'][bool_idx].mean()}
#                         if perform_sig_testing: 
#                             cur['r2_null']= statistics['r2_null']['shared'][bool_idx].mean(axis=0),
#                             cur['r2_var']= statistics['r2_var']['shared'][bool_idx].mean(axis=0),
#                         out.append(cur)

#                 # free up gpu memory
#                 del statistics['r2']['eeg'], statistics['r2']['full'], statistics['r2']['shared']
#                 del X['eeg'], X['full']
#                 gc.collect()
#                 torch.cuda.empty_cache()

#         # free up gpu memory
#         del statistics, X, pipe
#         gc.collect()
#         torch.cuda.empty_cache()
#     pd.DataFrame(out).to_pickle(f'{out_file_prefix}_roi-decoding.pkl.gz')



def activation_patterns(X_train, coef):
    """Activation patterns (Haufe et al., 2014, NeuroImage 87:96-110) of ridge
    decoders, with the decoded signal scaled to unit variance:
    cov(X) @ beta / sd(X @ beta) on the training data,
    (batch, n, p) data and (batch, p, t) weights -> (batch, p, t).

    On z-scored EEG this is each channel's correlation with the decoded signal, so
    it is bounded, does not depend on how much ridge shrank the weights, and can be
    averaged over participants (Haufe's var() denominator grows without bound as
    the weights shrink toward 0). Decoding weights from a backward model mix signal
    and noise suppression, so a large weight does not mean the channel carries the
    signal; the pattern is the forward-model equivalent that can be read that way.
    """
    Xc = X_train - X_train.mean(axis=1, keepdims=True)
    n = Xc.shape[1]
    cov = np.einsum('bnp,bnq->bpq', Xc, Xc) / (n - 1)       # (B,p,p)
    s_hat = np.einsum('bnp,bpt->bnt', Xc, coef)              # training predictions
    sd_hat = s_hat.std(axis=1, ddof=1)                        # (B,t)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.einsum('bpq,bqt->bpt', cov, coef) / sd_hat[:, None, :]


def channel_correlation(X, z):
    """Pearson r between every channel and every signal, per batch (time point):
    X (batch, n, channel), z (batch, n, target) -> (batch, channel, target)."""
    Xc = X - X.mean(axis=1, keepdims=True)
    zc = z - z.mean(axis=1, keepdims=True)
    num = np.einsum('bnc,bnr->bcr', Xc, zc)
    den = np.sqrt((Xc ** 2).sum(axis=1))[:, :, None] * np.sqrt((zc ** 2).sum(axis=1))[:, None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den
