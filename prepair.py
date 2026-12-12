from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm


ROOT = "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/dabc0f5"
SEED = 0
PRIMARY_DATASETS = [
    ("clf_num", "credit", "SeriousDlqin2yrs", True),
    ("reg_num", "house_sales", "price", False),
]


def load_data(folder, name):
    local_file = Path(__file__).resolve().parent / f"{name}.csv"
    source = local_file if local_file.is_file() else f"{ROOT}/{folder}/{name}.csv"
    return pd.read_csv(source)


def split_data(y, classification, seed):
    development, test = train_test_split(
        np.arange(len(y)), test_size=0.20, random_state=seed,
        stratify=y if classification else None,
    )
    train, validation = train_test_split(
        development, test_size=0.25, random_state=seed,
        stratify=y[development] if classification else None,
    )
    return train, validation, test


def add_irrelevant_features(X, count, seed):
    rng = np.random.default_rng(seed)
    random_columns = rng.standard_normal((len(X), count))
    return np.column_stack((X, random_columns))

def rank_gaussian(X_train, X_other):
    n = len(X_train)
    Z_train, Z_other = np.empty_like(X_train), np.empty_like(X_other)
    for j in range(X_train.shape[1]):
        s = np.sort(X_train[:, j])
        for A, Z in ((X_train, Z_train), (X_other, Z_other)):
            lo = np.searchsorted(s, A[:, j], side="left")
            hi = np.searchsorted(s, A[:, j], side="right")
            Z[:, j] = norm.ppf(np.clip((lo + hi) / (2 * n), 0.5 / n, 1 - 0.5 / n))
    return Z_train, Z_other


def evaluate(X, y, train, validation, classification):
    if classification:
        model = HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)
    else:
        model = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False)

    with threadpool_limits(limits=1):
        model.fit(X[train], y[train])
        if classification:
            scores = model.predict_proba(X[validation])[:, 1]
            return "ROC-AUC", roc_auc_score(y[validation], scores)

        predictions = model.predict(X[validation])
        return "log-scale RMSE", np.sqrt(mean_squared_error(y[validation], predictions))


def run_demo(folder, name, target, classification):
    data = load_data(folder, name)
    features = data.drop(columns=target)
    outcome = data[target]
    X = features.to_numpy(dtype=float)
    y = outcome.to_numpy()
    train, validation, test = split_data(y, classification, SEED)

    print(f"\n{name}: {len(data):,} rows, {features.shape[1]} features")
    print(f"Missing feature cells: {features.isna().sum().sum()}")
    print(f"Missing targets: {outcome.isna().sum()}")
    if classification:
        print(f"Class counts: {outcome.value_counts().sort_index().to_dict()}")
    else:
        print(f"Median target on benchmark scale: {outcome.median():.4f}")
    print(f"Train={len(train)}, validation={len(validation)}, test={len(test)} (held out)")

    for count in (0, X.shape[1]):
        design = X if count == 0 else add_irrelevant_features(X, count, SEED)
        metric, score = evaluate(design, y, train, validation, classification)
        print(f"Added columns={count:2d} | validation {metric}={score:.4f}")

def evaluate_mlp(X, y, train, validation, seed=0):
    torch.manual_seed(seed)

    X_train, X_val = rank_gaussian(X[train], X[validation])

    train_data = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y[train], dtype=torch.float32),
    )
    train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(X.shape[1], 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(10):
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(1)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_scores = model(X_val_tensor).squeeze(1).numpy()

    return roc_auc_score(y[validation], val_scores)

def fit_mlp(X_train, y_train, X_eval, seed, epochs, y_val=None):
    torch.manual_seed(seed)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_eval_scaled = scaler.transform(X_eval)

    train_data = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(
        train_data,
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    X_eval_tensor = torch.tensor(X_eval_scaled, dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_auc = -np.inf
    best_epoch = 0
    patience = 10

    for epoch in range(1, epochs + 1):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(1)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()

        if y_val is not None:
            model.eval()
            with torch.no_grad():
                scores = model(X_eval_tensor).squeeze(1).numpy()
            val_auc = roc_auc_score(y_val, scores)

            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch

            if epoch - best_epoch >= patience:
                break

    if y_val is not None:
        return best_epoch

    model.eval()
    with torch.no_grad():
        return model(X_eval_tensor).squeeze(1).numpy()


def fit_tree(X_train, y_train, X_eval, seed, max_iter):
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        random_state=seed,
        early_stopping=False,
    )
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
        return model.predict_proba(X_eval)[:, 1]

if __name__ == "__main__":
    credit = load_data("clf_num", "credit")
    X = credit.drop(columns="SeriousDlqin2yrs").to_numpy(dtype=float)
    y = credit["SeriousDlqin2yrs"].to_numpy()

    rows = []
    primary_scores = {}

    for seed in range(5):
        train, validation, test = split_data(
            y, classification=True, seed=seed
        )
        X_train, y_train = X[train], y[train]
        X_val, y_val = X[validation], y[validation]
        X_test, y_test = X[test], y[test]

        best_epoch = fit_mlp(
            X_train, y_train, X_val, seed, epochs=100, y_val=y_val
        )
        tree_val_auc = {}
        for max_iter in (50, 100, 200):
            scores = fit_tree(X_train, y_train, X_val, seed, max_iter)
            tree_val_auc[max_iter] = roc_auc_score(y_val, scores)
        best_iter = max(tree_val_auc, key=tree_val_auc.get)

        print(f"Seed {seed}: best epoch={best_epoch}, max_iter={best_iter}")

        p = X_train.shape[1]
        rng = np.random.default_rng(seed)
        noise_train = rng.standard_normal((len(X_train), 2 * p))
        noise_test = rng.standard_normal((len(X_test), 2 * p))

        for k in (0, 0.5, 1, 2):
            n_noise = int(k * p)
            X_train_k = np.column_stack(
                (X_train, noise_train[:, :n_noise])
            )
            X_test_k = np.column_stack(
                (X_test, noise_test[:, :n_noise])
            )

            tree_scores = fit_tree(
                X_train_k, y_train, X_test_k, seed, best_iter
            )
            mlp_scores = fit_mlp(
                X_train_k, y_train, X_test_k, seed, epochs=best_epoch
            )

            tree_auc = roc_auc_score(y_test, tree_scores)
            mlp_auc = roc_auc_score(y_test, mlp_scores)

            if k == 0:
                tree_auc_0 = tree_auc
                mlp_auc_0 = mlp_auc

            tree_drop = tree_auc_0 - tree_auc
            mlp_drop = mlp_auc_0 - mlp_auc

            rows.append({
                "seed": seed,
                "k": k,
                "n_noise": n_noise,
                "tree_auc": tree_auc,
                "mlp_auc": mlp_auc,
                "tree_drop": tree_drop,
                "mlp_drop": mlp_drop,
                "delta": mlp_drop - tree_drop,
            })

            if seed == 0 and k in (0, 1):
                primary_scores[k] = (tree_scores, mlp_scores)
                primary_y = y_test

    results = pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))

    summary = (
        results.groupby("k")[["tree_drop", "mlp_drop", "delta"]]
        .agg(["mean", "min", "max"])
    )
    print("\nSummary across seeds")
    print(summary.round(4))
    results.to_csv("credit_rq1_results.csv", index=False)
    
    tree_clean, mlp_clean = primary_scores[0]
tree_noise, mlp_noise = primary_scores[1]

positive = np.flatnonzero(primary_y == 1)
negative = np.flatnonzero(primary_y == 0)
rng = np.random.default_rng(2026)
bootstrap_delta = []

for _ in range(1000):
    idx = np.concatenate([
        rng.choice(positive, size=len(positive), replace=True),
        rng.choice(negative, size=len(negative), replace=True),
    ])
    labels = primary_y[idx]

    tree_drop = (
        roc_auc_score(labels, tree_clean[idx])
        - roc_auc_score(labels, tree_noise[idx])
    )
    mlp_drop = (
        roc_auc_score(labels, mlp_clean[idx])
        - roc_auc_score(labels, mlp_noise[idx])
    )
    bootstrap_delta.append(mlp_drop - tree_drop)

lower, upper = np.quantile(bootstrap_delta, [0.025, 0.975])
print(f"\nSeed 0, k=1: delta 95% CI = [{lower:.4f}, {upper:.4f}]")