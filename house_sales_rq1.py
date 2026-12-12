from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

ROOT = "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/dabc0f5"


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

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
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_rmse = np.inf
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
            val_rmse = rmse(y_val, scores)

            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_epoch = epoch

            if epoch - best_epoch >= patience:
                break

    if y_val is not None:
        return best_epoch

    model.eval()
    with torch.no_grad():
        return model(X_eval_tensor).squeeze(1).numpy()



def fit_tree(X_train, y_train, X_eval, seed, max_iter):
    model = HistGradientBoostingRegressor(max_iter=max_iter, random_state=seed, early_stopping=False)

    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
        return model.predict(X_eval)

if __name__ == "__main__":
    house = load_data("reg_num", "house_sales")
    X = house.drop(columns="price").to_numpy(dtype=float)
    y = house["price"].to_numpy(dtype=float)
    
    rows = []
    primary_scores = {}

    for seed in range(5):
        train, validation, test = split_data(
          y, classification=False, seed=seed
          )
        X_train, y_train = X[train], y[train]
        X_val, y_val = X[validation], y[validation]
        X_test, y_test = X[test], y[test]

        best_epoch = fit_mlp(
            X_train, y_train, X_val, seed, epochs=100, y_val=y_val
        )
        tree_val_rmse = {}
        for max_iter in (50, 100, 200):
            scores = fit_tree(X_train, y_train, X_val, seed, max_iter)
            tree_val_rmse[max_iter] = rmse(y_val, scores)
        best_iter = min(tree_val_rmse, key=tree_val_rmse.get)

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

            tree_rmse = rmse(y_test, tree_scores)
            mlp_rmse = rmse(y_test, mlp_scores)

            if k == 0:
                tree_rmse_0 = tree_rmse
                mlp_rmse_0 = mlp_rmse

            tree_increase = tree_rmse - tree_rmse_0
            mlp_increase = mlp_rmse - mlp_rmse_0
            delta = mlp_increase - tree_increase

            rows.append({
                "seed": seed,
                "k": k,
                "n_noise": n_noise,
                "tree_rmse": tree_rmse,
                "mlp_rmse": mlp_rmse,
                "tree_increase": tree_increase,
                "mlp_increase": mlp_increase,
                "delta": delta,
            })

            if seed == 0 and k in (0, 1):
                primary_scores[k] = (tree_scores, mlp_scores)
                primary_y = y_test

    results = pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))

    summary = (
        results.groupby("k")[["tree_increase", "mlp_increase", "delta"]]
        .agg(["mean", "min", "max"])
    )
    print("\nSummary across seeds")
    print(summary.round(4))
    results.to_csv(Path(__file__).resolve().with_name("house_sales_rq1_results.csv"), index=False)
    
    tree_clean, mlp_clean = primary_scores[0]
    tree_noise, mlp_noise = primary_scores[1]

    rng = np.random.default_rng(2026)
    n_test = len(primary_y)
    bootstrap_delta = []

    for _ in range(1000):。
        idx = rng.integers(0, n_test, size=n_test)
        labels = primary_y[idx]

        tree_increase = (
            rmse(labels, tree_noise[idx])
            - rmse(labels, tree_clean[idx])
        )
        mlp_increase = (
            rmse(labels, mlp_noise[idx])
            - rmse(labels, mlp_clean[idx])
        )
        bootstrap_delta.append(mlp_increase - tree_increase)

    lower, upper = np.quantile(bootstrap_delta, [0.025, 0.975])
    print(f"\nSeed 0, k=1: delta 95% CI = [{lower:.4f}, {upper:.4f}]")
