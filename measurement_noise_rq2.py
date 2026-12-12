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

ROOT = "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/dabc0f5"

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


def fit_mlp(X_train, y_train, X_eval, seed, epochs, classification, y_val=None):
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
    loss_fn = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_loss = np.inf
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
            val_loss = score_loss(y_val, scores, classification)

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch

            if epoch - best_epoch >= patience:
                break

    if y_val is not None:
        return best_epoch

    model.eval()
    with torch.no_grad():
        return model(X_eval_tensor).squeeze(1).numpy()



SPECS = [
    ("clf_num", "credit", "SeriousDlqin2yrs", True,
     ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]),
    ("reg_num", "house_sales", "price", False,
     ["bathrooms", "sqft_living", "sqft_lot", "sqft_above", "sqft_basement",
      "lat", "long", "sqft_living15", "sqft_lot15"]),
]
LEVELS = (0, 0.1, 0.25, 0.5)
N_SEEDS = 5


def score_loss(y, predictions, classification):
    if classification:
        return 1 - roc_auc_score(y, predictions)
    return np.sqrt(mean_squared_error(y, predictions))


def fit_tree(X_train, y_train, X_eval, seed, max_iter, classification):
    estimator = (
        HistGradientBoostingClassifier if classification
        else HistGradientBoostingRegressor
    )
    model = estimator(max_iter=max_iter, random_state=seed, early_stopping=False)
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
        if classification:
            return model.predict_proba(X_eval)[:, 1]
        return model.predict(X_eval)


def add_measurement_noise(X, columns, scale, draws, level):
    noisy = X.copy()
    noisy[:, columns] += level * scale * draws
    return noisy


def run_dataset(folder, name, target, classification, measurement_features):
    data = load_data(folder, name)
    features = data.drop(columns=target)
    # Index by name first so missing or renamed features raise a clear error.
    columns = features.columns.get_indexer(features[measurement_features].columns)
    X = features.to_numpy(dtype=float)
    y = data[target].to_numpy(dtype=float)
    rows = []

    for seed in range(N_SEEDS):
        train, val, test = split_data(y, classification, seed)
        X_train, X_val, X_test = X[train], X[val], X[test]
        y_train, y_val, y_test = y[train], y[val], y[test]

        best_epoch = fit_mlp(
            X_train, y_train, X_val, seed, 100, classification, y_val=y_val
        )
        candidates = (50, 100, 200)
        tree_val_loss = [
            score_loss(y_val, fit_tree(X_train, y_train, X_val, seed, n, classification),
                       classification)
            for n in candidates
        ]
        best_iter = candidates[np.argmin(tree_val_loss)]

        # Use only clean training rows to set the measurement error scale.
        q25, q75 = np.quantile(X_train[:, columns], [0.25, 0.75], axis=0)
        raw_scale = (q75 - q25) / 1.349
        active = raw_scale > 0
        noisy_columns = columns[active]
        scale = raw_scale[active]
        if not len(noisy_columns):
            raise ValueError(f"{name}: all selected features have zero training IQR.")
        print(f"{name}, seed {seed}: perturbed {list(features.columns[noisy_columns])}")

        rng = np.random.default_rng(seed)
        train_draws = rng.standard_normal((len(train), len(scale)))
        test_draws = rng.standard_normal((len(test), len(scale)))

        # Each model sees identical errors, and levels differ only in magnitude.
        for level in LEVELS:
            X_train_noisy = add_measurement_noise(
                X_train, noisy_columns, scale, train_draws, level
            )
            X_test_noisy = add_measurement_noise(
                X_test, noisy_columns, scale, test_draws, level
            )
            tree_predictions = fit_tree(
                X_train_noisy, y_train, X_test_noisy, seed, best_iter, classification
            )
            mlp_predictions = fit_mlp(
                X_train_noisy, y_train, X_test_noisy, seed, best_epoch, classification
            )
            tree_loss = score_loss(y_test, tree_predictions, classification)
            mlp_loss = score_loss(y_test, mlp_predictions, classification)
            if level == 0:
                baseline_tree, baseline_mlp = tree_loss, mlp_loss
            tree_degradation = tree_loss - baseline_tree
            mlp_degradation = mlp_loss - baseline_mlp
            rows.append({
                "seed": seed, "noise_level": level,
                "metric": "ROC-AUC" if classification else "log-scale RMSE",
                "tree_score": 1 - tree_loss if classification else tree_loss,
                "mlp_score": 1 - mlp_loss if classification else mlp_loss,
                "tree_degradation": tree_degradation,
                "mlp_degradation": mlp_degradation,
                "delta": mlp_degradation - tree_degradation,
                "best_epoch": best_epoch, "best_iter": best_iter,
                "perturbed_features": "|".join(features.columns[noisy_columns]),
            })

    results = pd.DataFrame(rows)
    output = Path(__file__).resolve().with_name(f"{name}_rq2_results.csv")
    results.to_csv(output, index=False)
    print(results.groupby("noise_level")[["tree_degradation", "mlp_degradation", "delta"]]
          .agg(["mean", "min", "max"]).round(4))
    print(f"Saved {output}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for specification in SPECS:
        run_dataset(*specification)
