"""Small supervised spiking and reservoir baselines."""

from __future__ import annotations

import numpy as np
import snntorch as snn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn


class FeatureLIF(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=0.85)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif2 = snn.Leaky(beta=0.85)

    def forward(self, x: torch.Tensor, steps: int = 12):
        spk1 = torch.zeros(x.shape[0], self.fc1.out_features)
        mem1 = torch.zeros_like(spk1)
        spk2 = torch.zeros(x.shape[0], self.fc2.out_features)
        mem2 = torch.zeros_like(spk2)
        outputs = []
        for step in range(steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            outputs.append(spk2)
        return torch.stack(outputs, dim=0).sum(dim=0)


class FeatureANN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SparseFeatureLIF(FeatureLIF):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, sparsity: float, seed: int):
        super().__init__(input_size, hidden_size, output_size)
        generator = torch.Generator().manual_seed(seed)
        fc1_mask = torch.rand(self.fc1.weight.shape, generator=generator) >= sparsity
        fc2_mask = torch.rand(self.fc2.weight.shape, generator=generator) >= sparsity
        self.register_buffer("fc1_mask", fc1_mask)
        self.register_buffer("fc2_mask", fc2_mask)
        with torch.no_grad():
            self.fc1.weight.mul_(fc1_mask)
            self.fc2.weight.mul_(fc2_mask)

    def forward(self, x: torch.Tensor, steps: int = 12):
        spk1 = torch.zeros(x.shape[0], self.fc1.out_features)
        mem1 = torch.zeros_like(spk1)
        spk2 = torch.zeros(x.shape[0], self.fc2.out_features)
        mem2 = torch.zeros_like(spk2)
        outputs = []
        for _ in range(steps):
            cur1 = torch.nn.functional.linear(
                x, self.fc1.weight * self.fc1_mask, self.fc1.bias
            )
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = torch.nn.functional.linear(
                spk1, self.fc2.weight * self.fc2_mask, self.fc2.bias
            )
            spk2, mem2 = self.lif2(cur2, mem2)
            outputs.append(spk2)
        return torch.stack(outputs, dim=0).sum(dim=0)


def train_supervised_ann(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    hidden_size: int = 64,
    epochs: int = 10,
    return_artifacts: bool = False,
):
    torch.manual_seed(seed)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    labels = sorted(set(y_train.tolist()))
    label_ids = {label: index for index, label in enumerate(labels)}
    train_tensor = torch.tensor(x_train, dtype=torch.float32)
    target_tensor = torch.tensor([label_ids[label] for label in y_train], dtype=torch.long)
    test_tensor = torch.tensor(x_test, dtype=torch.float32)
    model = FeatureANN(x_train.shape[1], hidden_size, len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        indices = rng.permutation(len(train_tensor))
        for start in range(0, len(indices), 64):
            batch = indices[start:start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(train_tensor[batch]), target_tensor[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predicted = model(test_tensor).argmax(dim=1).numpy()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    result = np.asarray([labels[index] for index in predicted]), {
        "labels": labels,
        "population_count": hidden_size + len(labels),
        "synapse_count": x_train.shape[1] * hidden_size + hidden_size * len(labels),
        "parameter_count": parameter_count,
    }
    if return_artifacts:
        return *result, model, scaler
    return result


def train_supervised_snn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    hidden_size: int = 64,
    steps: int = 12,
    epochs: int = 20,
) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    labels = sorted(set(y_train.tolist()))
    label_ids = {label: index for index, label in enumerate(labels)}
    train_tensor = torch.tensor(x_train, dtype=torch.float32)
    target_tensor = torch.tensor([label_ids[label] for label in y_train], dtype=torch.long)
    test_tensor = torch.tensor(x_test, dtype=torch.float32)
    model = FeatureLIF(x_train.shape[1], hidden_size, len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        indices = rng.permutation(len(train_tensor))
        for start in range(0, len(indices), 64):
            batch = indices[start:start + 64]
            optimizer.zero_grad()
            logits = model(train_tensor[batch], steps=steps)
            loss = loss_fn(logits, target_tensor[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(test_tensor, steps=steps)
        predicted = logits.argmax(dim=1).numpy()
    return np.asarray([labels[index] for index in predicted]), {
        "labels": labels,
        "population_count": hidden_size + len(labels),
        "synapse_count": x_train.shape[1] * hidden_size + hidden_size * len(labels),
        "timesteps": steps,
    }


def train_sparse_snn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    hidden_size: int = 32,
    sparsity: float = 0.5,
    steps: int = 8,
    epochs: int = 10,
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    labels = sorted(set(y_train.tolist()))
    label_ids = {label: index for index, label in enumerate(labels)}
    train_tensor = torch.tensor(x_train, dtype=torch.float32)
    target_tensor = torch.tensor([label_ids[label] for label in y_train], dtype=torch.long)
    test_tensor = torch.tensor(x_test, dtype=torch.float32)
    model = SparseFeatureLIF(
        x_train.shape[1], hidden_size, len(labels), sparsity=sparsity, seed=seed
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        indices = rng.permutation(len(train_tensor))
        for start in range(0, len(indices), 64):
            batch = indices[start:start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(train_tensor[batch], steps=steps), target_tensor[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predicted = model(test_tensor, steps=steps).argmax(dim=1).numpy()
    active_fc1 = int(model.fc1_mask.sum().item())
    active_fc2 = int(model.fc2_mask.sum().item())
    return np.asarray([labels[index] for index in predicted]), {
        "labels": labels,
        "population_count": hidden_size + len(labels),
        "dense_synapse_count": x_train.shape[1] * hidden_size + hidden_size * len(labels),
        "active_synapse_count": active_fc1 + active_fc2,
        "sparsity": sparsity,
        "timesteps": steps,
    }


def reservoir_features(
    x_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    reservoir_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    projection = rng.normal(0, 1 / np.sqrt(x_train.shape[1]), (x_train.shape[1], reservoir_size))
    bias = rng.normal(0, 0.1, reservoir_size)
    train = np.tanh(x_train @ projection + bias)
    test = np.tanh(x_test @ projection + bias)
    return train, test


def predict_reservoir(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    train, test = reservoir_features(x_train, x_test, seed=seed)
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(train, y_train)
    return model.predict(test)
