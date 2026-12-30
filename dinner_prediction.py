# import torch for NN and csv to read dataset

import torch
from torch import nn
import pandas as pd

# seeding

torch.manual_seed(0)

# read data

data = pd.read_csv("dataset_actual.csv")
cols = data.columns.tolist()
data = data.sample(frac = 1, random_state = 0)
print(f"Conditions:\n{cols[0]}, {cols[1]}, {cols[2]}, {cols[3]}, {cols[4]}")

# convert data into tensors

conditions = data.drop(columns = ["TimeActual"])
targets = data[["TimeActual"]]

cond_tensor = torch.tensor(conditions.to_numpy(dtype = "float32"))
target_tensor = torch.tensor(targets.to_numpy(dtype = "float32"))
print("\nDataset has been converted to tensors.")

# split samples

split = int(0.75 * len(data))

condi_train, condi_test = cond_tensor[:split], cond_tensor[split:]
target_train, target_test = target_tensor[:split], target_tensor[split:]

mean = condi_train.mean(0)
std = condi_train.std(0).clamp(min = 1e-6)
condi_train = (condi_train - mean) / std
condi_test = (condi_test - mean) / std

target_mean = target_train.mean()
target_train = target_train - target_mean
target_test = target_test - target_mean

# model

class mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.hdn = nn.Linear(conditions.shape[1], 16)
        self.rel = nn.ReLU()
        self.res = nn.Linear(16, 1)

    def forward(self, input):
        input = self.rel(self.hdn(input))
        return self.res(input)

dinnerpred = mlp()

loss = nn.MSELoss()
optimizer = torch.optim.Adam(dinnerpred.parameters(), lr = 0.001)

# training

dinnerpred.train()
for epoch in range(500):
    optimizer.zero_grad()
    train_loss = loss(dinnerpred(condi_train), target_train)
    train_loss.backward()
    optimizer.step()

# test

dinnerpred.eval()
with torch.no_grad():
    test_loss = loss(dinnerpred(condi_test), target_test)
    baseline = loss(torch.full_like(target_test, target_train.mean().item()), target_test)

print(f"\nTest loss: {test_loss.item()}\nBaseline:  {baseline.item()}")

# prediction function

def prediction_function():
    print("\n")
    condi1 = int(input(f"New data for {cols[0]}: "))
    condi2 = int(input(f"New data for {cols[1]}: "))
    condi3 = int(input(f"New data for {cols[2]}: "))
    condi4 = int(input(f"New data for {cols[3]}: "))
    condi5 = int(input(f"New data for {cols[4]}: "))

    new_data = pd.DataFrame([{f"{cols[0]}": condi1, f"{cols[1]}": condi2, f"{cols[2]}": condi3, f"{cols[3]}": condi4, f"{cols[4]}": condi5}])

    new_data = torch.tensor(new_data.to_numpy(dtype = "float32"))
    new_data = (new_data - mean) /std

    dinnerpred.eval()

    with torch.no_grad():
        predicted = (dinnerpred(new_data) + target_mean).item()

    return f"{int(predicted // 1):02d}:{int(((predicted % 1) * 60) // 1):02d}"

print("\nDinner would be approximately at: ", prediction_function())
input("Press enter to exit...")
