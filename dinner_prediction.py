# import torch for NN and csv to read dataset

import torch
from torch import nn
import pandas as pd

# read data

data = pd.read_csv("dataset_actual.csv")
data = data.sample(frac = 1, random_state = 0)

# convert data into tensors

conditions = data.drop(columns = ["TimeActual"])
targets = data[["TimeActual"]]

#print(conditions)

cond_tensor = torch.tensor(conditions.to_numpy(dtype = "float32"))
target_tensor = torch.tensor(targets.to_numpy(dtype = "float32"))

#print(cond_tensor)
#print(target_tensor)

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

print(test_loss.item(), baseline.item())

# prediction function

def prediction_function():
    diners_n = int(input("How many Diners? (Integer) "))
    order_n = int(input("Ordered (0) or Cooked (1)? "))
    week_n = int(input("Weekday (0) or Weekend (1)? "))
    rain_n = int(input ("No rain (0) or rain (1)? "))
    late_n = int(input("Lunch on time (0) or Late (1)? "))

    new_data = pd.DataFrame([{"Diners": diners_n, "Ordered/Cooking": order_n, "Weekday/Weekend": week_n, "Raining": rain_n, "LateLunch ": late_n}])

    new_data = torch.tensor(new_data.to_numpy(dtype = "float32"))
    new_data = (new_data - mean) /std

    dinnerpred.eval()

    with torch.no_grad():
        predicted = (dinnerpred(new_data) + target_mean).item()

    return f"{predicted:.2f}"

print("\nDinner would be approximately at: ", prediction_function())
input("Press enter to exit...")