from torch import nn

from src.CNN_TEST.src.model import CNN_Test

model = CNN_Test()
model.add_module('add_linear',nn.Linear(10,5))

print(model)

model.add_linear = nn.Linear(10,10)

print(model)