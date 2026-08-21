import torch

#from model import CNN_Test

model = torch.load("../../../CNN_model.pth")
print(model)