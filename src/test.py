from torch.utils.data import DataLoader
from src.CNN_TEST.src.model import CNN_Test
import torchvision
import torch
from torch import nn

print(torch.cuda.is_available())
#加载数据集
dataset = torchvision.datasets.CIFAR10("../CIFAR10",train=False,transform=torchvision.transforms.ToTensor(),
                                       download=True)
dataloader = DataLoader(dataset,batch_size=1)
#损失函数，优化器，模型初始化
model1 = CNN_Test()
loss = nn.CrossEntropyLoss()#交叉熵损失函数
optim = torch.optim.SGD(model1.parameters(),lr=0.01)#随机梯度下降优化

#训练20次
for step in range(5):
    error_all = 0.0
    for data in dataloader:
        img,target = data
        output = model1(img)
        result_loss = loss(output,target)#计算损失值
        optim.zero_grad()#梯度清零
        result_loss.backward()#反向传播
        optim.step()#优化
        error_all = error_all + result_loss
    print(error_all)

torch.save(model1, "../CNN_model.pth")
    #print(loss)

# input = torch.ones((64,3,32,32))
# output = model1(input)
# print(output.shape)