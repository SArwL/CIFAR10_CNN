import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from model import CNN_Test
import time

#选择数据训练设备
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

#准备数据集
train_dataset = torchvision.datasets.CIFAR10("../CIFAR10", train=True, transform=torchvision.transforms.ToTensor(),
                                             download=True)
test_dataset = torchvision.datasets.CIFAR10("../CIFAR10", train=False, transform=torchvision.transforms.ToTensor(),
                                            download=True)

#将dataset中的数据分为若干组，每组取64张图像
train_loader = DataLoader(train_dataset, batch_size=64)
test_loader = DataLoader(test_dataset, batch_size=64)

#损失函数，优化器，模型初始化
#model1 = CNN_Test()
model1 = torch.load("../model/trained_model3.pth", weights_only=False )
model1 = model1.to(device)

loss = nn.CrossEntropyLoss()#交叉熵损失函数
loss = loss.to(device)

learning_rate = 0.01#学习速率
optim = torch.optim.SGD(model1.parameters(), lr=learning_rate)#随机梯度下降优化



#训练与测试
epoch = 20#训练轮数

start_time = time.time()

for i in range(epoch):
    #训练数据
    train_error, test_error = 0.0, 0.0
    for data in train_loader:
        imgs, targets = data
        imgs = imgs.to(device)
        targets = targets.to(device)
        outputs = model1(imgs)
        result_loss = loss(outputs, targets)  # 计算损失值
        optim.zero_grad()  # 梯度清零
        result_loss.backward()  # 反向传播
        optim.step()  # 优化
        train_error = train_error + result_loss
    print("训练总误差={}".format(train_error))
    #测试数据
    accuracy_sum = 0
    with torch.no_grad():#不计算梯度
        for test_data in test_loader:
            imgs,targets = test_data
            imgs = imgs.to(device)
            targets = targets.to(device)
            outputs = model1(imgs)
            result_loss = loss(outputs,targets)
            test_error = test_error + result_loss
            accuracy = (outputs.argmax(1)==targets).sum()
            accuracy_sum = accuracy_sum + accuracy
    print("测试正确个数={}".format(accuracy_sum.item()))

end_time = time.time()
print(end_time-start_time)
torch.save(model1, "../model/trained_model3.pth")