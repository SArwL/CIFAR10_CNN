import torch
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, ReLU


class CNN_Test(nn.Module):
    def __init__(self):
        super(CNN_Test, self).__init__()
        #  H_out = [H_in + 2*padding - kernel_size]/stride + 1
        self.conv1 = Conv2d(3,32,5, padding=2)
        # 卷积核尺寸3×5×5，共32个卷积核，每个原始图像通道卷积后对三通道矩阵求和得到一个通道矩阵
        self.maxpool1 = MaxPool2d(2)#kernel_size=2,池化后图像由32×32变为16×16，通道数不变
        self.conv2 = Conv2d(32,32,5, padding=2)#图像尺寸16×16
        self.maxpool2 = MaxPool2d(2)#kernel_size=2,池化后图像由16×16变为8×8，通道数不变
        self.conv3 = Conv2d(32, 64, 5, padding=2)#图像尺寸8×8
        self.maxpool3 = MaxPool2d(2)#kernel_size=2,池化后图像由8×8变为4×4，通道数不变64
        self.flatten = Flatten()#64×4×4摊平后变为1024×1×1
        self.linear1 = Linear(1024,64)
        self.linear2 = Linear(64,10)
        self.relu = ReLU()

    def forward(self,input):
        temp = self.relu(self.conv1(input))
        temp = self.maxpool1(temp)
        #temp = self.relu(temp)
        temp = self.relu(self.conv2(temp))
        temp = self.maxpool2(temp)
        #temp = self.relu(temp)
        temp = self.relu(self.conv3(temp))
        temp = self.maxpool3(temp)
        #temp = self.relu(temp)
        temp = self.flatten(temp)
        temp = self.relu(self.linear1(temp))
        #temp = self.linear1(temp)
        output = self.relu(self.linear2(temp))
        #output = self.linear2(temp)
        return output


if __name__=='__main__':#被import时不执行
    model1 = CNN_Test()
    input = torch.ones((64,3,32,32))
    output = model1(input)
    print(output.shape)