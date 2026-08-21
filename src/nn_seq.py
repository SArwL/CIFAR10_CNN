import torch
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, Sequential


class Seq_Test(nn.Module):
    def __init__(self):
        super(Seq_Test, self).__init__()

        self.model = Sequential(
            #  H_out = [H_in + 2*padding - kernel_size]/stride + 1
            Conv2d(3, 32, 5, padding=2),
            #卷积核尺寸3×5×5，共32个卷积核，每个原始图像通道卷积后对三通道矩阵求和得到一个通道矩阵
            MaxPool2d(2),
            Conv2d(32, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 64, 5, padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024, 64),
            Linear(64, 10)
        )

    def forward(self,input):
        output = self.model(input)
        return output


model1 = Seq_Test()

input = torch.ones((64,3,32,32))
output = model1(input)
print(output.argmax(1))