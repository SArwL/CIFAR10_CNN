import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import torch
from src.data_read import Mydata
from torchvision import transforms
print(torch.cuda.is_available())
root_dir = "data/train"
label_dir = "ants_image"
ants_data = Mydata(root_dir, label_dir)
img, label = ants_data[0]
tensor_trans = transforms.Compose([
     transforms.Resize((32,32)),                 # 缩放到短边32X32
     transforms.Lambda(lambda x: x.convert('RGB') if x.mode != 'RGB' else x),
     transforms.ToTensor(),                   # 转为张量
     transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化
])

tensor_img = tensor_trans(img)
print(tensor_img.shape)
# my_model = CNN_Test()
# output_img = my_model(tensor_img)
# writer = SummaryWriter("log")
# writer.add_image("input_img", tensor_img)
# writer.close()

# writer=SummaryWriter("log")
#
# for i in range(100):
#     writer.add_scalar("y=x",i,i)
#
# writer.close()

