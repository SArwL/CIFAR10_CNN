from torch.utils.data import Dataset
from PIL import Image
import os
class Mydata(Dataset):

    def __init__(self, root_dir, label_dir): #构造函数
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.path = os.path.join(self.root_dir, self.label_dir) #获取数据文件夹路径
        self.img_path = os.listdir(self.path) #获取数据文件夹列表

    def __getitem__(self, idx): #获取数据图片
        img_name = self.img_path[idx]
        img_item_path = os.path.join(self.root_dir, self.label_dir, img_name) #获取图片路径
        img = Image.open(img_item_path) #加载图片
        label = self.label_dir
        return img, label

    def __len__(self):
        return len(self.img_path)


