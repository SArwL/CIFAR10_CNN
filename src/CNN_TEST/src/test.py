import torch
import torchvision
from PIL import Image
from model import CNN_Test

# device = torch.device("cuda")

img_root = "../imgs/07.png"
img = Image.open(img_root)
img = img.convert("RGB")

transform = torchvision.transforms.Compose([torchvision.transforms.Resize((32, 32)),
                                           torchvision.transforms.ToTensor()])
img = transform(img)

img = torch.reshape(img,(1, 3, 32, 32))

category = {
    0:"airplane",
    1:"automobile",
    2:"bird",
    3:"cat",
    4:"deer",
    5:"dog",
    6:"frog",
    7:"horse",
    8:"ship",
    9:"truck"

}


model = torch.load("../model/trained_model3.pth", weights_only=False, map_location=torch.device("cpu"))
model.eval()
#model = CNN_Test()
# img = img.to(device)
with torch.no_grad():
    output = model(img)
result = output.argmax(1).item()
print(category.get(result))