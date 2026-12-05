from modelCNN import CNN
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from settings import img_size
import os 
from pathlib import Path
from math import ceil


BASE_DIR = Path(__file__).resolve().parent

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

test_tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])
classes = ["dog", "muffin"]
folder_path =  BASE_DIR / 'dataTest'
weigths_path = BASE_DIR / 'cnn_weigths.pth'
model = CNN(device=device)
state_dict = torch.load(weigths_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
 
model.eval()
def predict_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img_tensor = test_tf(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        conf, pred_idx = torch.max(probabilities, dim=1)
        pred_class = classes[pred_idx.item()]
        conf_score = conf.item() * 100

        print(f"pred_class: {pred_class}")
        print(f"confidence: {conf_score:.2f}")

    return img, pred_class, conf_score

results  = []
for filename in sorted(os.listdir(folder_path)):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    file_path = os.path.join(folder_path, filename)
    real_class = os.path.splitext(filename)[0].rstrip('0123456789').lower()
    img, pred_class, conf_score = predict_image(file_path)
    results.append((img, real_class, pred_class, conf_score))

cols = 5
rows = ceil(len(results) / cols)    

fig, axes = plt.subplots(rows, cols, squeeze=False)

for ax in axes.flat:
    ax.axis('off')

for ax, (img, real_class, pred_class, conf_score) in zip(axes.flat, results):
    color = 'green' if real_class == pred_class else 'red'
    ax.imshow(img)
    ax.set_title(f"True: {real_class}\nPred: {pred_class} ({conf_score:.2f}%)", color=color)

plt.tight_layout()
plt.show()
