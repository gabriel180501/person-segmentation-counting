import torch
import torchvision.transforms as T
import torchvision.models.segmentation as models
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label
import matplotlib.pyplot as plt


model = models.deeplabv3_resnet101(pretrained=True).eval()#carrega o modelo DeepLab pré-treinado


transform = T.Compose([#transforma para o formato que o modelo quer
    T.Resize((512, 512)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])


def segment_person(image_path):#função de inferência
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)#(1, 3, H, W)

    with torch.no_grad():
        output = model(input_tensor)['out'][0]#(21, H, W)
        pred_classes = output.argmax(0).cpu().numpy()

   
    person_mask = (pred_classes == 15).astype(np.uint8)#exxtrai so a classe "person" (COCO id = 15)

    return np.array(image), person_mask

def count_people(mask, min_area=500):#pos processamento
    kernel = np.ones((3, 3), np.uint8)#remove ruído pequeno
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    labeled_array, num_features = label(cleaned)#conta os componentes conectados

    count = 0#filtra por area minima
    filtered_mask = np.zeros_like(mask)
    for i in range(1, num_features + 1):
        component = (labeled_array == i).astype(np.uint8)
        if cv2.countNonZero(component) > min_area:
            filtered_mask += component
            count += 1

    return filtered_mask, count

image_path = 'marta.jpg'  #substituir pela imagem para testar

image, person_mask = segment_person(image_path)
filtered_mask, people_count = count_people(person_mask)

print(f"Pessoas detectadas: {people_count}")#pra mostrar os resultados
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Imagem Original")

plt.subplot(1, 2, 2)
plt.imshow(filtered_mask, cmap='gray')
plt.title("Máscara de Pessoas")
plt.show()
