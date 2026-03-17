import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt


from voc_person_unet_dataset import VOCPersonDataset#pega o dataset

#modelo da U-Net
from unet_model import UNet  

"função Dice para fazer a métrica- retirada de outro código"

def dice_coef(pred, target, smooth=1.):
    pred = (pred > 0.5).float()
    target = target.float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)



def train_fn(model, loader, loss_fn, optimizer, device):#funvao de treino
    model.train()
    epoch_loss = 0
    for imgs, masks in tqdm(loader):
        imgs, masks = imgs.to(device), masks.to(device)

        preds = model(imgs)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)


def validate_fn(model, loader, device):#funcao da validacao
    model.eval()
    dice_score = 0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            dice_score += dice_coef(preds, masks).item()
    return dice_score / len(loader)



def show_predictions(model, loader, device, num_samples=4):#mostrar os resultados
    model.eval()
    imgs, masks = next(iter(loader))
    imgs, masks = imgs.to(device), masks.to(device)

    with torch.no_grad():
        preds = model(imgs)

    fig, axs = plt.subplots(num_samples, 3, figsize=(10, 8))
    for i in range(num_samples):
        axs[i, 0].imshow(imgs[i].permute(1, 2, 0).cpu().numpy())
        axs[i, 0].set_title("Imagem")
        axs[i, 1].imshow(masks[i][0].cpu(), cmap="gray")
        axs[i, 1].set_title("Máscara Real")
        axs[i, 2].imshow(preds[i][0].cpu() > 0.5, cmap="gray")
        axs[i, 2].set_title("Predição")
        for j in range(3):
            axs[i, j].axis("off")
    plt.tight_layout()
    plt.show()


def main():
    VOC_ROOT = "VOCtrainval_11-May-2012/VOCdevkit/VOC2012"#caminho pro dataset
    LIST_FILE = os.path.join(VOC_ROOT, "ImageSets/Segmentation/person_trainval.txt")
    EPOCHS = 10
    LEARNING_RATE = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #setando dataset
    dataset = VOCPersonDataset(VOC_ROOT, LIST_FILE, resize=(256, 256))
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    #modelo, perda, otimizdor
    model = UNet().to(DEVICE)
    loss_fn = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    #treinamento propriamewnte dito
    for epoch in range(EPOCHS):
        print(f"\n--- Época {epoch+1}/{EPOCHS} ---")
        train_loss = train_fn(model, train_loader, loss_fn, optimizer, DEVICE)
        val_dice = validate_fn(model, val_loader, DEVICE)
        print(f"Loss treino: {train_loss:.4f} | Dice Validação: {val_dice:.4f}")

        
        show_predictions(model, val_loader, DEVICE)#exibe padroes da epoca

    
    torch.save(model.state_dict(), "unet_person.pth")#salvar modelo
    print("Modelo salvo como 'unet_person.pth'")

if __name__ == "__main__":
    main()
