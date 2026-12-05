from settings import seed, epochs
from modelCNN import CNN
from data import get_loaders

import torch
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt

from visual import plot_train, plot_test

torch.manual_seed(seed)

#device
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

#train and val
def run_epoch(model : CNN, optimizer : optim.Optimizer , epochs : int, train_data, val_data):
    train_losses = []
    val_losses = []
    val_accuracy = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_train_losses = []
        for x_tr_batch, y_tr_batch in train_data:
            x_tr_batch, y_tr_batch  = x_tr_batch.to(device), y_tr_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(x_tr_batch)
            loss = F.cross_entropy(y_pred, y_tr_batch)
            loss.backward()
            optimizer.step()

            epoch_train_losses.append(loss.item())
                        
        train_losses.append(np.mean(epoch_train_losses))

        with torch.no_grad():
            model.eval()
            epoch_val_loss = []
            epoch_val_accuracy = []
            for x_val_batch, y_val_batch in val_data:
                x_val_batch, y_val_batch = x_val_batch.to(device), y_val_batch.to(device)
                
                y_pred = model(x_val_batch)
                loss = F.cross_entropy(y_pred, y_val_batch)
                acc = (torch.argmax(y_pred, dim=1) == y_val_batch).float().mean().item()
                 
                epoch_val_loss.append(loss.item())
                epoch_val_accuracy.append(acc)

            val_losses.append(np.mean(epoch_val_loss))
            val_accuracy.append(np.mean(epoch_val_accuracy))

        print(f"Epoch {epoch} | loss {np.mean(epoch_val_loss):.4f} | accuracy {np.mean(epoch_val_accuracy):.4f}")

    return train_losses, val_losses, val_accuracy

#test
def test_model(model, test_data):
    model.eval()
    
    test_losses = []
    test_accuracy = []

    all_imgs, all_true, all_pred = [], [], []

    with torch.no_grad():
        for x_test_batch, y_test_batch in test_data:
            x_test_batch, y_test_batch = x_test_batch.to(device), y_test_batch.to(device)

            y_pred = model(x_test_batch)
            loss = F.cross_entropy(y_pred, y_test_batch)
            preds = torch.argmax(y_pred, dim=1) 
            accuracy = (preds == y_test_batch).float().mean().item()

            test_losses.append(loss.item())
            test_accuracy.append(accuracy)

            all_imgs.append(x_test_batch.cpu())
            all_true.append(y_test_batch.cpu())
            all_pred.append(preds)

    print(f"test results:")
    print(f"Loss : {np.mean(test_losses):.4}")
    print(f"accuracy : {np.mean(test_accuracy):.4}")

    all_imgs = torch.cat(all_imgs)
    all_true = torch.cat(all_true)
    all_pred = torch.cat(all_pred)

    return all_imgs, all_true, all_pred


if __name__ == '__main__':
    train_loader, val_loader, test_loader, classes = get_loaders()
    cnn = CNN(device=device)
    optimizer = torch.optim.SGD(cnn.parameters(), lr=0.05)

    epoch_list = list(range(1, epochs + 1))
    
    tr_loss, vl_loss, vl_acc = run_epoch(
        model=cnn, 
        optimizer=optimizer, 
        epochs=epochs, 
        train_data=train_loader, 
        val_data=val_loader
    )

    plot_train(tr_loss, vl_loss, vl_acc, epoch_list)

    all_imgs, all_true, all_pred = test_model(cnn, test_loader)

    plot_test(
        imgs=all_imgs, 
        true_labels=all_true, 
        preds=all_pred, 
        classes=test_loader.dataset.classes, 
        num_correct=5,  
        num_wrong=5     
    )

    torch.save(cnn.state_dict(), "cnn_weigths.pth")
    