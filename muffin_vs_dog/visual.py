import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_test(
        imgs, 
        true_labels, 
        preds, 
        classes, 
        num_correct=5,  
        num_wrong=5     
        ):
    correct_mask = true_labels == preds
    wrong_mask = true_labels != preds

    correct_idx = correct_mask.nonzero(as_tuple=True)[0][:num_correct]
    wrong_idx = wrong_mask.nonzero(as_tuple=True)[0][:num_wrong]

    #unnormalizate
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    total_rows = 2 if len(wrong_idx) > 0 else 1
    fig, ax = plt.subplots(total_rows, max(num_correct, num_wrong), squeeze=False)

    def draw(ax, idx, color):
        img = imgs[idx].permute(1, 2, 0).numpy()
        img = np.clip(std * img + mean, 0, 1)
        ax.imshow(img)
        true = classes[true_labels[idx].item()]
        pred = classes[preds[idx].item()]
        ax.set_title(f"true: {true}\npred: {pred}", color=color)
        ax.axis('off')

    for i, idx in enumerate(correct_idx):
        draw(ax[0, i], idx, color='green')

    for i, idx in enumerate(wrong_idx):
        draw(ax[1, i], idx, color='red')

    plt.tight_layout()
    plt.show()
    

def plot_train(train_losses, val_losses, val_accuracy, epochs):
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(1, 2)
    
    ax[0].plot(epochs, train_losses, label='train_loss', color='blue', marker='o')
    ax[0].plot(epochs, val_losses, label='val_loss', color='orange', marker='s')
    ax[0].set_title('Loss')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].legend()
    
    ax[1].plot(epochs, val_accuracy, label='Val Accuracy', color='green', marker='^')
    ax[1].set_title('Validation Accuracy')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Accuracy')
    ax[1].set_ylim(0, 1.05) 
    ax[1].legend()
    
    plt.tight_layout()
    plt.show()