import torch
from matplotlib import pyplot as plt
import numpy as np


### create a confusion matrix from FP, TP, FN, TN
def confusion_matrix(classes):

    cm = np.array([[classes['FP'], classes['TP']], [classes['TN'], classes['FN']]])

    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap='Blues')

    # Axis ticks and labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Pred 1', 'Pred 0'])
    ax.set_xticklabels(['True 0', 'True 1'])

    # Annotate each cell
    labels = [['FP', 'TP'],
                ['TN', 'FN']]

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{int(cm[i, j])}",
                    ha='center', va='center')

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("True label")
    ax.set_ylabel("Predicted label")

    plt.colorbar(im)
    plt.show()


### compare multiple models and experiments
def compare_exps(exps, labels):

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    fig, axes = plt.subplots(1, 5, figsize=(12, 5), constrained_layout=True)

    for ax in axes:
        ax.set_box_aspect(1)

    for exp, label in zip(exps, labels):

        mmsen_stats = torch.load('/content/drive/MyDrive/'+exp+'.pth', weights_only=False, map_location=torch.device(device))

        # test loss
        test_loss_mmsen = mmsen_stats['test_loss']
        # roc - auc
        roc_auc_mmsen = mmsen_stats['roc_auc']
        # precision
        precision_mmsen = mmsen_stats['precision']
        # sensitivity
        sensitivity_mmsen = mmsen_stats['sensitivity']
        # specifity
        specifity_mmsen = mmsen_stats['specificity']

        axes[0].plot(test_loss_mmsen, 'o-', label=label)
        axes[1].plot(roc_auc_mmsen, 'o-', label=label)
        axes[2].plot(precision_mmsen, 'o-', label=label)
        axes[3].plot(sensitivity_mmsen, 'o-', label=label)
        axes[4].plot(specifity_mmsen, 'o-', label=label)

        axes[0].set_title('Test Loss')
        axes[1].set_title('ROC-AUC')
        axes[2].set_title('Precision')
        axes[3].set_title('Sensitivity')
        axes[4].set_title('Specifity')

    plt.tight_layout()
    plt.legend()
    plt.show()