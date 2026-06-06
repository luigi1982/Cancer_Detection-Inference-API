import torch
import math
import os
from torch import nn
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from model.src.metrics import compute_metrics


def train_loop(model, experiment_name, train_loader, test_loader, device='cpu', epochs=10, lr=1e-3):

    ### test if google drive is connected
    save_path = "/content/drive/MyDrive/test.pt"
    torch.save({
        "this is a test": "this is a test"
    }, save_path)

    ### create a directory where models are saved
    save_path = f"/content/drive/MyDrive/Projects/Cancer_Detection-Inference-API/model/runs/{experiment_name}"
    os.makedirs(save_path, exist_ok=True)

    # define the loss function
    loss_function = nn.BCEWithLogitsLoss()

    # initialize the adam optimizer
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    # lists to keep track of all metrics
    train_loss = []
    test_loss = []
    roc_auc = []
    precision = []
    sensitivity = []
    specificity = []
    f1_score = []
    balanced_accuracy = []
    mcc = []
    classes_per_epoch = []

    #keep track of the lowest test loss
    minimum_test_loss = None


    if 'cuda' in device:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    for epoch in range(epochs):

        running_train_loss = 0.0
        running_test_loss = 0.0

        model.train()

        for batch in tqdm(train_loader, total=len(train_loader)):

            x = batch[0].to(device, non_blocking=True, memory_format=torch.channels_last)
            y = batch[1].to(device, non_blocking=True).float()

            # zero the gradient
            optim.zero_grad(set_to_none=True)

            # forward pass
            # use bfloat to save computational power
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(x)

            # compute the loss
            loss = loss_function(out.squeeze(), y.squeeze())

            # backpropagate the error
            loss.backward()

            # update the weights
            optim.step()

            running_train_loss += loss.item()

        # report the train loss
        running_train_loss /= len(train_loader)
        print(f"[{epoch+1}/{epochs}] Train Loss: {running_train_loss:.3f}")

        all_targets = []
        all_scores = []
        classes = {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0}

        model.eval()

        with torch.inference_mode():

            for batch in tqdm(test_loader, total=len(test_loader)):

                x = batch[0].to(device, non_blocking=True, memory_format=torch.channels_last)
                y = batch[1].to(device, non_blocking=True).float()

                # forward pass
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)

                logits = logits.squeeze()
                y = y.squeeze()

                # compute the loss
                loss = loss_function(logits, y)

                running_test_loss += loss.item()

                # store predictions and labels for ROC-AUC
                all_scores.append(logits.detach().float().cpu())
                all_targets.append(y.detach().float().cpu())

                # get the label from the prediction
                label_pred = torch.round(torch.sigmoid(logits))

                # get the TPs, FPs, TNs, FNs
                tp = torch.sum(label_pred[y == 1])
                fp = torch.sum(label_pred[y == 0])
                fn = torch.sum(y) - tp

                classes['TP'] += tp.item()
                classes['FP'] += fp.item()
                classes['FN'] += fn.item()
                classes['TN'] += y.numel() - tp.item() - fp.item() - fn.item()

        # compute roc - auc
        all_scores = torch.cat(all_scores).numpy()
        all_targets = torch.cat(all_targets).numpy()
        test_auc = roc_auc_score(all_targets, all_scores)

        # compute other metrics
        test_precision, test_sensitivity, test_specificity, test_f1_score, test_balanced_accuracy, test_mcc = compute_metrics(classes)
        roc_auc.append(test_auc)
        precision.append(test_precision)
        sensitivity.append(test_sensitivity)
        specificity.append(test_specificity)
        f1_score.append(test_f1_score)
        balanced_accuracy.append(test_balanced_accuracy)
        mcc.append(test_mcc)

        classes_per_epoch.append(classes)

        # append train and test loss
        running_test_loss /= len(test_loader)
        train_loss.append(running_train_loss)
        test_loss.append(running_test_loss)

        # report the test loss
        print(f"[{epoch+1}/{epochs}] Test Loss: {running_test_loss:.3f}")

        # check if current model is the best in terms of test loss
        if not minimum_test_loss or running_test_loss < minimum_test_loss:

            # save model  
            save_path = f"/content/drive/MyDrive/Projects/Cancer_Detection-Inference-API/model/runs/{experiment_name}/best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict()
            }, save_path)

            # update test error
            minimum_test_loss = running_test_loss

            print("Saved best Model.")

    # save the model
    save_path = f"/content/drive/MyDrive/Projects/Cancer_Detection-Inference-API/runs/{experiment_name}/stats.pth"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optim.state_dict(),
        'train_loss': train_loss,
        'test_loss': test_loss,
        'roc_auc': roc_auc,
        'precision': precision,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'f1_score': f1_score,
        'balanced_accuracy': balanced_accuracy,
        'mcc': mcc,
    }, save_path)