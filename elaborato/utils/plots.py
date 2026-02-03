import matplotlib.pyplot as plt


def plot_training_results(train_losses, val_losses, train_accs, val_accs):
    _, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(train_losses, label="Train Loss")
    ax[0].plot(val_losses, label="Val Loss")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(train_accs, label="Train Acc")
    ax[1].plot(val_accs, label="Val Acc")
    ax[1].set_title("Accuracy")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("../training_curves.png", dpi=200)
    plt.show()
