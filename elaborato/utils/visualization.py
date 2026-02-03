import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_gradcam_comparison(image, adv_image, cam, cam_adv, pred, pred_adv):
    _, axs = plt.subplots(1, 4, figsize=(16, 4))

    def denorm(img):
        img = img.transpose(1, 2, 0)
        return np.clip((img * 0.5) + 0.5, 0, 1)

    axs[0].imshow(denorm(image))
    axs[0].set_title(f"Originale (Pred {pred})")

    axs[1].imshow(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET))
    axs[1].set_title("Grad-CAM")

    axs[2].imshow(denorm(adv_image))
    axs[2].set_title(f"Adversarial (Pred {pred_adv})")

    axs[3].imshow(cv2.applyColorMap(np.uint8(255 * cam_adv), cv2.COLORMAP_JET))
    axs[3].set_title("Grad-CAM Adv")

    for ax in axs:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        "../gradcam_clean_vs_adv_eps_0.1.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.show()
