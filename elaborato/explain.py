import torch
import torch.nn as nn

from attacks.fgsm import fgsm_attack
from data.cifar10_loader import get_dataloaders
from models.cnn import SimpleCNN
from utils.visualization import show_gradcam_comparison
from xai.gradcam import GradCAM


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, test_loader = get_dataloaders()
    images, labels = next(iter(test_loader))

    image = images[0].unsqueeze(0).to(device)
    label = labels[0].to(device)

    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    image.requires_grad = True

    gradcam = GradCAM(model, model.features[-1])

    output = model(image)
    pred = output.argmax(dim=1).item()
    cam = gradcam.generate(image, pred)

    loss = nn.CrossEntropyLoss()(output, label.unsqueeze(0))
    model.zero_grad()
    loss.backward()

    adv_image = fgsm_attack(image, epsilon=0.1, data_grad=image.grad)

    adv_output = model(adv_image)
    pred_adv = adv_output.argmax(dim=1).item()
    cam_adv = gradcam.generate(adv_image, pred_adv)

    show_gradcam_comparison(
        image.squeeze().detach().cpu().numpy(),
        adv_image.squeeze().detach().cpu().numpy(),
        cam,
        cam_adv,
        pred,
        pred_adv
    )


if __name__ == "__main__":
    main()
