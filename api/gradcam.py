import base64
import io

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


DISPLAY_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activation
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):

        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(input_tensor)

            score = logits[:, class_idx].sum()
            score.backward()

        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors.")

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * activations
        ).sum(dim=1)

        cam = torch.relu(cam)

        cam = cam[0].cpu().numpy()

        cam -= cam.min()

        max_value = cam.max()

        if max_value > 0:
            cam /= max_value

        cam_image = Image.fromarray(
            np.uint8(cam * 255)
        )

        cam_image = cam_image.resize(
            (224, 224),
            Image.Resampling.BILINEAR,
        )

        return np.asarray(
            cam_image,
            dtype=np.float32,
        ) / 255.0

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def create_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:

    base = DISPLAY_TRANSFORM(
        original_image.convert("RGB")
    )

    base_array = np.asarray(
        base,
        dtype=np.float32,
    )

    heatmap = np.clip(
        heatmap,
        0.0,
        1.0,
    )

    heatmap = heatmap[..., None]

    red = np.zeros_like(base_array)
    red[..., 0] = 255.0

    blend_strength = alpha * heatmap

    overlay = (
        base_array * (1.0 - blend_strength)
        + red * blend_strength
    )

    overlay = np.clip(
        overlay,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(overlay)


def image_to_base64(
    image: Image.Image,
) -> str:

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return encoded