import torch
from torchvision.utils import save_image
from torch_model import Generator  # adjust import path if needed

# ---------------------------
# CONFIG
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 64
LATENT_DIM = 100
NUM_ATTRS = 15
SELECTED_ATTRS = [
    "Smiling", "Male", "Young", "Eyeglasses", "Blond_Hair",
    "Black_Hair", "Brown_Hair", "Wavy_Hair", "No_Beard",
    "Mustache", "Bangs", "Receding_Hairline", "Heavy_Makeup",
    "High_Cheekbones", "Oval_Face"
]

# ---------------------------
# INIT GENERATOR
# ---------------------------
generator = Generator(LATENT_DIM, NUM_ATTRS).to(DEVICE)
generator.load_state_dict(torch.load("models/generator_epoch24.pth", map_location=DEVICE))
generator.eval()

# ---------------------------
# FUNCTION TO GENERATE SINGLE IMAGE
# ---------------------------
def generate_single_image(attr_dict, save_path="generated_single.png"):
    """
    attr_dict: dictionary with keys = SELECTED_ATTRS, values = 0 or 1
               e.g., {"Smiling":1, "Male":0, ...}
    """
    z = torch.randn(1, LATENT_DIM, device=DEVICE)

    # Convert attribute dict to label index
    label_idx = 0
    for i, attr in enumerate(SELECTED_ATTRS):
        if attr_dict.get(attr, 0) == 1:
            label_idx = i
            break
    label_tensor = torch.tensor([label_idx], device=DEVICE)

    with torch.no_grad():
        gen_img = generator(z, label_tensor)

    save_image(gen_img, save_path, normalize=True)
    print(f"✅ Generated image saved at '{save_path}'")

# ---------------------------
# EXAMPLE USAGE
# ---------------------------
if __name__ == "__main__":
    # Example: set desired attributes
    attributes = {
        "Smiling": 1,
        "Male": 0,
        "Young": 1,
        "Eyeglasses": 0,
        "Blond_Hair": 0,
        "Black_Hair": 1,
        "Brown_Hair": 0,
        "Wavy_Hair": 0,
        "No_Beard": 0,
        "Mustache": 1,
        "Bangs": 1,
        "Receding_Hairline": 0,
        "Heavy_Makeup": 1,
        "High_Cheekbones": 0,
        "Oval_Face": 1
    }

    generate_single_image(attributes)
