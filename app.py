import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from torch_model import Generator  # adjust import if needed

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
# FUNCTION TO GENERATE IMAGE
# ---------------------------
def generate_single_image(attr_dict):
    z = torch.randn(1, LATENT_DIM, device=DEVICE)

    # Pick first attribute that is 1 for conditional label
    label_idx = 0
    for i, attr in enumerate(SELECTED_ATTRS):
        if attr_dict.get(attr, 0) == 1:
            label_idx = i
            break

    label_tensor = torch.tensor([label_idx], device=DEVICE)
    with torch.no_grad():
        gen_img = generator(z, label_tensor)

    # Convert tensor to PIL Image
    img = gen_img.squeeze(0).cpu()
    img = (img + 1) / 2  # denormalize to [0,1]
    img = transforms.ToPILImage()(img)
    return img

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.title("🎨 CelebA Conditional Generator (15 Attributes)")
st.write("Select attributes to generate a face:")

# Create checkboxes for each attribute
attr_dict = {}
cols = st.columns(5)
for i, attr in enumerate(SELECTED_ATTRS):
    with cols[i % 5]:
        attr_dict[attr] = st.checkbox(attr, value=False)

if st.button("Generate"):
    with st.spinner("Generating..."):
        img = generate_single_image(attr_dict)
        st.image(img, caption="Generated Image", use_column_width=True)
