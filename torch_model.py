import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image
import pandas as pd
from PIL import Image

class CelebASubset(Dataset):
    def __init__(self, img_dir, attr_csv, selected_attrs, data_limit=25000, transform=None):
        self.img_dir = img_dir
        self.df = pd.read_csv(attr_csv)[:data_limit]
        self.transform = transform
        self.selected_attrs = selected_attrs

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_id"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        attrs = row[self.selected_attrs].astype(int).values
        attrs = torch.tensor((attrs + 1) // 2, dtype=torch.long)
        label_idx = torch.randint(0, len(self.selected_attrs), (1,)).item()
        return image, label_idx
    
# ---------------------------
# MODELS (same as yours)
# ---------------------------
IMAGE_SIZE = 64
class Generator(nn.Module):
    def __init__(self, latent_dim, num_classes):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        input_dim = latent_dim + num_classes
        self.init_size = IMAGE_SIZE // 4
        self.fc = nn.Linear(input_dim, 128 * self.init_size * self.init_size)

        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128, 0.8),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64, 0.8),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        gen_input = torch.cat((noise, self.label_emb(labels)), -1)
        out = self.fc(gen_input)
        out = out.view(out.size(0), 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class Discriminator(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Conv2d(3 + num_classes, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 0),
        )

    def forward(self, img, labels):
        labels = self.label_emb(labels).unsqueeze(2).unsqueeze(3)
        labels = labels.repeat(1, 1, img.size(2), img.size(3))
        d_in = torch.cat((img, labels), 1)
        out = self.model(d_in)              # shape: (B,1,H,W)
        return out.view(out.size(0), -1).mean(1, keepdim=True)  # <-- 1 logit per image



if __name__ == "__main__":
    import os
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader
    from torchvision.utils import save_image
    import pandas as pd
    from PIL import Image

    # ---------------------------
    # CONFIG
    # ---------------------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    IMAGE_SIZE = 64
    BATCH_SIZE = 64
    LATENT_DIM = 100
    NUM_EPOCHS = 25
    NUM_ATTRS = 10
    DATA_LIMIT = 25000
    LR = 2e-4
    SELECTED_ATTRS = [
        "Smiling", "Male", "Young", "Eyeglasses", "Blond_Hair",
        "Black_Hair", "Brown_Hair", "Wavy_Hair", "No_Beard", "Mustache"
    ]

    

    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    dataset = CelebASubset(
        img_dir="celeba_subset/img_align_celeba",
        attr_csv="list_attr_celeba_25k.csv",
        selected_attrs=SELECTED_ATTRS,
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    # ---------------------------
    # INIT
    # ---------------------------
    generator = Generator(LATENT_DIM, NUM_ATTRS).to(DEVICE)
    discriminator = Discriminator(NUM_ATTRS).to(DEVICE)

    adversarial_loss = nn.BCEWithLogitsLoss()

    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))

    scaler = torch.cuda.amp.GradScaler()

    # ---------------------------
    # TRAIN LOOP
    # ---------------------------
    os.makedirs("images", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    for epoch in range(NUM_EPOCHS):
        for i, (imgs, labels_idx) in enumerate(loader):
            imgs, labels_idx = imgs.to(DEVICE), labels_idx.to(DEVICE)

            valid = torch.ones(imgs.size(0), 1, device=DEVICE)
            fake = torch.zeros(imgs.size(0), 1, device=DEVICE)

            # -----------------
            # Train Generator
            # -----------------
            optimizer_G.zero_grad()
            z = torch.randn(imgs.size(0), LATENT_DIM, device=DEVICE)
            with torch.cuda.amp.autocast():
                gen_imgs = generator(z, labels_idx)
                g_loss = adversarial_loss(discriminator(gen_imgs, labels_idx), valid)

            scaler.scale(g_loss).backward()
            scaler.step(optimizer_G)
            scaler.update()

            # ---------------------
            # Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()
            with torch.cuda.amp.autocast():
                real_loss = adversarial_loss(discriminator(imgs, labels_idx), valid)
                fake_loss = adversarial_loss(discriminator(gen_imgs.detach(), labels_idx), fake)
                d_loss = (real_loss + fake_loss) / 2

            scaler.scale(d_loss).backward()
            scaler.step(optimizer_D)
            scaler.update()

            if i % 200 == 0:
                print(f"[Epoch {epoch}/{NUM_EPOCHS}] [Batch {i}/{len(loader)}] "
                    f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")

        # Save sample images
        z = torch.randn(64, LATENT_DIM, device=DEVICE)
        labels_sample = torch.randint(0, NUM_ATTRS, (64,), device=DEVICE)
        gen_imgs = generator(z, labels_sample)
        save_image(gen_imgs.data[:64], f"images/{epoch}.png", nrow=8, normalize=True)

        # Save models
        torch.save(generator.state_dict(), f"models/generator_epoch{epoch}.pth")
        torch.save(discriminator.state_dict(), f"models/discriminator_epoch{epoch}.pth")

    print("✅ Training finished. Models saved in 'models/' folder.")
