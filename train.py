import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import numpy as np

# ------------------------------------
# 1. Multimodal Fusion Model Definition
# ------------------------------------
class MultimodalFusionSystem(nn.Module):
    def __init__(self, embed_dim=256, num_classes=3):
        super().__init__()
        self.proj_text = nn.Linear(768, embed_dim)
        self.proj_audio = nn.Linear(16, embed_dim)
        self.proj_image = nn.Linear(768, embed_dim)
        self.proj_video = nn.Linear(768, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, 4, batch_first=True)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, t, a, v, edge_index=None):
        stacked = torch.stack([self.proj_text(t), self.proj_audio(a), self.proj_image(v), self.proj_video(v)], dim=1)
        attn_out, _ = self.attention(stacked, stacked, stacked)
        fused_node = torch.mean(attn_out, dim=1)
        return self.classifier(fused_node)

# ------------------------------------
# 2. Synthetic / Custom Multimodal Dataset
# ------------------------------------
class MultimodalDataset(Dataset):
    def __init__(self, num_samples=1000):
        # Generate synthetic multimodal feature embeddings for demonstration/fine-tuning
        self.text_features = torch.randn(num_samples, 768)
        self.audio_features = torch.randn(num_samples, 16)
        self.vision_features = torch.randn(num_samples, 768)
        
        # Labels: 0 = Negative, 1 = Neutral, 2 = Positive
        self.labels = torch.randint(0, 3, (num_samples,))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'text': self.text_features[idx],
            'audio': self.audio_features[idx],
            'vision': self.vision_features[idx],
            'label': self.labels[idx]
        }

# ------------------------------------
# 3. Main Training Function
# ------------------------------------
def train_model(epochs=10, batch_size=32, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting training on device: {device}")

    # Checkpoint Directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, 'fusion_model.pt')

    # Dataset & Dataloader
    dataset = MultimodalDataset(num_samples=1200)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Initialize Model, Optimizer, Loss
    model = MultimodalFusionSystem().to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            t = batch['text'].to(device)
            a = batch['audio'].to(device)
            v = batch['vision'].to(device)
            y = batch['label'].to(device)

            optimizer.zero_grad()
            logits = model(t, a, v)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * t.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss /= total
        train_acc = correct / total

        # Validation Step
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                t = batch['text'].to(device)
                a = batch['audio'].to(device)
                v = batch['vision'].to(device)
                y = batch['label'].to(device)

                logits = model(t, a, v)
                loss = criterion(logits, y)

                val_loss += loss.item() * t.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")

        # Save Best Model Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f" Saved checkpoint to: {ckpt_path}")

    print(f"\nTraining completed! Final model saved to {ckpt_path}")

if __name__ == '__main__':
    train_model(epochs=10, batch_size=32, lr=1e-4)
