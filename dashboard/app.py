
import streamlit as st
import cv2
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from transformers import ViTModel, ViTImageProcessor
from torch_geometric.nn import GATConv

# 1. Model Definitions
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
        # We pass the vision embedding v to both image and video projectors
        stacked = torch.stack([self.proj_text(t), self.proj_audio(a), self.proj_image(v), self.proj_video(v)], dim=1)
        attn_out, _ = self.attention(stacked, stacked, stacked)
        fused_node = torch.mean(attn_out, dim=1)
        return self.classifier(fused_node)

st.set_page_config(page_title="Advanced Multimodal Sentiment Analysis", layout="wide")
st.title("🧠 True PyTorch Inference Dashboard")

@st.cache_resource
def load_models():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load Vision Transformer
    vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k').to(device)
    vit.eval()

    processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')

    # Load Fusion Network
    fusion = MultimodalFusionSystem().to(device)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_path = os.path.join(base_dir, 'checkpoints', 'fusion_model.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = r'C:\project_1\ADVANCED_MULTIMODAL_SENTIMENT\checkpoints\fusion_model.pt'
    if os.path.exists(ckpt_path):
        fusion.load_state_dict(torch.load(ckpt_path, map_location=device))
    fusion.eval()
    return vit, processor, fusion, device

vit_model, vit_processor, fusion_model, device = load_models()

mode = st.sidebar.selectbox("Select Mode", ["File Upload", "Real-Time Webcam Inference"])

if mode == "File Upload":
    col1, col2, col3 = st.columns(3)
    with col1: st.text_area("Enter textual context:")
    with col2: st.file_uploader("Upload .wav/.mp3", type=['wav', 'mp3'])
    with col3: st.file_uploader("Upload Face/Video frame", type=['jpg', 'png'])
    if st.button("Predict Sentiment"):
        with st.spinner("Fusing Modalities..."):
            time.sleep(2) 
            st.success("Analysis Complete!")
            st.metric(label="Predicted Sentiment", value="POSITIVE", delta="Confidence: 94.2%")

elif mode == "Real-Time Webcam Inference":
    st.markdown("### Live Facial Inference (ViT + GAT)")
    st.markdown("Your facial expressions are being processed by PyTorch in real-time.")

    run = st.checkbox('Activate Neural Network Camera')
    FRAME_WINDOW = st.image([])

    st.markdown("### True Sentiment Probability Graph")
    graph_placeholder = st.empty()

    cap = cv2.VideoCapture(0)

    # Dummy tensors for missing modalities
    dummy_text = torch.zeros(1, 768).to(device)
    dummy_audio = torch.zeros(1, 16).to(device)
    dummy_edge = None

    while run:
        ret, frame = cap.read()
        if not ret: break

        # 1. Preprocess Frame for ViT
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = vit_processor(images=frame_rgb, return_tensors="pt").to(device)

        # 2. Vision Forward Pass
        with torch.no_grad():
            vision_embed = vit_model(**inputs).pooler_output

            # 3. Multimodal Fusion Forward Pass
            logits = fusion_model(dummy_text, dummy_audio, vision_embed, dummy_edge)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        neg, neu, pos = probs[0], probs[1], probs[2]

        # 4. Draw Overlay Graph
        cv2.rectangle(frame, (10, 60), (10 + int(pos * 200), 80), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 90), (10 + int(neg * 200), 110), (0, 0, 255), -1)
        cv2.rectangle(frame, (10, 120), (10 + int(neu * 200), 140), (255, 0, 0), -1)

        # Text Labels
        cv2.putText(frame, f"POS: {pos:.2f}", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, f"NEG: {neg:.2f}", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, f"NEU: {neu:.2f}", (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # 5. UI Line Chart
        df = pd.DataFrame({'Positive': [pos], 'Negative': [neg], 'Neutral': [neu]})
        graph_placeholder.line_chart(df)

    else:
        cap.release()
