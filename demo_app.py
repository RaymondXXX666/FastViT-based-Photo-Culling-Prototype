import streamlit as st
from PIL import Image
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm

MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")

SHARP_KEEP_THRESHOLD = 0.85
SHARP_REJECT_THRESHOLD = 0.40

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=len(classes),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, classes

def make_decision(sharp_prob):
    if sharp_prob >= SHARP_KEEP_THRESHOLD:
        return "KEEP"
    elif sharp_prob <= SHARP_REJECT_THRESHOLD:
        return "REJECT"
    else:
        return "REVIEW"

st.title("FastViT Photo Culling Assistant")
st.write("Upload a photo to classify it as KEEP, REJECT, or REVIEW.")

uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    model, classes = load_model()

    sharp_idx = classes.index("sharp")
    blurry_idx = classes.index("blurry")

    x = tfms(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

    sharp_prob = probs[sharp_idx].item()
    blurry_prob = probs[blurry_idx].item()
    decision = make_decision(sharp_prob)

    st.subheader(f"Decision: {decision}")

    st.write(f"Sharp probability: `{sharp_prob:.4f}`")
    st.write(f"Blurry probability: `{blurry_prob:.4f}`")

    st.progress(sharp_prob)

    if decision == "KEEP":
        st.success("The model is confident this image is sharp enough.")
    elif decision == "REJECT":
        st.error("The model believes this image is likely blurry.")
    else:
        st.warning("The image is uncertain or borderline. Human review recommended.")