import streamlit as st
from PIL import Image
from src.inference import predict, load_checkpoint, PREPROCESS
from src.gradcam import make_gradcam

st.set_page_config(page_title="Smart Skin Health AI", page_icon="🔬", layout="wide")
st.title("🔬 Smart Skin Health Detection")
st.caption("Educational computer-vision demo — not a medical diagnosis.")
st.warning("Do not use this tool to diagnose, treat, or rule out any skin condition. Consult a qualified dermatologist for medical concerns.")
uploaded = st.file_uploader("Upload a clear skin image", type=["jpg","jpeg","png","webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2)
    left.image(image, caption="Uploaded image", use_container_width=True)
    try:
        results = predict(image)
        right.subheader("Model output")
        for item in results:
            right.write(f"**{item['class']}** — {item['probability']:.1%}")
            right.progress(min(max(item["probability"], 0.0), 1.0))
        model, classes, device = load_checkpoint()
        overlay, idx = make_gradcam(model, image, device)
        st.subheader("Grad-CAM explanation")
        st.image(overlay, caption=f"Highlighted regions influencing the model's {classes[idx]} output", use_container_width=True)
        st.caption("Heatmaps are approximate model explanations, not evidence that a highlighted area is medically significant.")
    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Could not process image: {e}")
st.subheader("Experimental skin-texture index")
st.write("This starter release does not estimate biological age or diagnose wrinkles. A validated facial-aging dataset and separately evaluated model are required before adding that feature.")
