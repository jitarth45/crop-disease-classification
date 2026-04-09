import streamlit as st
from PIL import Image

from config import DATA_PATH
from src.vision import LeafVisionClassifier
from src.knowledge_base import PlantKnowledgeBase
from src.rag_engine import LeafRAGEngine

st.set_page_config(page_title="Leaf Identification + RAG Chatbot", page_icon="🌿", layout="centered")


@st.cache_resource
def load_system():
    kb = PlantKnowledgeBase(DATA_PATH)
    kb.ensure_ready()

    vision_model = LeafVisionClassifier()
    engine = LeafRAGEngine(kb=kb, vision_model=vision_model)
    return engine


def main():
    st.title("🌿 Leaf Identification + Trained Model + JSONL Knowledge")
    st.write(
        "Upload a leaf image. The trained model identifies the leaf, "
        "then the app shows benefits and uses from your JSONL data."
    )

    uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width="stretch")

        if st.button("Analyze Leaf"):
            with st.spinner("Running trained model..."):
                engine = load_system()
                result = engine.answer_from_image(image=image)

            if not result["success"]:
                st.error(result["message"])
                st.subheader("Model Scores")
                for item in result["prediction"]["all_scores"]:
                    st.write(f"- {item['label']}: {item['score']:.2%}")
                return

            st.success(result["message"])

            prediction = result["prediction"]
            st.subheader("Prediction")
            st.write(f"**Predicted Tree:** {prediction['tree_name']}")
            st.write(f"**Confidence:** {prediction['score']:.2%}")

            st.subheader("Answer")
            st.markdown(result["answer"])

            st.subheader("All Class Scores")
            for item in prediction["all_scores"]:
                st.write(f"- {item['label']}: {item['score']:.2%}")


if __name__ == "__main__":
    main()