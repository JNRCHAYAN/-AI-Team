
import os
import json
import streamlit as st
from crew_pipeline import build_crew_and_tasks

st.set_page_config(page_title="CrewAI Instagram Team", page_icon="📱", layout="centered")
st.title("📱 CrewAI Instagram Content Team")

with st.expander("What this does"):
    st.write("""
**Pipeline:** Research → Writer → Reviewer → Image Prompt Generator → (optional) Image API  
Outputs: Short/Long captions, hashtags, 2–3 image prompts, and images (if API keys configured).
""")

topic = st.text_input("Enter a topic", value="AI in Healthcare")
col1, col2 = st.columns(2)
with col1:
    use_openai = st.checkbox("Use OpenAI backend", value=False, help="Requires OPENAI_API_KEY")
with col2:
    ollama_model = st.text_input("Ollama model (leave blank to skip)", value="")

images_to_generate = st.slider("Images to generate", 0, 3, 2, 1)
run = st.button("Run Team", type="primary")

if run:
    with st.spinner("Running crew..."):
        crew, tasks = build_crew_and_tasks(
            topic=topic,
            use_openai=use_openai,
            ollama_model=ollama_model or None,
            images_to_generate=images_to_generate,
        )
        result = crew.kickoff()

    st.success("Done!")
    st.json(result)

    # Show images if any
    images = result.get("images", [])
    if images:
        st.subheader("Generated Images")
        for im in images:
            if os.path.exists(im.get("path", "")):
                st.image(im["path"], caption=im.get("prompt","image"))
            else:
                st.write(f"(Image path missing: {im})")
