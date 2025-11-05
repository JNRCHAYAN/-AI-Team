
# 📱 CrewAI Instagram Content Team — Research → Write → Review → Image Prompts

A 4-agent pipeline (using **CrewAI**) that collaborates to produce **Instagram-ready content** for any topic:

1. **Research Agent** — gathers key points from the web  
2. **Content Writer Agent** — drafts short/long captions + CTA + hashtags  
3. **Reviewer Agent** — edits for clarity, tone, engagement, grammar  
4. **Image Prompt Generator Agent** — produces 2–3 detailed prompts for text-to-image models

Optionally, the pipeline will call an **image generation API** (Segmind or Replicate) to generate 2–3 images from the prompts.

---

## ✨ What you get
- **CLI**: `python run.py --topic "AI in Healthcare" --images 3`
- **Streamlit app**: `streamlit run app.py`
- **Outputs** saved to `./outputs/` as JSON + images.

---

## 🚀 Quickstart

### 1) Install (Python 3.10+ recommended)
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Set your model backend
You can use **OpenAI** or **Ollama**.

**OpenAI** (recommended for best quality):
```bash
# PowerShell (Windows)
setx OPENAI_API_KEY "sk-..."
# macOS/Linux
export OPENAI_API_KEY="sk-..."
```

**Ollama** (local, free)
- Install Ollama: https://ollama.com
- Pull a chat model, e.g.:
```bash
ollama pull llama3.1
```
- In the app, choose `OLLAMA_MODEL=llama3.1` or pass `--ollama-model llama3.1`

> The project uses **LangChain** chat wrappers inside CrewAI to support OpenAI or Ollama seamlessly.

### 3) (Optional) Image API
Choose one and set its key as an environment variable:

**Segmind** (text-to-image):
- Get a key: https://segmind.com/
- Set: `SEGMIND_API_KEY=...`

**Replicate** (e.g., SDXL):
- Get a key: https://replicate.com/
- Set: `REPLICATE_API_TOKEN=...`

If **no key is provided**, the app still runs and **skips image generation**, but you’ll still get the **prompts**.

---

## 🔧 Run

### CLI
```bash
python run.py --topic "The Future of Electric Cars" --images 3 --use-openai
# or
python run.py --topic "Digital Nomad Lifestyle" --images 2 --ollama-model llama3.1
```

### Streamlit UI
```bash
streamlit run app.py
```

---

## 📂 Project Structure
```
app.py                 # Streamlit UI
run.py                 # CLI entry point
crew_pipeline.py       # CrewAI agents, tasks, and orchestration
tools/search_tool.py   # DuckDuckGo web search
tools/image_api.py     # Segmind/Replicate image generation adapters
outputs/               # JSON + images saved here
requirements.txt
README.md
```

---

## ✅ Deliverables (per run)
- **Caption (short + long)**
- **Reviewed hashtags**
- **2–3 image prompts** (and generated images if an image API key provided)

---

## 🧪 Notes
- Web search uses DuckDuckGo (no API key) for concise snippets.
- You can customize agent prompts in `crew_pipeline.py`.
- For purely offline runs, select **Ollama** and skip image generation.

MIT License
