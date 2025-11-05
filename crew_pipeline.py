
import os
from typing import Tuple, Dict, Any, List
from pydantic import BaseModel
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from tools.search_tool import web_search_tool
from tools.image_api import generate_images_from_prompts

# ---------------------------
# Model selector
# ---------------------------
def _select_llm(use_openai: bool, ollama_model: str | None):
    if use_openai and os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.4)
    if ollama_model:
        return ChatOllama(model=ollama_model, temperature=0.4)
    # Fallback to local if provided, else OpenAI (may error without key)
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    return ChatOllama(model="llama3.1", temperature=0.5)

# ---------------------------
# Shared memory container
# ---------------------------
class IGPackage(BaseModel):
    topic: str
    research_points: List[str] = []
    short_caption: str = ""
    long_caption: str = ""
    hashtags: List[str] = []
    image_prompts: List[str] = []
    images: List[Dict[str, Any]] = []  # {prompt, path or url}

# ---------------------------
# Build crew
# ---------------------------
def build_crew_and_tasks(topic: str, use_openai: bool, ollama_model: str | None, images_to_generate: int = 2):
    llm = _select_llm(use_openai, ollama_model)
    package = IGPackage(topic=topic)

    # Agents
    researcher = Agent(
        role="Researcher",
        goal=f"Collect concise, factual key points about: {topic}",
        backstory="You are skilled at extracting up-to-date insights and facts from reputable sources.",
        allow_delegation=False,
        verbose=True,
        tools=[web_search_tool],
        llm=llm
    )

    writer = Agent(
        role="Content Writer",
        goal="Write engaging Instagram captions with a friendly, concise tone.",
        backstory="You create catchy captions, mix short hooks and longer value-packed versions with CTAs and hashtags.",
        allow_delegation=False,
        verbose=True,
        llm=llm
    )

    reviewer = Agent(
        role="Reviewer",
        goal="Review and edit captions for clarity, grammar, tone, and engagement.",
        backstory="You are a sharp editor who improves readability and ensures appropriate style for Instagram.",
        allow_delegation=False,
        verbose=True,
        llm=llm
    )

    prompter = Agent(
        role="Image Prompt Designer",
        goal="Create 2–3 detailed, aesthetic image prompts for text-to-image models.",
        backstory="You design visually compelling prompts with style, camera, lighting, mood, and composition details.",
        allow_delegation=False,
        verbose=True,
        llm=llm
    )

    # Tasks
    research_task = Task(
        description=f"""Research the topic: '{topic}'.
- Use the web_search_tool to gather 5–8 concise bullets with real facts, trends, stats, or examples.
- Keep each bullet 1–2 lines.
Return only a Python list of strings.
""",
        agent=researcher,
        expected_output="Python list of 5–8 short bullets.",
        output_json=True
    )

    write_task = Task(
        description=f"""Using the research bullets, write:
1) A short hook caption (max 150 chars)
2) A long caption (120–220 words) with value + simple structure
3) A strong CTA (e.g., 'Follow for more' or 'Comment your thoughts')
4) 10–15 relevant hashtags (lowercase, no numbering)

Return JSON: {{"short_caption": "...", "long_caption": "...", "cta": "...", "hashtags": ["..."]}}
""",
        agent=writer,
        expected_output="JSON with short_caption, long_caption, cta, hashtags",
        output_json=True
    )

    review_task = Task(
        description=f"""Review and improve the captions and hashtags for the topic '{topic}'.
- Fix grammar, ensure clarity, upbeat tone, and IG-appropriate formatting.
- Keep short caption under 150 chars; keep long caption 120–220 words.
- Ensure hashtags are topical and varied.

Return JSON with the same keys, edited where needed.
""",
        agent=reviewer,
        expected_output="JSON with short_caption, long_caption, cta, hashtags",
        output_json=True
    )

    prompt_task = Task(
        description=f"""Create 2–3 **detailed** text-to-image prompts for the topic '{topic}'.
Each prompt must include: subject, setting, style, camera, lens, lighting, mood, and aspect ratio.
Return JSON: {{"prompts": ["...", "..."]}}
""",
        agent=prompter,
        expected_output="JSON with 'prompts' key.",
        output_json=True
    )

    # Process orchestration
    crew = Crew(
        agents=[researcher, writer, reviewer, prompter],
        tasks=[research_task, write_task, review_task, prompt_task],
        process=Process.sequential,
        verbose=True,
        memory=True
    )

    # Let CrewAI run; then postprocess to call image API if configured
    def run_and_collect():
        result = crew.kickoff()

        # Extract structured content
        try:
            package.research_points = result[research_task.id] if isinstance(result[research_task.id], list) else []
        except Exception:
            pass
        try:
            write_out = result[write_task.id] if isinstance(result[write_task.id], dict) else {}
        except Exception:
            write_out = {}
        try:
            review_out = result[review_task.id] if isinstance(result[review_task.id], dict) else {}
        except Exception:
            review_out = write_out

        package.short_caption = review_out.get("short_caption") or write_out.get("short_caption") or ""
        package.long_caption = review_out.get("long_caption") or write_out.get("long_caption") or ""
        cta = review_out.get("cta") or write_out.get("cta") or ""
        if cta:
            package.long_caption = package.long_caption.strip() + "\n\n" + cta
        package.hashtags = review_out.get("hashtags") or write_out.get("hashtags") or []

        try:
            prompt_out = result[prompt_task.id] if isinstance(result[prompt_task.id], dict) else {}
            package.image_prompts = prompt_out.get("prompts", [])[:3]
        except Exception:
            package.image_prompts = []

        # Generate images if API keys available
        if package.image_prompts:
            images = generate_images_from_prompts(package.image_prompts, max_images=3)
            package.images = images

        # Return as dict for saving
        d = package.model_dump()
        return d

    # Wrap actual `kickoff` behavior:
    class _CrewWrapper:
        def kickoff(self):
            return run_and_collect()

    return _CrewWrapper(), (research_task, write_task, review_task, prompt_task)
