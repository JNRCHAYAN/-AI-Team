# tools/search_tool.py
from duckduckgo_search import DDGS
from crewai_tools import tool

def _ddg_snippets(query: str, max_results: int = 6) -> list[str]:
    out = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            title = (r.get("title") or "").strip()
            body = (r.get("body") or "").strip()
            href = (r.get("href") or "").strip()
            if title or body:
                snippet = f"{title}: {body}".strip(": ").strip()
                if href:
                    snippet += f" (Source: {href})"
                out.append(snippet)
    return out or ["No results found. Try a different query."]

@tool("web_search", "Use to fetch recent info about a topic from the web.")
def web_search_tool(query: str) -> str:
    """
    Returns concise web snippets for the given query, joined as lines.
    """
    snippets = _ddg_snippets(query, max_results=6)
    return "\n".join(f"• {s}" for s in snippets)
