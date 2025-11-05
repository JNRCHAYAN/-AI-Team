
import os
import json
import argparse
from crew_pipeline import build_crew_and_tasks

def main():
    parser = argparse.ArgumentParser(description="CrewAI Instagram Content Team")
    parser.add_argument("--topic", required=True, help="Topic to create content for")
    parser.add_argument("--images", type=int, default=2, help="Number of images to generate (0-3)")
    parser.add_argument("--use-openai", action="store_true", help="Use OpenAI backend (needs OPENAI_API_KEY)")
    parser.add_argument("--ollama-model", default=None, help="Use Ollama model name (e.g., llama3.1)")
    parser.add_argument("--save", default="outputs/last_run.json", help="Where to save JSON output")

    args = parser.parse_args()
    os.makedirs("outputs", exist_ok=True)

    crew, tasks = build_crew_and_tasks(
        topic=args.topic,
        use_openai=args.use_openai,
        ollama_model=args.ollama_model,
        images_to_generate=max(0, min(3, args.images))
    )
    result = crew.kickoff()

    # Save structured result
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n✅ Done. Saved:", args.save)

if __name__ == "__main__":
    main()
