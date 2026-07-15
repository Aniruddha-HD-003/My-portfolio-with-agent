#!/usr/bin/env python3
"""
Portfolio Agent
---------------
Takes a raw, messy description of a project, uses a local Llama model (via Ollama)
to generate a polished title + 3 bullet points as strict JSON, then walks the user
through a two-stage approval flow:

  Stage 1: Approve content -> inject a new project card into index.html
  Stage 2: Approve deployment -> git add/commit/push (e.g. to GitHub Pages)

Requirements:
  pip install ollama
  ollama pull llama3.2
  ollama serve   (usually auto-started by the Ollama app/daemon)

Run:
  python portfolio_agent.py
"""

import json
import re
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

try:
    import ollama
except ImportError:
    print("ERROR: the 'ollama' package is not installed.")
    print("Run:  pip install ollama")
    sys.exit(1)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_NAME = "llama3.2"
HTML_PATH = Path("index.html")
PROJECTS_LOG_PATH = Path("projects.json")
INJECTION_MARKER = "<!-- PROJECTS_HOLDER -->"
MAX_GENERATION_ATTEMPTS = 3

SYSTEM_PROMPT = """You are a precise JSON-generation engine for a software engineer's portfolio.

You will receive a raw, unpolished description of a completed project.

Your ONLY job is to return a single JSON object with EXACTLY this shape, and nothing else:

{
  "title": "string - a compelling, professional project title, max 8 words",
  "bullets": [
    "string - impactful, result-oriented bullet point 1",
    "string - impactful, result-oriented bullet point 2",
    "string - impactful, result-oriented bullet point 3"
  ]
}

STRICT RULES:
- Output raw JSON only. No markdown code fences (no ```). No commentary. No preamble. No explanation.
- The "bullets" array MUST contain EXACTLY 3 strings. Not 2, not 4.
- Each bullet should read like a strong resume line: action verb, concrete result, quantified impact if plausible.
- Do not invent metrics that were not implied by the input; you may reasonably phrase impact
  qualitatively if no numbers were given.
- Do not wrap the JSON in any object other than the shape above.
- Your entire response must be valid JSON, parseable by json.loads(), with nothing before or after it.
"""


# --------------------------------------------------------------------------
# LLM structured generation
# --------------------------------------------------------------------------
def extract_json_block(raw_text: str) -> str:
    """
    Defensive extraction: strips markdown fences and grabs the outermost {...}
    block in case the model adds any stray text despite instructions.
    """
    text = raw_text.strip()

    # Strip ```json ... ``` or ``` ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # If there's still leading/trailing chatter, grab the first {...last}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text


def validate_project_json(data: dict) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "Top-level JSON is not an object."
    if "title" not in data or not isinstance(data["title"], str) or not data["title"].strip():
        return False, "Missing or invalid 'title' field."
    if "bullets" not in data or not isinstance(data["bullets"], list):
        return False, "Missing or invalid 'bullets' field."
    if len(data["bullets"]) != 3:
        return False, f"Expected exactly 3 bullets, got {len(data['bullets'])}."
    for i, b in enumerate(data["bullets"]):
        if not isinstance(b, str) or not b.strip():
            return False, f"Bullet {i + 1} is empty or not a string."
    return True, ""


def generate_project_summary(raw_description: str) -> dict | None:
    """
    Calls the local Ollama model and returns a validated dict:
    { "title": str, "bullets": [str, str, str] }
    Retries a few times if the model returns malformed JSON.
    """
    last_error = ""
    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        print(f"  ...generating (attempt {attempt}/{MAX_GENERATION_ATTEMPTS})")
        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": raw_description.strip()},
                ],
                options={"temperature": 0.4},
                format="json",  # Ollama structural constraint: forces valid JSON output
            )
        except Exception as e:
            print(f"  [!] Could not reach Ollama / model call failed: {e}")
            print(f"      Is Ollama running? Try: `ollama serve` and `ollama pull {MODEL_NAME}`")
            return None

        raw_content = response.get("message", {}).get("content", "")
        candidate = extract_json_block(raw_content)

        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}"
            print(f"  [!] {last_error}. Retrying...")
            continue

        ok, reason = validate_project_json(data)
        if ok:
            # Normalize to exactly the fields we need
            return {
                "id": uuid.uuid4().hex[:8],
                "title": data["title"].strip(),
                "bullets": [b.strip() for b in data["bullets"]],
            }
        else:
            last_error = reason
            print(f"  [!] Validation failed: {reason}. Retrying...")

    print(f"  [x] Gave up after {MAX_GENERATION_ATTEMPTS} attempts. Last error: {last_error}")
    return None


# --------------------------------------------------------------------------
# Terminal UI helpers
# --------------------------------------------------------------------------
def ask_yes_no(prompt: str) -> bool:
    while True:
        answer = input(f"{prompt} [Y]es/[N]o: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please enter Y or N.")


def print_project_preview(project: dict) -> None:
    print("\n" + "=" * 60)
    print("GENERATED PROJECT PREVIEW")
    print("=" * 60)
    print(f"Title:\n  {project['title']}\n")
    print("Bullet points:")
    for b in project["bullets"]:
        print(f"  - {b}")
    print("=" * 60 + "\n")


def print_projects_list(projects: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("CURRENT PROJECTS ON YOUR PORTFOLIO")
    print("=" * 60)
    for i, p in enumerate(projects, start=1):
        added = p.get("added_at", "unknown date")
        print(f"  [{i}] {p['title']}  (added {added})")
    print("=" * 60 + "\n")


# --------------------------------------------------------------------------
# HTML injection
# --------------------------------------------------------------------------
def build_project_card_html(project: dict) -> str:
    bullets_html = "\n".join(
        f'          <li class="flex gap-2"><span class="text-indigo-400">▸</span><span>{escape_html(b)}</span></li>'
        for b in project["bullets"]
    )
    project_id = project["id"]
    return f"""      <!-- PROJECT_START:{project_id} -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-6 card-hover">
        <h3 class="text-xl font-bold mb-3">{escape_html(project['title'])}</h3>
        <ul class="space-y-2 text-slate-300 text-sm">
{bullets_html}
        </ul>
      </div>
      <!-- PROJECT_END:{project_id} -->
      {INJECTION_MARKER}"""


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def inject_project_into_html(project: dict, html_path: Path) -> bool:
    if not html_path.exists():
        print(f"  [x] {html_path} not found. Cannot inject project.")
        return False

    original_html = html_path.read_text(encoding="utf-8")

    if INJECTION_MARKER not in original_html:
        print(f"  [x] Injection marker '{INJECTION_MARKER}' not found in {html_path}.")
        return False

    new_card = build_project_card_html(project)
    # Replace the marker with (new card + marker), so the marker persists
    # at the end for the *next* injection, and newest projects appear first.
    updated_html = original_html.replace(INJECTION_MARKER, new_card, 1)

    # Backup before writing, just in case
    backup_path = html_path.with_suffix(".html.bak")
    try:
        backup_path.write_text(original_html, encoding="utf-8")
        html_path.write_text(updated_html, encoding="utf-8")
    except OSError as e:
        print(f"  [x] Failed to write {html_path}: {e}")
        return False

    print(f"  [OK] Injected new project card into {html_path} (backup saved at {backup_path})")
    return True


def append_to_projects_log(project: dict, log_path: Path) -> None:
    """Keeps a JSON audit log of every project ever generated/approved."""
    try:
        if log_path.exists():
            existing = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        else:
            existing = []
    except (json.JSONDecodeError, OSError):
        existing = []

    existing.append(
        {
            "id": project["id"],
            "title": project["title"],
            "bullets": project["bullets"],
            "added_at": datetime.now().isoformat(timespec="seconds"),
        }
    )

    try:
        log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"  [OK] Logged project to {log_path}")
    except OSError as e:
        print(f"  [!] Could not write {log_path} (non-fatal): {e}")


def load_logged_projects(log_path: Path) -> list[dict]:
    """Returns the list of projects currently recorded in projects.json."""
    if not log_path.exists():
        return []
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        return []
    except (json.JSONDecodeError, OSError):
        return []


def remove_project_block_from_html(project_id: str, html_path: Path) -> bool:
    """
    Removes the HTML block between <!-- PROJECT_START:id --> and
    <!-- PROJECT_END:id --> (inclusive) for the given project id.
    """
    if not html_path.exists():
        print(f"  [x] {html_path} not found. Cannot remove project.")
        return False

    original_html = html_path.read_text(encoding="utf-8")

    start_tag = f"<!-- PROJECT_START:{project_id} -->"
    end_tag = f"<!-- PROJECT_END:{project_id} -->"

    start_idx = original_html.find(start_tag)
    end_idx = original_html.find(end_tag)

    if start_idx == -1 or end_idx == -1:
        print(f"  [x] Could not locate project block for id={project_id} in {html_path}.")
        print("      It may have already been removed, or the HTML was edited manually.")
        return False

    end_idx += len(end_tag)
    updated_html = original_html[:start_idx] + original_html[end_idx:]

    # Clean up now-orphaned blank lines left behind, keep formatting tidy
    updated_html = re.sub(r"\n\s*\n\s*\n+", "\n\n", updated_html)

    backup_path = html_path.with_suffix(".html.bak")
    try:
        backup_path.write_text(original_html, encoding="utf-8")
        html_path.write_text(updated_html, encoding="utf-8")
    except OSError as e:
        print(f"  [x] Failed to write {html_path}: {e}")
        return False

    print(f"  [OK] Removed project block from {html_path} (backup saved at {backup_path})")
    return True


def remove_project_from_log(project_id: str, log_path: Path) -> None:
    existing = load_logged_projects(log_path)
    updated = [p for p in existing if p.get("id") != project_id]
    try:
        log_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        print(f"  [OK] Removed project from {log_path}")
    except OSError as e:
        print(f"  [!] Could not update {log_path} (non-fatal): {e}")


# --------------------------------------------------------------------------
# Git deployment
# --------------------------------------------------------------------------
def run_git_command(args: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return False, result.stderr.strip() or result.stdout.strip()
        return True, result.stdout.strip()
    except FileNotFoundError:
        return False, "git executable not found. Is Git installed and on PATH?"
    except subprocess.TimeoutExpired:
        return False, "git command timed out (30s) — check network/auth."
    except Exception as e:
        return False, f"Unexpected error running git: {e}"


def deploy_to_github(commit_message: str) -> None:
    print("\nStarting deployment sequence...")

    steps = [
        (["git", "add", "-A"], "Staging changes"),
        (["git", "commit", "-m", commit_message], "Committing changes"),
        (["git", "push"], "Pushing to remote"),
    ]

    for cmd, description in steps:
        print(f"  -> {description} ({' '.join(cmd)})")
        ok, output = run_git_command(cmd)
        if ok:
            if output:
                print(f"     {output}")
        else:
            # Special-case: commit with nothing to commit shouldn't be fatal
            if cmd[1] == "commit" and "nothing to commit" in output.lower():
                print("     Nothing new to commit — continuing to push.")
                continue
            print(f"  [x] Step failed: {description}")
            print(f"      {output}")
            print("  Deployment halted. Fix the issue above and re-run, or push manually.")
            return

    print("\n[OK] Deployment complete. Changes pushed to remote.")
    print("     If using GitHub Pages, allow a minute or two for the site to rebuild.")


# --------------------------------------------------------------------------
# Main interactive flow
# --------------------------------------------------------------------------
def add_project_flow() -> None:
    print("\nDescribe the project you just finished (raw notes are fine).")
    print("Press Enter twice when done.\n")

    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "" and lines and lines[-1] == "":
            break
        lines.append(line)

    raw_description = "\n".join(lines).strip()

    if not raw_description:
        print("\n[x] No description provided. Returning to menu.")
        return

    project = None
    while project is None:
        print("\nSending to local model for structured generation...")
        project = generate_project_summary(raw_description)
        if project is None:
            if not ask_yes_no("Generation failed. Try again?"):
                print("Returning to menu without changes.")
                return

    # ---- Stage 1: content approval loop ----
    while True:
        print_project_preview(project)
        approved = ask_yes_no("Approve this content and update your local portfolio?")
        if approved:
            break

        if ask_yes_no("Would you like to regenerate with the model instead of editing manually?"):
            new_project = generate_project_summary(raw_description)
            if new_project:
                project = new_project
            continue
        else:
            print("\nManual edit mode. Press Enter to keep the current value.")
            new_title = input(f"Title [{project['title']}]: ").strip()
            if new_title:
                project["title"] = new_title
            new_bullets = []
            for i, b in enumerate(project["bullets"], start=1):
                edited = input(f"Bullet {i} [{b}]: ").strip()
                new_bullets.append(edited if edited else b)
            project["bullets"] = new_bullets

    injected = inject_project_into_html(project, HTML_PATH)
    if not injected:
        print("\n[x] HTML injection failed. Aborting before any git operations.")
        return

    append_to_projects_log(project, PROJECTS_LOG_PATH)

    # ---- Stage 2: deployment approval ----
    print()
    if ask_yes_no("Deploy to GitHub Pages now?"):
        commit_message = f"Add project: {project['title']}"
        deploy_to_github(commit_message)
    else:
        print("\nSkipped deployment. Your local index.html has been updated —")
        print("commit and push whenever you're ready.")


def delete_project_flow() -> None:
    projects = load_logged_projects(PROJECTS_LOG_PATH)

    if not projects:
        print("\nNo tracked projects found in projects.json. Nothing to delete.")
        print("(If you added projects before this feature existed, they won't be")
        print(" tracked with an id — you'd need to edit index.html manually for those.)")
        return

    print_projects_list(projects)

    choice = input("Enter the number of the project to delete (or blank to cancel): ").strip()
    if not choice:
        print("Cancelled. Returning to menu.")
        return

    try:
        idx = int(choice) - 1
        if idx < 0 or idx >= len(projects):
            raise ValueError
    except ValueError:
        print("[x] Invalid selection. Returning to menu.")
        return

    target = projects[idx]

    # ---- Stage 1: deletion approval ----
    print(f"\nYou are about to delete:\n  \"{target['title']}\"")
    if not ask_yes_no("Confirm removal from your local portfolio?"):
        print("Cancelled. No changes made.")
        return

    project_id = target.get("id")
    if not project_id:
        print("[x] This project has no tracked id (likely added before delete support existed).")
        print("    Please remove its card from index.html manually.")
        return

    removed_from_html = remove_project_block_from_html(project_id, HTML_PATH)
    if not removed_from_html:
        print("\n[x] HTML removal failed. Aborting before any git operations.")
        return

    remove_project_from_log(project_id, PROJECTS_LOG_PATH)

    # ---- Stage 2: deployment approval ----
    print()
    if ask_yes_no("Deploy this removal to GitHub Pages now?"):
        commit_message = f"Remove project: {target['title']}"
        deploy_to_github(commit_message)
    else:
        print("\nSkipped deployment. Your local index.html has been updated —")
        print("commit and push whenever you're ready.")


def main() -> None:
    print("=" * 60)
    print(" PORTFOLIO AGENT — local Llama-powered project publisher")
    print("=" * 60)

    while True:
        print("\nWhat would you like to do?")
        print("  [1] Add a new project")
        print("  [2] Delete an existing project")
        print("  [3] Exit")
        choice = input("Choose an option: ").strip()

        if choice == "1":
            add_project_flow()
        elif choice == "2":
            delete_project_flow()
        elif choice == "3":
            print("Goodbye.")
            return
        else:
            print("Please enter 1, 2, or 3.")
            continue

        if not ask_yes_no("\nReturn to the main menu?"):
            print("Goodbye.")
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting cleanly.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[x] Unexpected error: {e}")
        print("    The script exited safely without corrupting your files (backups exist as .html.bak).")
        sys.exit(1)