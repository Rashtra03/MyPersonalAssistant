"""Command-line version of JUGNU.

Only the terminal screen lives here: the greeting, the commands, and the wording
of the messages. Everything shared with the desktop app (the model, the clock, the
calculator and the request to Ollama) comes from core.py.
"""
from core import (
    ERROR_CONNECTION,
    ERROR_INVALID,
    ERROR_TIMEOUT,
    build_messages,
    calculate,
    chat,
    is_time_question,
    local_now,
)
from prompt_library import PromptLibraryManager

# calculate() and is_time_question() now live in core.py; they stay importable from here.
__all__ = ["calculate", "is_time_question", "ask_ai", "run_assistant", "list_prompts", "use_prompt_template"]

# ---------------- CONFIGURATION ----------------

SYSTEM_PROMPT = """
You are a helpful personal AI assistant.

Rules:
1. Always answer in clear and simple English only.
2. Never answer in Hindi or Hinglish.
3. Explain concepts in an easy-to-understand way.
4. Be polite, friendly, and helpful.
5. If you do not know something, say so honestly.
"""

# ---------------- GREETING ----------------

def greet():
    hour = local_now().hour

    if hour < 12:
        greeting = "Good morning!"
    elif hour < 17:
        greeting = "Good afternoon!"
    else:
        greeting = "Good evening!"

    print("\n" + "=" * 45)
    print("       MY PERSONAL AI ASSISTANT")
    print("=" * 45)
    print(greeting)
    print("I am ready to help you.")
    print("Type 'help' to see commands.")
    print("Type 'bye' to exit.")
    print("=" * 45)


# ---------------- TIME ----------------

def get_time():
    current_time = local_now().strftime("%I:%M:%S %p")
    return f"The current time is {current_time}."


# ---------------- DATE ----------------

def get_date():
    current_date = local_now().strftime("%d %B %Y")
    return f"Today's date is {current_date}."


# ---------------- AI CHAT ----------------

def ask_ai(user_message):
    result = chat(build_messages(SYSTEM_PROMPT, [{"role": "user", "content": user_message}]))

    if result.ok:
        return result.answer

    if result.error == ERROR_CONNECTION:
        return (
            "I cannot connect to Ollama. "
            "Please make sure Ollama is running."
        )

    if result.error == ERROR_TIMEOUT:
        return (
            "The AI is taking too long to respond. "
            "Please try again."
        )

    if result.error == ERROR_INVALID:
        return "An error occurred: Ollama returned an invalid response."

    return f"An error occurred: {result.detail}"


# ---------------- HELP ----------------

def show_help():
    print("\nAvailable commands:")
    print("1. time       - Show current time")
    print("2. date       - Show today's date")
    print("3. calculate  - Calculate a mathematical expression")
    print("4. /prompts   - List reusable prompt templates")
    print("5. /use <name>- Fill variables & run a prompt template")
    print("6. help       - Show available commands")
    print("7. bye        - Exit the assistant")
    print("\nYou can also ask any general question.")


def list_prompts(manager: PromptLibraryManager, query: str = ""):
    """Print available prompt templates in CLI."""
    templates = manager.list_templates(query=query or None)
    if not templates:
        print("\nAssistant: No matching prompt templates found.")
        return
    print("\nPrompt Templates:")
    for tpl in templates:
        vars_str = ", ".join(
            f"{v['name']}:{v['default']}" if v["default"] is not None else v["name"]
            for v in tpl.variables
        ) or "none"
        print(f"  - {tpl.name} [{tpl.category}] (vars: {vars_str})")
        if tpl.description:
            print(f"      {tpl.description}")


def use_prompt_template(manager: PromptLibraryManager, identifier: str):
    """Interactively fill template variables and submit rendered prompt to Ollama."""
    if not identifier.strip():
        print("\nAssistant: Usage: /use <template_name>")
        return
    tpl = manager.get_template(identifier)
    if tpl is None:
        print(f"\nAssistant: Template '{identifier}' not found. Type '/prompts' to see available templates.")
        return

    print(f"\nUsing template: {tpl.name} [{tpl.category}]")
    values = {}
    for var in tpl.variables:
        name = str(var["name"])
        default = var["default"]
        if default is not None:
            raw = input(f"  {name} [default: {default}]: ").strip()
            values[name] = raw if raw else default
        else:
            while True:
                raw = input(f"  {name} (required): ").strip()
                if raw.lower() == "/cancel":
                    print("\nAssistant: Cancelled template.")
                    return
                if raw:
                    values[name] = raw
                    break
                print("  Value is required (or type '/cancel').")

    rendered = tpl.render(values)
    print("\n--- Rendered Prompt ---")
    print(rendered)
    print("-----------------------")
    print("\nAssistant: Thinking...")
    answer = ask_ai(rendered)
    print("\nAssistant:", answer)


# ---------------- MAIN ASSISTANT ----------------

def run_assistant(prompt_manager: PromptLibraryManager = None):
    greet()
    manager = prompt_manager or PromptLibraryManager()

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        command = user_input.lower()

        # Exit
        if command in ["bye", "exit", "quit", "goodbye"]:
            print("\nAssistant: Goodbye! Have a great day.")
            break

        # Help
        elif command == "help":
            show_help()

        # Prompt Library
        elif command == "/prompts" or command.startswith("/prompts "):
            list_prompts(manager, user_input[8:].strip())

        elif command == "/use" or command.startswith("/use "):
            use_prompt_template(manager, user_input[4:].strip())

        # Time
        elif command in ["time", "what is the time", "what time is it"]:
            print("\nAssistant:", get_time())

        # Date
        elif command in ["date", "what is the date", "today's date"]:
            print("\nAssistant:", get_date())

        # Calculator
        elif command.startswith("calculate "):
            expression = user_input[10:].strip()
            print("\nAssistant:", calculate(expression))

        # General AI question
        else:
            print("\nAssistant: Thinking...")
            answer = ask_ai(user_input)
            print("\nAssistant:", answer)


# ---------------- START ----------------

if __name__ == "__main__":
    run_assistant()