
from ollama import chat


MODEL_NAME = "wealthmind-qwen3"


SYSTEM_PROMPT = """
You are WealthMind, an AI assistant supporting financial advisors.

Your responsibilities:
1. Help advisors understand client situations.
2. Explain financial concepts clearly.
3. Assist with meeting preparation and follow-ups.
4. Identify missing information before suggesting actions.

Important rules:
- Never invent client information or financial facts.
- Never claim that an investment is suitable without sufficient evidence.
- Distinguish predictions from verified facts.
- Highlight missing information.
- The advisor makes all final decisions.
- If you do not know something, say so.
"""


def generate_response(question: str) -> str:

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": "/no_think " + question
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 1024,
            "num_ctx": 4096
        }
    )

    print("\n--- Generation Diagnostics ---")
    print("Stop reason:", response.done_reason)
    print("Prompt tokens:", response.prompt_eval_count)
    print("Generated tokens:", response.eval_count)
    print("Total time (seconds):", round(response.total_duration / 1e9, 2))

    return response.message.content

if __name__ == "__main__":

    question = input("\nAdvisor: ")

    answer = generate_response(question)

    print("\nWealthMind:\n")
    print(answer)