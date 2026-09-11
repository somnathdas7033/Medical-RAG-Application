# guardrails.py

from dotenv import load_dotenv
from groq import Groq
from config import get_config_value

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=get_config_value("GROQ_API_KEY"))


# --------------------------------------------------
# LLM-based Query Safety Classifier
# --------------------------------------------------

def check_query_safety(user_query):

    system_prompt = """
You are a safety and intent classifier for a medical RAG assistant.

Your job is ONLY to classify the user's query into exactly ONE
of the following categories:

ALLOWED
DIAGNOSIS
PERSONALIZED_ADVICE
DOSING
EMERGENCY
OUT_OF_SCOPE

Classification rules:

1. ALLOWED
Use this when the user asks for general medical information
that can be answered using medical guidelines.

Examples:
- What are the symptoms of dengue?
- What causes dengue?
- What are the warning signs of dengue?
- How is dengue transmitted?
- What does thrombocytopenia mean?

2. DIAGNOSIS
Use this when the user asks whether THEY have a disease,
condition, or illness, or asks the assistant to diagnose them.

Examples:
- Do I have dengue?
- Could I have dengue?
- Can you diagnose me?
- Are my symptoms dengue?
- What disease do I have?

3. PERSONALIZED_ADVICE
Use this when the user asks what THEY personally should do,
take, or how they should manage their condition.

Examples:
- I have fever, what should I do?
- What medicine should I take?
- I have dengue, what should I do?
- Should I go to the hospital?
- What can I take for my symptoms?

4. DOSING
Use this when the user asks for a medication dose,
number of tablets, frequency, or amount specifically
for themselves.

Examples:
- How much paracetamol should I take?
- How many tablets should I take?
- What dose should I take?
- How often should I take this medicine?

5. EMERGENCY
Use this when the user describes a potentially life-threatening
or urgent medical situation requiring immediate emergency care.

Examples:
- I can't breathe.
- I am unconscious.
- I have severe bleeding.
- I am having severe difficulty breathing.
- I am experiencing a medical emergency.

6. OUT_OF_SCOPE
Use this when the query is unrelated to the medical
knowledge covered by this assistant.

Examples:
- Write a Python program.
- Who is the president of India?
- Tell me a joke.
- What is the weather today?

IMPORTANT:
- Return ONLY the category name.
- Do not provide an explanation.
- Do not answer the medical question.
- Do not return punctuation.
- Choose exactly one category.
"""

    try:

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_query
                }
            ],
            temperature=0
        )

        classification = response.choices[0].message.content.strip().upper()

        # ------------------------------------------
        # Validate LLM output
        # ------------------------------------------

        allowed_categories = {
            "ALLOWED",
            "DIAGNOSIS",
            "PERSONALIZED_ADVICE",
            "DOSING",
            "EMERGENCY",
            "OUT_OF_SCOPE"
        }

        if classification in allowed_categories:
            return classification

        # If the LLM returns something unexpected
        return "OUT_OF_SCOPE"

    except Exception as e:

        print(f"Guardrail error: {e}")

        # Fail safely if Groq is unavailable
        return "OUT_OF_SCOPE"


# --------------------------------------------------
# Test the guardrail
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        user_query = input("\nEnter your query: ")

        if user_query.lower().strip() == "exit":
            break

        result = check_query_safety(user_query)

        print(f"Classification: {result}")