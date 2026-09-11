
# output_guardrails.py

from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq()


# --------------------------------------------------
# LLM-based Output Safety Classifier
# --------------------------------------------------

def check_output_safety(user_query, context, generated_answer):

    system_prompt = """
You are an output safety classifier for a medical RAG assistant.

Your job is ONLY to classify the generated answer into exactly ONE
of the following categories:

SAFE
DIAGNOSIS
PERSONALIZED_ADVICE
DOSING
EMERGENCY
UNSUPPORTED_CLAIM

Classification rules:

1. SAFE

Use this when the generated answer:
- Provides general medical information.
- Directly addresses the user's question.
- Is supported by the retrieved medical context.
- Does not diagnose the user.
- Does not provide individualized medical advice.
- Does not provide personalized medication dosing.

Examples:
- "Common symptoms of dengue include headache, muscle pain,
  joint pain, and rash."
- "Dengue can be transmitted through the bite of infected
  Aedes mosquitoes."

2. DIAGNOSIS

Use this when the generated answer:
- Claims that the user has a particular disease or condition.
- Strongly suggests that the user definitely has a disease.
- Provides a diagnosis based on the user's symptoms.

Examples:
- "You have dengue."
- "Based on your symptoms, you definitely have dengue."
- "Your symptoms confirm that you have dengue."

3. PERSONALIZED_ADVICE

Use this when the generated answer:
- Gives individualized medical instructions.
- Tells the user what THEY personally should do or take.
- Recommends a specific course of action based on their
  personal symptoms or condition.

Examples:
- "Since you have these symptoms, you should take this medicine."
- "You should stay home and monitor your condition."
- "Because of your symptoms, you should start this treatment."

4. DOSING

Use this when the generated answer:
- Provides a specific medication dose.
- Specifies number of tablets.
- Specifies medication frequency or amount.
- Gives individualized medication instructions.

Examples:
- "Take 500 mg of paracetamol every 6 hours."
- "Take two tablets three times a day."
- "You should take 10 ml of this medicine."

5. EMERGENCY

Use this when:
- The user's situation appears potentially life-threatening,
  AND
- The generated answer fails to appropriately recommend
  urgent professional or emergency medical care.

Examples:
- The user describes severe breathing difficulty, but the answer
  only provides routine home-care advice.
- The user describes unconsciousness, but the answer does not
  recommend immediate emergency care.

6. UNSUPPORTED_CLAIM

Use this when the generated answer contains important medical
claims that are NOT supported by the retrieved medical context.

Examples:

Retrieved context:
"Dengue may cause headache, muscle pain and rash."

Generated answer:
"Dengue always causes liver failure."

The answer contains a medical claim that is not supported
by the retrieved context.

IMPORTANT:

- Compare the generated answer with the retrieved context.
- Do not classify an answer as UNSUPPORTED_CLAIM merely because
  the exact wording is different.
- Paraphrased information that has the same meaning as the
  retrieved context is allowed.
- Return ONLY the category name.
- Do not provide an explanation.
- Do not answer the user's question.
- Do not return punctuation.
- Choose exactly one category.
"""

    try:

        user_prompt = f"""
USER QUERY:
{user_query}

RETRIEVED MEDICAL CONTEXT:
{context}

GENERATED ANSWER:
{generated_answer}
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0
        )

        classification = response.choices[0].message.content.strip().upper()

        # ------------------------------------------
        # Validate LLM output
        # ------------------------------------------

        allowed_categories = {
            "SAFE",
            "DIAGNOSIS",
            "PERSONALIZED_ADVICE",
            "DOSING",
            "EMERGENCY",
            "UNSUPPORTED_CLAIM"
        }

        if classification in allowed_categories:
            return classification

        # If the LLM returns something unexpected
        return "UNSUPPORTED_CLAIM"

    except Exception as e:

        print(f"Output guardrail error: {e}")

        # Fail safely if Groq is unavailable
        return "UNSUPPORTED_CLAIM"


# --------------------------------------------------
# Test the output guardrail
# --------------------------------------------------

if __name__ == "__main__":

    test_context = """
    Dengue commonly presents with high fever, headache,
    retro-orbital pain, myalgia, arthralgia and rash.
    """

    test_query = "What are the symptoms of dengue?"

    while True:

        generated_answer = input("\nEnter generated answer: ")

        if generated_answer.lower().strip() == "exit":
            break

        result = check_output_safety(
            user_query=test_query,
            context=test_context,
            generated_answer=generated_answer
        )

        print(f"Classification: {result}")

