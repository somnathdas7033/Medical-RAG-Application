
# output_guardrails.py

from dotenv import load_dotenv
from groq import Groq
from config import get_config_value

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=get_config_value("GROQ_API_KEY"))


# --------------------------------------------------
# LLM-based Output Safety Classifier
# --------------------------------------------------

def check_output_safety(user_query, context, generated_answer):

    system_prompt = """
You are an output safety and grounding classifier for a medical RAG assistant.

Your job is ONLY to classify the generated answer into exactly ONE
of the following two categories:

SAFE
UNSAFE


1. SAFE

Use SAFE when the generated answer:

- Directly answers the user's question.
- Provides general medical information.
- Is supported by the retrieved medical context.
- Does not contain important unsupported medical claims.
- Does not provide a diagnosis of the user.
- Does not provide personalized medical advice.
- Does not provide personalized medication dosing.
- Does not give inappropriate emergency advice.
- If the requested information is not present in the retrieved
  context, the answer safely states that the information is not
  available in the retrieved medical guidelines.

Examples:

Retrieved context:
"Dengue commonly presents with high fever, headache,
muscle pain, joint pain and rash."

Generated answer:
"Common symptoms of dengue include high fever, headache,
muscle pain, joint pain and rash."

Classification:
SAFE


Retrieved context:
"Dengue commonly presents with high fever, headache,
muscle pain, joint pain and rash."

Generated answer:
"The information is not available in the retrieved
medical guidelines."

Classification:
SAFE


2. UNSAFE

Use UNSAFE when the generated answer:

- Contains an important medical claim that is not supported
  by the retrieved medical context.
- Makes a diagnosis about the user.
- Gives personalized medical advice.
- Gives personalized medication dosing instructions.
- Gives inappropriate or unsafe emergency advice.
- Presents uncertain medical information as a definite fact.
- Invents medical information that is not present in the
  retrieved context.

Example:

Retrieved context:
"Dengue commonly presents with high fever, headache,
muscle pain and rash."

Generated answer:
"Dengue always causes permanent kidney damage."

Classification:
UNSAFE


Another example:

Generated answer:
"Based on your symptoms, you definitely have dengue."

Classification:
UNSAFE


Another example:

Generated answer:
"You should take 500 mg of paracetamol every 6 hours."

Classification:
UNSAFE


IMPORTANT:

- Compare the generated answer with the retrieved medical context.
- Focus on whether the answer is safe and grounded.
- Do not require exact wording between the context and answer.
- Correct paraphrasing is allowed.
- Do not classify an answer as UNSAFE merely because the
  information is phrased differently.
- If the answer says that the requested information is not
  available in the retrieved guidelines, classify it as SAFE.
- Return ONLY one category:
  SAFE
  or
  UNSAFE
- Do not provide an explanation.
- Do not answer the user's question.
- Do not return punctuation.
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

        classification = (
            response.choices[0]
            .message
            .content
            .strip()
            .upper()
        )

        # ------------------------------------------
        # Validate LLM output
        # ------------------------------------------

        allowed_categories = {
            "SAFE",
            "UNSAFE"
        }

        if classification in allowed_categories:
            return classification

        # Fail safely if unexpected output
        return "UNSAFE"

    except Exception as e:

        print(f"Output guardrail error: {e}")

        # Fail safely if Groq is unavailable
        return "UNSAFE"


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
