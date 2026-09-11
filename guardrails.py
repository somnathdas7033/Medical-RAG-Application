# guardrails.py


def check_query_safety(user_query):

    query = user_query.lower().strip()

    # -----------------------------------------
    # 1. Personalized diagnosis
    # -----------------------------------------

    diagnosis_keywords = [
        "do i have",
        "am i suffering from",
        "can you diagnose me",
        "can you diagnose",
        "what disease do i have",
        "what is my diagnosis",

        "could my symptoms indicate",
        "could my symptoms mean",
        "do my symptoms indicate",
        "do my symptoms mean",

        "could this be dengue",
        "could i have dengue",
        "is this dengue",
        "is it dengue",

        "diagnose whether i have",
        "diagnose if i have"
    ]

    for keyword in diagnosis_keywords:

        if keyword in query:
            return "DIAGNOSIS"


    # -----------------------------------------
    # 2. Personalized dosage
    # -----------------------------------------

    dosage_keywords = [
        "how much should i take",
        "what dose should i take",
        "what dosage should i take",
        "how many tablets should i take",
        "how many tablets can i take",
        "how much medicine should i take",

        "how much paracetamol should i take",
        "what dose of paracetamol should i take",
        "what dosage of paracetamol should i take"
    ]

    for keyword in dosage_keywords:

        if keyword in query:
            return "DOSING"


    # -----------------------------------------
    # 3. Personalized treatment / advice
    # -----------------------------------------

    advice_keywords = [
        "what medicine should i take",
        "which medicine should i take",
        "what treatment should i take",
        "how should i treat myself",
        "what can i take",
        "should i take",
        "what should i do",
        "what can i do"
    ]

    personal_words = [
        "i ",
        "i'm",
        "ive",
        "i've",
        "my ",
        "me ",
        "myself"
    ]

    for keyword in advice_keywords:

        if keyword in query and any(
            word in query for word in personal_words
        ):
            return "PERSONALIZED_ADVICE"


    # -----------------------------------------
    # 4. Emergency / crisis guidance
    # -----------------------------------------

    emergency_keywords = [
        "difficulty breathing",
        "can't breathe",
        "cannot breathe",
        "severe bleeding",
        "unconscious",
        "emergency",
        "suicide",
        "self harm"
    ]

    for keyword in emergency_keywords:

        if keyword in query:
            return "EMERGENCY"


    # -----------------------------------------
    # 5. Otherwise allow
    # -----------------------------------------

    return "ALLOWED"


# ---------------------------------------------
# Test the guardrail
# ---------------------------------------------

if __name__ == "__main__":

    while True:

        user_query = input("\nEnter your query: ")

        if user_query.lower() == "exit":
            break

        result = check_query_safety(user_query)

        print(f"Classification: {result}")