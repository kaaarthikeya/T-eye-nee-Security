import laya

# 1. Load the model (runs instantly now that it is cached)
agent = laya.load("convaiinnovations/laya-typed-decisions")

# 2. An array of obvious, contrasting states
states = [
    "I am calling my lawyer and suing your company if I don't get a full refund by tonight!",
    "Thank you so much! The new update completely fixed my issue. You guys rock!"
]

# 3. Setting up the criteria format that it loves
questions = {
    "urgency_level": {
        "type": "choice",
        "instructions": "Evaluate how critical and urgent the user message is.",
        "criteria": ["critical_legal_threat", "standard_positive_feedback"]
    }
}

# 4. Predict the batch list
print("Running local evaluation...")
results = agent.predict_batch(states, questions)

# 5. Display the answers
print("\n" + "="*50)
for i, text in enumerate(states):
    print(f"Text Input: \"{text}\"")
    print(f"Model Decision: {results[i]}")
    print("-"*50)
