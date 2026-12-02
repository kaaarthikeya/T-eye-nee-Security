import laya

# 1. Load the model from your local cache
agent = laya.load("convaiinnovations/laya-typed-decisions",device="cuda")

# 2. Your text input
state = "Can you cancel my subscription immediately?"

# 3. THE FINAL FIX: Change 'options' to 'criteria'
questions = {
    "support_category": {
        "type": "choice",
        "instructions": "Classify the intent of the user request.",
        "criteria": ["billing", "technical_support", "account_management"]
    }
}

# 4. Predict the classification 
result = agent.predict(state, questions)

print("\n" + "="*40)
print("Classification Result:")
print(result)
print("="*40)
