from transformers import AutoTokenizer, AutoModelForCausalLM

# Load tokenizer and model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Get user question
user_input = input("Ask your Python question: ")

# Prepare messages
messages = [
    {
        "role": "system",
        "content": "You are a Python teacher. Explain concepts simply with examples."
    },
    {
        "role": "user",
        "content": user_input
    }
]

# Apply chat template
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# Tokenization
inputs = tokenizer(
    text,
    add_special_tokens=False,
    return_tensors="pt"
)

# Generate response
outputs = model.generate(
    **inputs,
    max_new_tokens=200,
    temperature=0.3
)

# Decode response
response = tokenizer.decode(
    outputs[0],
)

print("\nAI Teacher:", response)