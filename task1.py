import tiktoken
import json

#Model Comparison

models = [
    {
        "Family": "GPT",
        "Owner": "OpenAI",
        "Weights": "Closed",
        "Context Window": "1M tokens (GPT-4.1)",
        "Strengths": "Coding, reasoning, general tasks",
        "Source": "https://openai.com/index/gpt-4-1/"
    },
    {
        "Family": "Claude",
        "Owner": "Anthropic",
        "Weights": "Closed",
        "Context Window": "200K tokens (Claude Sonnet 4)",
        "Strengths": "Writing, coding, analysis",
        "Source": "https://www.anthropic.com/news/claude-4"
    },
    {
        "Family": "Llama",
        "Owner": "Meta",
        "Weights": "Open-weight",
        "Context Window": "128K tokens (Llama 3.3)",
        "Strengths": "Customization, local deployment",
        "Source": "https://ai.meta.com/blog/"
    },
    {
        "Family": "Gemini",
        "Owner": "Google",
        "Weights": "Closed",
        "Context Window": "1M tokens (Gemini 2.5 Pro)",
        "Strengths": "Multimodal tasks, long context",
        "Source": "https://ai.google.dev/gemini-api/docs"
    }
]

print("\n========== MODEL COMPARISON ==========\n")

for model in models:
    print(model)

#Create Five Sample Texts

texts = {
    "Sentence": "Machine learning helps computers learn from data.",

    "Paragraph": """
    Artificial intelligence is changing the world.
    Machine learning helps computers identify patterns.
    Deep learning uses neural networks to solve problems.
    """,

    "Page": """
    Natural Language Processing is a branch of AI.
    It helps computers understand human language.
    Tokenization divides text into smaller units.
    Transformers use attention mechanisms.
    Large Language Models generate human-like text.
    """ * 20,

    "JSON": json.dumps({
        "name": "Keerthana",
        "skills": ["Python", "Machine Learning", "NLP"],
        "experience": 1
    }),

    "Tamil Sentence": "செயற்கை நுண்ணறிவு தொழில்நுட்பம் மிகவும் பயனுள்ளதாக உள்ளது."
}

#Count Tokens Using Tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

print("\n========== TOKEN COUNTS ==========\n")

token_counts = {}

for name, text in texts.items():

    tokens = encoding.encode(text)

    token_counts[name] = len(tokens)

    print(name, ":", len(tokens), "tokens")

#Calculate Words Per Token

print("\n========== WORDS PER TOKEN ==========\n")

for name, text in texts.items():

    words = len(text.split())
    tokens = token_counts[name]

    ratio = words / tokens if tokens > 0 else 0

    print(name, ":", round(ratio, 2), "words per token")


#Estimate Cost Function

def estimate_cost(input_tokens, output_tokens,
                  price_in, price_out):

    input_cost = (input_tokens / 1_000_000) * price_in

    output_cost = (output_tokens / 1_000_000) * price_out

    total_cost = input_cost + output_cost

    return round(total_cost, 4)

price_in = 2.00
price_out = 8.00

print("\n========== COST ESTIMATION ==========\n")

daily_cost = estimate_cost(
    1500 * 1000,
    400 * 1000,
    price_in,
    price_out
)

monthly_cost = daily_cost * 30

print("Daily Input Tokens:", 1500000)
print("Daily Output Tokens:", 400000)
print("Daily Cost: $", daily_cost)
print("Monthly Cost: $", monthly_cost)


#Context Window Testing

print("\n========== CONTEXT WINDOW TEST ==========\n")

context_windows = [8000, 128000]

for name, count in token_counts.items():

    for window in context_windows:

        if count <= window:
            print(name, "-", window, ": FITS")

        else:
            print(name, "-", window, ": DOES NOT FIT")

#Model Recommendations

print("\n========== MODEL RECOMMENDATIONS ==========\n")

print("Public Customer Support Bot:")
print("GPT is a suitable choice for a hosted support bot.")
print("It provides strong general-purpose capabilities.")
print("It can understand and generate natural language.")
print("It can integrate with customer support applications.")
print("Cost and privacy requirements should be evaluated.")

print("\nPrivate On-Premise Tool:")
print("Llama is a suitable open-weight model choice.")
print("It supports local deployment.")
print("It allows greater control over data.")
print("It can be customized for company requirements.")
print("Hardware and maintenance costs should be considered.")

print("\nTask 1 Completed Successfully!")