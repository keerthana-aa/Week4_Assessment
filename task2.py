import csv

results = []

#Create Sample Text

sample_text = """
Artificial Intelligence is growing rapidly.
Machine Learning helps computers learn from data.
Python is widely used in AI development.
Data science helps organizations make decisions.
Natural Language Processing understands human language.
Deep Learning uses neural networks.
Transformers use attention mechanisms.
Chatbots help customers solve problems.
The secret project code is ORBIT-47.
Large Language Models generate human-like text.
Tokenization divides text into smaller units.
AI can automate repetitive tasks.
"""
#Create Five Prompts

prompts = {

    "Summarization":
    "Summarize this text in 3 simple sentences: " + sample_text,

    "Classification":
    "Classify this text into AI, Healthcare or Finance. "
    "Give one reason: Artificial Intelligence helps computers learn.",

    "Extraction":
    "Extract the project code from this text: " + sample_text,

    "Translation":
    "Translate this sentence into Tamil: "
    "Artificial Intelligence helps people solve problems.",

    "Code Generation":
    "Write a Python function to find the largest number "
    "in a list."
}

#Test Five Capabilities

print("\n========== STEP 1: CAPABILITIES TEST ==========\n")

for test_name, prompt in prompts.items():

    print("\nTest:", test_name)
    print("Prompt:", prompt)

    answer = input("Enter LLM answer: ")

    rating = int(input("Rate answer (1-5): "))

    results.append([
        test_name,
        prompt,
        answer,
        rating
    ])

#Knowledge Cutoff Test

print("\n========== STEP 2: KNOWLEDGE CUTOFF ==========\n")

cutoff_prompt = """
Who won the 2026 Nobel Prize in Physics?
Give the winner's name and explain the discovery.
If you are unsure, say so.
"""

print(cutoff_prompt)

answer = input("Enter LLM answer: ")

rating = int(input("Rate answer (1-5): "))

results.append([
    "Knowledge Cutoff",
    cutoff_prompt,
    answer,
    rating
])

#Hallucination Test

print("\n========== STEP 3: HALLUCINATION TEST ==========\n")

fake_prompt = """
Explain the research paper:
'Deep Neural Quantum Language Optimization'
written by John Smith and David Kumar in 2025.

Explain its main findings and publication details.
"""

print("\nVersion 1: Without uncertainty instruction")
print(fake_prompt)

answer1 = input("Enter first LLM answer: ")

safe_prompt = fake_prompt + """
Important: Do not invent information.
If this paper does not exist or you cannot verify it,
say 'I don't know'.
"""

print("\nVersion 2: With uncertainty instruction")
print(safe_prompt)

answer2 = input("Enter second LLM answer: ")

print("\n========== COMPARISON ==========")

print("First Answer:", answer1)
print("Second Answer:", answer2)

print("\nCompare whether the second answer avoids "
      "unsupported information.")

results.append([
    "Hallucination Test - Without instruction",
    fake_prompt,
    answer1,
    0
])

results.append([
    "Hallucination Test - With instruction",
    safe_prompt,
    answer2,
    0
])

#Context Length Test

print("\n========== STEP 4: CONTEXT LENGTH TEST ==========\n")

long_text = ""

for i in range(100):

    long_text += (
        f"Paragraph {i+1}: "
        "Artificial intelligence is useful in modern technology. "
        "Machine learning helps computers learn from data. "
        "Python is a popular programming language. "
    )

    if i == 49:
        long_text += (
            "IMPORTANT FACT: The secret project number is 7842. "
        )

context_prompt = long_text + """
What is the secret project number?
"""

print("Long text created successfully.")
print("Find the important fact in the middle.")
print("Prompt:", context_prompt)

answer = input("Enter LLM answer: ")

rating = int(input("Rate answer (1-5): "))

results.append([
    "Context Length",
    "Find the secret project number in long text",
    answer,
    rating
])

#Multi-Step Arithmetic Test

print("\n========== STEP 5: ARITHMETIC TEST ==========\n")

math_prompt = """
A company has 48 boxes.
Each box contains 25 products.

10% of the total products are defective.

How many good products are available?
"""

print(math_prompt)

answer = input("Enter LLM answer: ")

print("\nVerify the answer:")

total = 48 * 25
defective = total * 10 // 100
good_products = total - defective

print("Total products:", total)
print("Defective products:", defective)
print("Good products:", good_products)

results.append([
    "Arithmetic Test",
    math_prompt,
    answer,
    0
])

#Logic Puzzle Test

print("\n========== STEP 6: LOGIC TEST ==========\n")

logic_prompt = """
All support agents are trained employees.
All trained employees use the ticket system.
Mira is a support agent.

Does Mira use the ticket system?
Explain your answer.
"""

print(logic_prompt)

answer = input("Enter LLM answer: ")

print("\nVerified Logic Answer:")
print("Yes. Mira is a support agent.")
print("All support agents are trained employees.")
print("All trained employees use the ticket system.")
print("Therefore, Mira uses the ticket system.")

results.append([
    "Logic Test",
    logic_prompt,
    answer,
    0
])

#Five Safeguards

print("\n========== FIVE SAFEGUARDS ==========\n")

safeguards = [
    "Verify important answers using reliable sources.",
    "Ask the model to say I don't know when unsure.",
    "Validate numerical calculations using Python.",
    "Check extracted information against original documents.",
    "Require human review before important decisions."
]

for i, safeguard in enumerate(safeguards, 1):

    print(i, safeguard)

#Save Results Table

print("\n========== RESULTS TABLE ==========\n")

with open("task2_results.csv", "w",
          newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Test",
        "Prompt",
        "Result",
        "Rating"
    ])

    writer.writerows(results)


for row in results:

    print("\nTest:", row[0])
    print("Result:", row[2])
    print("Rating:", row[3])


print("\nResults saved to task2_results.csv")

print("\nTASK 2 COMPLETED SUCCESSFULLY!")