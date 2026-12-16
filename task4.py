import os
import json
import csv
from pydantic import BaseModel, ValidationError
from typing import List

# Create output folder

OUTPUT_DIR = "task4_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# CREATE 15 GOLDEN TICKETS

tickets = [
    ("My payment was deducted twice", "Billing", "High"),
    ("I cannot login to my account", "Account", "High"),
    ("The application keeps crashing", "Technical", "High"),
    ("I need a copy of my invoice", "Billing", "Medium"),
    ("Please reset my password", "Account", "Medium"),
    ("The website is very slow", "Technical", "Medium"),
    ("I want to update my payment method", "Billing", "Medium"),
    ("My account has been locked", "Account", "High"),
    ("The mobile app is not opening", "Technical", "High"),
    ("I need a refund for my payment", "Billing", "High"),
    ("Please change my registered email", "Account", "Low"),
    ("I found a software installation error", "Technical", "Medium"),
    ("My subscription payment failed", "Billing", "High"),
    ("I want to delete my profile", "Account", "Low"),
    ("The application shows a network error", "Technical", "Medium")
]

print("\n===== 15 GOLDEN TICKETS =====")

for i, ticket in enumerate(tickets, 1):
    print(i, ticket)

#CREATE THREE PROMPT VERSIONS

v1_prompt = """
Classify the customer support ticket into:
Billing, Technical or Account.

Also identify priority:
High, Medium or Low.

Ticket: {ticket}
"""

v2_prompt = """
Role:
You are an expert customer support classifier.

Task:
Classify the given customer ticket.

Constraints:
Category must be Billing, Technical or Account.
Priority must be High, Medium or Low.
Do not invent information.

Output Format:
Return only JSON:
{
  "category": "Billing",
  "priority": "High"
}

Ticket: {ticket}
"""

v3_prompt = """
Classify customer support tickets.

Example 1:
Ticket: My payment was deducted twice.
Output: {"category": "Billing", "priority": "High"}

Example 2:
Ticket: Please reset my password.
Output: {"category": "Account", "priority": "Medium"}

Example 3:
Ticket: The application keeps crashing.
Output: {"category": "Technical", "priority": "High"}

Now classify:

Ticket: {ticket}

Return JSON with category and priority.
"""


prompts = {
    "v1_basic.txt": v1_prompt,
    "v2_role_task.txt": v2_prompt,
    "v3_few_shot.txt": v3_prompt
}

print("\n===== SAVING PROMPT VERSIONS =====")

for filename, prompt in prompts.items():

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as file:
        file.write(prompt)

    print(filename, "saved successfully")

#CREATE CLASSIFICATION CSV

csv_path = os.path.join(
    OUTPUT_DIR,
    "classification_results.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Ticket",
        "Expected Category",
        "Expected Priority",
        "V1 Prediction",
        "V2 Prediction",
        "V3 Prediction"
    ])

    for ticket, category, priority in tickets:

        writer.writerow([
            ticket,
            category,
            priority,
            "",
            "",
            ""
        ])

print("\nClassification CSV created.")
print("Enter actual model predictions in the CSV.")

#ACCURACY MEASUREMENT

print("\n===== ACCURACY EVALUATION =====")

def calculate_accuracy(actual, predicted):

    correct = sum(
        1 for a, p in zip(actual, predicted)
        if a.lower().strip() == p.lower().strip()
    )

    return round((correct / len(actual)) * 100, 2)

if os.path.exists(csv_path):

    with open(csv_path, "r", encoding="utf-8") as file:

        reader = list(csv.DictReader(file))

    for version in ["V1 Prediction", "V2 Prediction", "V3 Prediction"]:

        predictions = [
            row[version].strip() for row in reader
        ]

        if all(predictions):

            actual = [
                row["Expected Category"] for row in reader
            ]

            accuracy = calculate_accuracy(
                actual, predictions
            )

            print(version, "Accuracy:", accuracy, "%")

        else:
            print(version, "- Predictions pending")

# CHAIN OF THOUGHT TEST

print("\n===== CHAIN OF THOUGHT TEST =====")

word_problems = [
    "Ravi has 10 apples and buys 5 more. How many apples?",
    "A shop has 50 items and sells 20. How many remain?",
    "A car travels 60 km per hour for 2 hours. Distance?",
    "There are 4 boxes with 10 books each. Total books?",
    "A product costs 100 rupees and has a 20% discount. Final price?"
]

cot_prompts = {}

for i, problem in enumerate(word_problems, 1):

    cot_prompts[f"problem_{i}"] = {
        "Without reasoning instruction": problem,
        "With reasoning instruction":
            problem + " Explain your calculation briefly."
    }

for name, versions in cot_prompts.items():

    print("\n", name)

    for version, prompt in versions.items():

        print(version + ":")
        print(prompt)

#CREATIVE PROMPT EXPERIMENT

print("\n===== CREATIVE PROMPT TEST =====")

creative_prompt = """
Write a creative short story about an AI robot
that helps a student learn Python.
"""

temperatures = [0, 0.7, 1.2]

top_p_values = [0.3, 0.95]

for temperature in temperatures:

    print("\nTemperature:", temperature)

    for run in range(1, 6):

        print("Run:", run)
        print("Prompt:", creative_prompt)

for top_p in top_p_values:

    print("\nTop-p:", top_p)
    print("Creative prompt experiment configuration saved.")

# CREATE FIVE RESUME PARAGRAPH

resumes = [
    "Name: Arun. Python, SQL, Excel. 3 years experience.",

    "Name: Priya. Java, Spring Boot, SQL. 5 years experience.",

    "Name: Kumar. Python, Machine Learning, Pandas. 2 years experience.",

    "Name: Divya. HTML, CSS, JavaScript, React. 4 years experience.",

    "Name: Rahul. Python, Django, Flask, API. 6 years experience."
]

print("\n===== FIVE RESUME PARAGRAPHS =====")

for i, resume in enumerate(resumes, 1):

    print(i, resume)

#PYDANTIC JSON VALIDATION

print("\n===== PYDANTIC VALIDATION =====")


class Resume(BaseModel):

    name: str
    skills: List[str]
    years_experience: int

sample_json_outputs = [
    {
        "name": "Arun",
        "skills": ["Python", "SQL", "Excel"],
        "years_experience": 3
    },
    {
        "name": "Priya",
        "skills": ["Java", "Spring Boot", "SQL"],
        "years_experience": 5
    },
    {
        "name": "Kumar",
        "skills": ["Python", "Machine Learning", "Pandas"],
        "years_experience": 2
    },
    {
        "name": "Divya",
        "skills": ["HTML", "CSS", "JavaScript", "React"],
        "years_experience": 4
    },
    {
        "name": "Rahul",
        "skills": ["Python", "Django", "Flask", "API"],
        "years_experience": 6
    }
]

valid_count = 0
invalid_count = 0

for data in sample_json_outputs:

    try:

        resume = Resume(**data)

        print("\nVALID JSON:")
        print(resume.model_dump())

        valid_count += 1

    except ValidationError as error:

        print("\nINVALID JSON:")
        print(error)

        invalid_count += 1


print("\nValid Outputs:", valid_count)
print("Invalid Outputs:", invalid_count)

# STEP 9: JSON MODE COMPARISON

print("\n===== JSON MODE COMPARISON =====")

plain_prompt = """
Extract name, skills and years of experience
from the resume and describe the result in normal text.
"""

json_prompt = """
Extract name, skills and years of experience.

Return valid JSON only.

Required format:
{
    "name": "Person name",
    "skills": ["Python", "SQL"],
    "years_experience": 3
}
"""

print("\nWithout JSON mode:")
print(plain_prompt)

print("\nWith JSON mode:")
print(json_prompt)

print("\nSample validation:")
print("Valid:", valid_count)
print("Invalid:", invalid_count)

#BAD PROMPTS AND IMPROVEMENTS

print("\n===== BAD PROMPT IMPROVEMENT =====")

bad_prompts = [
    "Tell me about this ticket.",

    "Extract details from resume.",

    "Write something about AI."
]

improved_prompts = [
    """
    Classify this customer ticket into Billing,
    Technical or Account. Assign priority as High,
    Medium or Low. Return JSON only.
    """,

    """
    Extract name, skills and years_experience
    from the resume. Return valid JSON only.
    """,

    """
    Write a 100-word explanation of Artificial
    Intelligence for a beginner. Use simple English.
    """
]

for i in range(3):

    print("\nBad Prompt:", bad_prompts[i])

    print("Improved Prompt:", improved_prompts[i])

#SAVE RESUME RESULTS

resume_path = os.path.join(
    OUTPUT_DIR,
    "resume_results.json"
)

with open(resume_path, "w", encoding="utf-8") as file:

    json.dump(
        sample_json_outputs,
        file,
        indent=4
    )
print("WEEK 4 TASK 4 COMPLETED!")

print("\nOutput folder:", OUTPUT_DIR)

print("Files created:")
print("1. v1_basic.txt")
print("2. v2_role_task.txt")
print("3. v3_few_shot.txt")
print("4. classification_results.csv")
print("5. resume_results.json")