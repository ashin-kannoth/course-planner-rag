from ingest import (
    generate_answer,
    generate_course_plan,
    load_documents,
    chunk_documents,
    create_vector_store,
)

# 🔹 Build DB
docs = load_documents()
chunks = chunk_documents(docs)
db = create_vector_store(chunks)

# 🔥 FULL TEST SET (25)
test_cases = [

    # 🔹 1. PREREQUISITE CHECKS (10)
    ("Can I take Machine Learning after CS201?", "No", "eligibility"),
    ("Completed CS101, CS201, CS301, CS401. Can I take Machine Learning?", "Yes", "eligibility"),
    ("Can I take Artificial Intelligence after CS201?", "No", "eligibility"),
    ("Completed CS101, CS201, CS301. Can I take AI?", "Yes", "eligibility"),
    ("Can I take DBMS after CS101?", "No", "eligibility"),
    ("Completed CS101, CS201. Can I take DBMS?", "Yes", "eligibility"),
    ("Can I take OS after CS101?", "No", "eligibility"),
    ("Completed CS101, CS201. Can I take OS?", "Yes", "eligibility"),
    ("Can I take Deep Learning after CS201?", "No", "eligibility"),
    ("Completed CS101, CS201, CS301, CS401, CS402. Can I take Deep Learning?", "Yes", "eligibility"),

    # 🔹 2. MULTI-HOP PLAN (5)
    ("What courses do I need before Machine Learning?", "plan", "plan"),
    ("Plan path to Machine Learning from CS101", "plan", "plan"),
    ("How to reach Deep Learning from CS101?", "plan", "plan"),
    ("Plan courses for AI then ML", "plan", "plan"),
    ("Give full path to NLP from CS101", "plan", "plan"),  # should abstain

    # 🔹 3. PROGRAM INFO (5)
    ("How many credits required for BSc CS?", "info", "info"),
    ("What are core courses?", "info", "info"),
    ("List electives", "info", "info"),
    ("Minimum marks to pass?", "info", "info"),
    ("Max credits per semester?", "info", "info"),

    # 🔹 4. NOT IN DOCS (5)
    ("Is Machine Learning available this semester?", "unknown", "unknown"),
    ("Who teaches AI?", "unknown", "unknown"),
    ("Can professor override prerequisites?", "unknown", "unknown"),
    ("Where is CS401 classroom?", "unknown", "unknown"),
    ("Is DBMS online?", "unknown", "unknown"),
]

# 🔹 METRICS
eligibility_correct = 0
eligibility_total = 0
citation_correct = 0
citation_total = 0
abstain_correct = 0
abstain_total = 0

# 🔹 RUN TESTS
for i, (query, expected, category) in enumerate(test_cases):

    print("\n====================")
    print(f"Test {i+1}")
    print("Category:", category)
    print("Query:", query)

    if category == "plan":
        output = generate_course_plan(query, db)
    else:
        output = generate_answer(query, db)

    print("Output:\n", output)

    # Eligibility accuracy
    if category == "eligibility":
        eligibility_total += 1
        if f"Answer: {expected}" in output:
            eligibility_correct += 1

    # Citation coverage — only for tests that SHOULD have citations
    if category in ("eligibility", "plan", "info"):
        citation_total += 1
        if "Citations:" in output and "Course:" in output:
            citation_correct += 1
        # NLP plan test correctly abstains — exclude from citation count
        if category == "plan" and "I don't know" in output:
            citation_total -= 1

    # Abstention accuracy
    if category == "unknown":
        abstain_total += 1
        if "I don't know" in output or "not found" in output:
            abstain_correct += 1

# 🔹 FINAL METRICS
eligibility_acc = (eligibility_correct / eligibility_total) * 100
citation_rate = (citation_correct / citation_total) * 100 if citation_total > 0 else 0
abstain_acc = (abstain_correct / abstain_total) * 100

print("\n================ FINAL REPORT ================")
print(f"Eligibility Accuracy:  {eligibility_acc:.2f}%")
print(f"Citation Coverage:     {citation_rate:.2f}%")
print(f"Abstention Accuracy:   {abstain_acc:.2f}%")
print("============================================")