from ingest import generate_answer, generate_course_plan, load_documents, chunk_documents, create_vector_store

# Build DB
docs = load_documents()
chunks = chunk_documents(docs)
db = create_vector_store(chunks)

# Test cases
test_cases = [
    ("Can I take Machine Learning after CS201?", "No"),
    ("Completed CS101, CS201, CS301, CS401. Can I take Machine Learning?", "Yes"),
    ("Can I take Artificial Intelligence after CS201?", "No"),
    ("Completed CS101, CS201, CS301. Can I take AI?", "Yes"),
]

correct = 0

for i, (query, expected) in enumerate(test_cases):
    result = generate_answer(query, db)

    print("\n-------------------")
    print("Test", i+1)
    print("Query:", query)
    print("Expected:", expected)
    print("Output:", result)

    if f"Answer: {expected}" in result:
        correct += 1

total = len(test_cases)
accuracy = (correct / total) * 100

print("\n===================")
print("Score:", correct, "/", total)
print("Accuracy:", accuracy, "%")