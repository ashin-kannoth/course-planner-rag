import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# 📁 Data path
DATA_PATH = "../data"

MODEL_NAME = "google/flan-t5-base"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)


# ---------------- LOAD ----------------
def load_documents():
    docs = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".txt"):
            with open(os.path.join(DATA_PATH, file), "r", encoding="utf-8") as f:
                text = f.read()
                if text.strip():
                    docs.append({"text": text, "source": file})
    return docs


# ---------------- CHUNK ----------------
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = []
    for doc in documents:
        parts = splitter.split_text(doc["text"])
        for part in parts:
            chunks.append({"text": part, "source": doc["source"]})
    return chunks


# ---------------- VECTOR DB ----------------
def create_vector_store(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    return FAISS.from_texts(texts, embeddings)


# ---------------- EXTRACT PREREQS ----------------
def extract_prerequisites(text):
    prereqs = []
    lines = text.split("\n")
    capture = False
    for line in lines:
        if "Prerequisites" in line:
            capture = True
            continue
        if capture:
            if line.strip() == "":
                break
            if line.startswith("- CS"):
                prereqs.append(line.strip())
    return prereqs


# ---------------- TARGET NAME ----------------
def extract_target_name(query):
    query = query.lower()
    if "machine learning" in query or " ml" in query:
        return "Machine Learning"
    if "artificial intelligence" in query or " ai" in query:
        return "Artificial Intelligence"
    if "deep learning" in query:
        return "Deep Learning"
    if "nlp" in query or "natural language processing" in query:
        return "Natural Language Processing"
    if "os" in query or "operating systems" in query:
        return "Operating Systems"
    if "dbms" in query or "database" in query:
        return "Database Management Systems"
    if "cloud" in query:
        return "Cloud Computing"
    if "web" in query:
        return "Web Development"
    return None


# ---------------- FIND TARGET ----------------
def find_target_course(query, db):
    target_name = extract_target_name(query)
    if not target_name:
        return None

    all_docs = db.similarity_search("", k=50)
    for d in all_docs:
        if "Course:" in d.page_content:
            title_line = d.page_content.split("\n")[0]
            parts = title_line.split("-")
            if len(parts) > 1:
                course_name = parts[1].strip().lower()
                if course_name == target_name.lower():
                    return d.page_content

    # Course not found in catalog → return None to trigger abstention
    return None


# ---------------- SAFE ABSTENTION ----------------
def not_in_catalog_response(reason="Course not found in catalog."):
    return f"""Answer: I don't know

Why:
{reason}

Citations:
None

Clarifying Questions:
None

Assumptions / Not in Catalog:
Check university website or official timetable."""


# ---------------- CLARIFYING QUESTIONS ----------------
def needs_clarification(query):
    """Only ask clarifying questions when truly ambiguous —
    meaning no target course AND no completed courses found."""
    query_lower = query.lower()
    questions = []

    completed = re.findall(r'CS\d+', query)
    target = extract_target_name(query)

    # Only block if BOTH target course AND completed courses are missing
    if not target and not completed:
        if any(k in query_lower for k in ["plan", "path", "next", "semester"]):
            questions.append("1. What courses have you already completed? (e.g., CS101, CS201)")
            questions.append("2. What is your target course or major?")

    return questions


# ---------------- FORMAT RESPONSE ----------------
def format_response(answer, why, citations, query, assumptions=""):
    """Wraps every response in the mandatory assessment output format."""
    query_lower = query.lower()

    # Only generate clarifying questions for plan/path queries
    # and only when truly ambiguous (no target + no completed courses)
    clarifying = []
    if any(k in query_lower for k in ["plan", "path"]):
        clarifying = needs_clarification(query)

    if not assumptions:
        if any(k in query_lower for k in ["plan", "path"]):
            assumptions = "Course availability by semester is not in the catalog. Verify with the university timetable."
        else:
            assumptions = "None"

    clarifying_str = "\n".join(clarifying) if clarifying else "None"

    return f"""{answer}

Why:
{why}

Citations:
{citations}

Clarifying Questions:
{clarifying_str}

Assumptions / Not in Catalog:
{assumptions}"""


# ---------------- GENERATE ANSWER ----------------
def generate_answer(query, db):
    query_lower = query.lower()

    # 🔥 UNKNOWN QUERIES
    unknown_keywords = [
        "who teaches", "professor", "classroom",
        "available this semester", "online", "schedule"
    ]
    if any(k in query_lower for k in unknown_keywords):
        return format_response(
            answer="Answer: I don't know",
            why="This information is not available in the dataset.",
            citations="None",
            query=query,
            assumptions="Check university website or official timetable."
        )

    # 🔥 PROGRAM / POLICY QUERIES
    if any(k in query_lower for k in ["credits", "core", "electives", "marks", "semester"]):
        docs = db.similarity_search(query, k=3)
        important_lines = []
        citations = []

        for d in docs:
            lines = d.page_content.split("\n")
            for line in lines:
                line_lower = line.lower()
                if "core" in query_lower and "core courses" in line_lower:
                    important_lines.append(line.strip())
                elif "elective" in query_lower and "electives" in line_lower:
                    important_lines.append(line.strip())
                elif "credit" in query_lower and "total credits" in line_lower:
                    important_lines.append(line.strip())
                elif "credit" in query_lower and "maximum credits" in line_lower:
                    important_lines.append(line.strip())
                elif "marks" in query_lower and "minimum" in line_lower:
                    important_lines.append(line.strip())
                elif "semester" in query_lower and "semester" in line_lower:
                    important_lines.append(line.strip())

            title = lines[0].strip()
            if not title.startswith("Course:"):
                title = f"Course: {title}"
            citations.append(title)

        important_lines = list(dict.fromkeys(important_lines))
        if not important_lines:
            important_lines.append("Relevant information not clearly found in dataset.")

        return format_response(
            answer=f"Answer:\n{chr(10).join(f'- {line}' for line in important_lines)}",
            why="Filtered program/policy information based on query intent.",
            citations=", ".join(citations),
            query=query
        )

    # 🔥 ELIGIBILITY
    target_course = find_target_course(query, db)

    if not target_course:
        target_name = extract_target_name(query)
        reason = (
            f'"{target_name}" was not found in the course catalog.'
            if target_name
            else "Course not found in dataset."
        )
        return format_response(
            answer="Answer: I don't know",
            why=reason,
            citations="None",
            query=query,
            assumptions="Check university website or official timetable."
        )

    prereqs = extract_prerequisites(target_course)
    completed = re.findall(r'CS\d+', query)

    missing = []
    for p in prereqs:
        code = re.search(r'CS\d+', p).group()
        if code not in completed:
            missing.append(p)

    raw_title = target_course.split("\n")[0].strip()
    citation = raw_title if raw_title.startswith("Course:") else f"Course: {raw_title}"

    if missing:
        return format_response(
            answer="Answer: No",
            why=f"Missing: {', '.join(missing)}",
            citations=citation,
            query=query
        )
    else:
        return format_response(
            answer="Answer: Yes",
            why="All prerequisites satisfied",
            citations=citation,
            query=query
        )


# ---------------- COURSE PLAN ----------------
def generate_course_plan(query, db):
    completed = set(re.findall(r'CS\d+', query))

    # Only ask clarifying questions if truly ambiguous
    # (no target course AND no completed courses)
    clarifying = needs_clarification(query)
    if clarifying:
        return format_response(
            answer="Answer: I need more information before generating a plan.",
            why="Both target course and completed courses are missing from your query.",
            citations="None",
            query=query
        )

    # Build course map from vector store
    course_map = {}
    all_docs = db.similarity_search("", k=50)
    for d in all_docs:
        if "Course:" in d.page_content:
            title = d.page_content.split("\n")[0]
            match = re.search(r'CS\d+', title)
            if match:
                course_map[match.group()] = d.page_content

    # Check target course exists in catalog
    target_course = find_target_course(query, db)
    if not target_course:
        target_name = extract_target_name(query)
        reason = (
            f'"{target_name}" was not found in the course catalog. '
            f'A course plan cannot be generated for a course not in the catalog.'
            if target_name
            else "Target course not found in dataset."
        )
        return format_response(
            answer="Answer: I don't know",
            why=reason,
            citations="None",
            query=query,
            assumptions="Check university website or official timetable."
        )

    target_code_match = re.search(r'CS\d+', target_course)
    if not target_code_match:
        return format_response(
            answer="Answer: I don't know",
            why="Could not identify a valid course code for the target course.",
            citations="None",
            query=query
        )

    target_code = target_code_match.group()
    if target_code not in course_map:
        return format_response(
            answer="Answer: I don't know",
            why=f"Course {target_code} data is incomplete in the catalog.",
            citations="None",
            query=query
        )

    # Resolve prerequisite chain recursively
    plan = []
    visited = set()

    def resolve(code):
        if code in completed or code in visited:
            return
        if code not in course_map:
            return  # skip unknown codes silently
        visited.add(code)
        prereqs = extract_prerequisites(course_map[code])
        for p in prereqs:
            match = re.search(r'CS\d+', p)
            if match:
                resolve(match.group())
        plan.append(code)

    resolve(target_code)

    # Deduplicate preserving order
    seen = set()
    plan = [x for x in plan if not (x in seen or seen.add(x))]

    if not plan:
        return format_response(
            answer="Answer: No additional courses needed.",
            why="All prerequisites already completed.",
            citations="None",
            query=query
        )

    readable = []
    citations = []
    for code in plan:
        raw_title = course_map[code].splitlines()[0].strip()
        title = raw_title if raw_title.startswith("Course:") else f"Course: {raw_title}"
        readable.append(f"Take {title}")
        citations.append(title)

    plan_text = f"📚 COURSE PLAN:\n\n{chr(10).join(readable)}"

    return format_response(
        answer=plan_text,
        why="This plan strictly follows prerequisite dependencies for the target course.",
        citations=", ".join(citations),
        query=query,
        assumptions="Course availability by semester is not guaranteed. Verify with the university timetable before enrolling."
    )