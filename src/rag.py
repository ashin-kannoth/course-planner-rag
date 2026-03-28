from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline


def get_llm():
    pipe = pipeline(
        "text-generation",
        model="google/flan-t5-base",
        max_new_tokens=200
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    return llm