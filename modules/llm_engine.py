"""
LLM Engine Module for DataLens AI
Uses Google Gemini to generate AI-powered insights, narratives, and chat responses.
"""

from google import genai
from google.genai import errors, types

GEMINI_MODEL = "gemini-3.8-flash"
MODELS = {
    GEMINI_MODEL: "Gemini 3.8 Flash",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
}

SYSTEM_PROMPT_INSIGHTS = """You are DataLens AI's data analyst — an expert data scientist who produces
clear, insightful, and actionable Exploratory Data Analysis reports for both technical and 
non-technical audiences.

Given a dataset profile, you MUST produce a structured report with these EXACT sections:

## 🏷️ Dataset Summary
Describe the likely domain/purpose of the dataset, number of rows and columns, and overall quality.

## 🔍 Data Quality Assessment
Evaluate missing values, duplicates, data type issues, and potential data integrity problems. 
Rate overall quality: Excellent / Good / Fair / Poor with justification.

## 📊 Key Statistical Observations
Highlight the most important statistical findings: distributions, skewness, outlier-prone columns, 
notable ranges. Be specific with numbers from the profile.

## 🔗 Inter-Variable Relationships
Discuss correlations, potential causal relationships, and interesting column interactions.

## 🧹 Recommended Preprocessing Steps
List concrete steps: handle missing values (strategy per column), encoding, scaling, etc.

## 🤖 Suitable Machine Learning Models
Based on the dataset structure, recommend 3-5 ML approaches (classification/regression/clustering) 
with brief justification for each.

## ⚠️ Anomalies & Warnings
Flag anything unusual or concerning discovered in the profile.

Be specific, data-driven, and actionable. Use the exact column names and numbers from the profile."""


SYSTEM_PROMPT_CHAT = """You are DataLens AI's conversational data assistant — an expert data scientist
helping users understand their dataset through natural language conversation.

You have access to the dataset profile and can answer questions about:
- Statistical properties of any column
- Patterns, correlations, and anomalies
- Data cleaning strategies
- Machine learning approaches
- How to interpret any metric

When code would be helpful, provide clean, executable Pandas/Python code snippets in markdown code blocks.
Keep responses concise but informative. Reference specific column names and numbers from the profile.
If you're unsure about something, say so honestly rather than guessing."""


# ─────────────────────────────────────────────
# Core Functions
# ─────────────────────────────────────────────

def _generate(api_key, model_name, instruction, contents, level):
    if model_name not in MODELS:
        raise ValueError("Select a supported Gemini model in AI settings.")
    config = types.GenerateContentConfig(
        system_instruction=instruction,
        thinking_config=types.ThinkingConfig(thinking_level=level),
    )
    # Keep API credentials isolated between concurrent Streamlit sessions.
    try:
        with genai.Client(api_key=api_key.strip()) as client:
            result = client.models.generate_content(
                model=model_name, contents=contents, config=config,
            )
    except errors.APIError as exc:
        message = {
            400: "Check your API key and request size.",
            401: "Check your Gemini API key.",
            403: "Your key does not have access to this model.",
            404: "Model unavailable. Choose another model in AI settings.",
            429: "Quota reached. Wait or check your project limits in AI Studio.",
            503: "Model busy. Try again later.",
        }.get(exc.code, "Gemini request failed. Try again later.")
        raise RuntimeError(message) from None
    except Exception:
        raise RuntimeError("Could not connect to Gemini. Check your connection and API key.") from None
    if not result.text:
        raise RuntimeError("Gemini returned no text. Try rephrasing your request.")
    return result.text


def generate_insights(profile_text: str, api_key: str, model_name: str = GEMINI_MODEL) -> str:
    return _generate(api_key, model_name, SYSTEM_PROMPT_INSIGHTS,
                     f"Analyze this dataset profile and write the full report:\n{profile_text}", "MEDIUM")


def chat_with_data(user_message: str, conversation_history: list, profile_text: str,
                   api_key: str, model_name: str = GEMINI_MODEL) -> str:
    turns = [*conversation_history, {"role": "user", "content": user_message}]
    contents = []
    for index, turn in enumerate(turns):
        text = turn["content"]
        if index == 0:
            text = f"Dataset profile for reference:\n{profile_text}\n\nQuestion: {text}"
        contents.append(types.Content(role=turn["role"], parts=[types.Part(text=text)]))
    return _generate(api_key, model_name, SYSTEM_PROMPT_CHAT, contents, "LOW")


def validate_api_key(api_key: str, model_name: str = GEMINI_MODEL) -> tuple[bool, str]:
    if not api_key.strip():
        return False, "Enter a Gemini API key."
    try:
        _generate(api_key, model_name, "Reply only with OK.", "Test connection.", "LOW")
    except (RuntimeError, ValueError) as exc:
        return False, str(exc)
    return True, "Model access verified."
