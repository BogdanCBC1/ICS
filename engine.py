import sys
import os
import time
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

current_dir = os.getcwd()
sys.path.append(os.path.join(current_dir, 'sql_model'))
sys.path.append(os.path.join(current_dir, 'xss_model'))

from sql_model.sql_inference import SQLiDetector
from xss_model.xss_inference import XSSDetector

ml_resources = {}

def load_models():
    print("--- ENGINE: LOADING RESOURCES ---")

    ml_resources["sql"] = SQLiDetector(artifacts_dir="sql_model/artifacts/sqli_charcnn")
    ml_resources["xss"] = XSSDetector(artifacts_dir="xss_model/artifacts/xss_charcnn")

    llm = ChatOllama(
        model="deepseek-r1-distill-llama:8B-Q4_K_M",
        base_url="http://localhost:12434",
        temperature=0
    )

    router_template = """
    You are a Cyber Security Router. You have two detection tools:
    1. SQL_SCANNER: For database queries, SQL syntax, 'OR 1=1', unions, or dashes.
    2. XSS_SCANNER: For HTML tags, scripts, alerts, brackets < >, or JavaScript events.

    Analyze the following text: "{text}"

    Return ONLY one word: 'SQL' or 'XSS'. If you are unsure, default to 'XSS'.
    """

    prompt = PromptTemplate.from_template(router_template)
    ml_resources["router_chain"] = prompt | llm | StrOutputParser()

    print("All models loaded successfully")

def cleanup_models():
    ml_resources.clear()
    print("--- ENGINE: RESOURCES RELEASED ---")


def process_scan(text: str) -> dict:
    if not ml_resources:
        raise RuntimeError("Models not loaded. Application startup failed.")

    try:
        time_now = time.time()
        raw_decision = ml_resources["router_chain"].invoke({"text": text})
        print(f"Inference time: {time.time() - time_now}")

        # Robust parsing of LLM output
        decision = "XSS"  # Default fallback
        if "SQL" in raw_decision.upper():
            decision = "SQL"
        elif "XSS" in raw_decision.upper():
            decision = "XSS"
    except Exception as e:
        # Fallback to XSS scanner if router fails
        print(f"Router Error: {e}")
        decision = "XSS"

    if decision == "SQL":
        result = ml_resources["sql"].predict(text)
        confidence = result['prob_sqli']
        is_threat = result['is_sqli']
        threat_type = "SQL Injection"
    else:
        result = ml_resources["xss"].predict(text)
        confidence = result['prob_xss']
        is_threat = result['is_xss']
        threat_type = "XSS Attack"

    return {
        "status": "DANGER" if is_threat else "SAFE",
        "threat_type": threat_type,
        "confidence": confidence,
        "router_decision": decision
    }