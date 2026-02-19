import os, json, ast
import pandas as pd

import json, re, ast
import Config
import ast

from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential

from openai import OpenAI, RateLimitError, APIStatusError
import time

# ==== ADD NEAR THE TOP (helpers) ====
_R_EMAIL   = re.compile(r'[A-Za-z0-9.%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
_R_PHONE   = re.compile(r'(?<!\d)(\+?\d[\d\-\s()]{7,}\d)')
_R_IBAN    = re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b')
_R_LONGDIG = re.compile(r'\b\d{8,}\b')
_R_DATE    = re.compile(r'\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[-/]\d{2}[-/]\d{2})\b')
_R_RISKY   = re.compile(r'\b(suicide|self harm|kill|rape|porn|nude|bomb|gun|knife|terror)\b', re.I)

import logging
logging.basicConfig(filename = r'<address>',
                    level = logging.INFO,
                    format = '%(asctime)s:%(levelname)s:%(name)s:%(message)s')

def sanitize(text: str, max_chars: int = 1500) -> str:
    s = text or ""
    s = _R_EMAIL.sub("<EMAIL>", s)
    s = _R_PHONE.sub("<PHONE>", s)
    s = _R_IBAN.sub("<IBAN>", s)
    s = _R_LONGDIG.sub("<NUM>", s)
    s = _R_DATE.sub("<DATE>", s)
    s = _R_RISKY.sub("<SENSITIVE>", s)
    # compress whitespace
    s = " ".join(s.split())
    return s[:max_chars]

# ==== AFTER YOU GET resp ====
def extract_json(text: str) -> dict:
    m = re.search(r'\{[\s\S]*\}', text)

    if not m:
        return {}

    candidate = m.group(0)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        fixed = re.sub(r"(?<!\\)'", '"', candidate)
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            return json.loads(fixed)
        except Exception:
            return {}

def extract_subtopics(text: str) -> list:
    obj = extract_json(text)
    return obj.get("subtopics", [])





###############################################################
endpoint = "https://x7125-me92xe19-eastus2.services.ai.azure.com/"


api_version = "2024-05-01-preview" #"2025-03-01-preview"


model_name = "grok-3-mini"
deployment_name = "grok-3-mini"
logging.info(f"starting {model_name} flat")
api_key = "api"

# client = OpenAI(
#     base_url=f"{endpoint}",
#     api_key=api_key,
#     max_retries=0
# )

client = OpenAI(
    api_key=api_key, #AZURE_AI_KEY,
    base_url= f"{endpoint}/models" #AZURE_AI_BASE
    ,default_query={"api-version": api_version},
    timeout=60,
    max_retries=0
)

df = pd.read_csv(r"<address>") 
# transcriptions_short.csv
# final_full_transcriptions.csv

df["full_text"] = df["Transcription"].apply(
    lambda x: ' '.join(map(str, (ast.literal_eval(x) if isinstance(x, str) and x.strip().startswith('[') else x)))
    if isinstance(x, (list, tuple)) or (isinstance(x, str) and x.strip().startswith('['))
    else ('' if pd.isna(x) else str(x))
)

#current flat taxonomy makes it so we strictly respect the hierarchy, but we select both the topic and subtopic at once
# other flat predictors would predict l1 first and then l2 independently, making it possible to create non-hierarchical respecting preds
taxonomy=Config.taxonomy_flat

def classify_conversation(transcript: str) -> str:
    MAX_BLANK = 10
    FALLBACK_TOPIC_SUBTOPIC = ["Others-Others"]
    # track blanks for THIS recording
    blanks = 0
    
    system_msg = (
        "You are a call center conversation classifier. You must:\n"
        "1. Read the conversation.\n"
        "2. Determine one or more topic-subtopic pairs from the list provided. You must output AT LEAST one topic-subtopic pair. The topic you choose must exactly match the letter and length of one or more of the topic-subtopic pairs provided as options.\n"
        "3. If none fit, return the fallback topic-subtopic pair 'Others-Others'. Never quote the transcript or include PII; output JSON only.\n"
        "4. Output strictly in the format {\"subtopics\": [\"<Topic1>-<Subtopic1>\", \"<Topic2>-<Subtopic2>\",... etc]} \n"
        "5. Output in JSON with keys: subtopics."
    )

    topic_subtopic_text="\n".join(f"- {topic_subtopic}" for topic_subtopic in taxonomy)

    clean = sanitize(transcript)

    user_msg = f"""
        Choose one of the topics from the list, exactly as they are written.\n
        <TOPIC-SUBTOPIC PAIRS>\n
        {topic_subtopic_text}\n
        </TOPIC-SUBTOPIC PAIRS>\n
        END_OF_TOPIC_SUBTOPIC_PAIRS\n
        You must choose at least one topic subtopic pair.\n
        The transcript that needs to be classified is: {clean}
        """

    while True:

        try:
            time.sleep(1)
            print("aici")
            response_topic_subtopic = client.chat.completions.create(
                model= model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ],
                temperature=0,
                timeout=60)
            print("dupa request")

            response_topic_subtopic = response_topic_subtopic.choices[0].message.content

            print(f"here response_topic_subtopic {response_topic_subtopic}")
        except RateLimitError as e:
            print("Rate limit error:", e)
            print("Status:", e.status_code)
            print("Body:", e.response.body if hasattr(e, "response") else None)
        except APIStatusError as e:
            print("API Status Error:", e.status_code)
            print("Body:", e.response.body)
        except Exception as e:
            print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
            return FALLBACK_TOPIC_SUBTOPIC
        
        response_topic_subtopic = extract_subtopics(response_topic_subtopic)
        print(f"3 response_topic_subtopic {response_topic_subtopic}")

        subs = response_topic_subtopic

        print(f"init subs {subs}")

        VALID_PAIRS = set(taxonomy)
        
        subs = [str(s).strip() for s in subs if str(s).strip()]
    
        pred_subs = []
        for sub in subs:                       # raw like "Others-Others" or just "Others"
            if sub in VALID_PAIRS:            # keep only valid subs for this topic
                pred_subs.append(sub)

        print(f"pred_subs {pred_subs}")

        if pred_subs != []:                         # got something non-empty
            return pred_subs

        blanks += 1                            # <<< NEW
        if blanks >= MAX_BLANK:               # <<< NEW
            return (FALLBACK_TOPIC_SUBTOPIC)
                            
df["result"] = df["full_text"].apply(classify_conversation)


df["subtopics"] = df["result"].apply(
    lambda v: [] if (v is None or (not isinstance(v, (list, tuple)) and pd.isna(v)))
    else [p.split("-", 1)[1].strip()
          for p in (v if isinstance(v, (list, tuple))
                    else [s.strip() for s in str(v).replace("–","-").replace("—","-").split(",") if s.strip()])
          if "-" in p]
)

df["topics"] = df["result"].apply(
    lambda v: [] if (v is None or (not isinstance(v, (list, tuple)) and pd.isna(v)))
    else [p.split("-", 1)[0].strip()
          for p in (v if isinstance(v, (list, tuple))
                    else [s.strip() for s in str(v).replace("–","-").replace("—","-").split(",") if s.strip()])
          if "-" in p]
)

df.to_csv(rf"<address>_{model_name}.csv"
          , index=False)

logging.info(f"ending {model_name} flat")
print("Done")

