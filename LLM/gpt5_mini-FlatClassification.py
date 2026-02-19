<address>import os, json, ast
from openai import AzureOpenAI
import pandas as pd

import json, re, ast
import Config
import ast

import logging
logging.basicConfig(filename = r'<address>',
                    level = logging.DEBUG,
                    format = '%(asctime)s:%(levelname)s:%(name)s:%(message)s')


# ==== ADD NEAR THE TOP (helpers) ====
_R_EMAIL   = re.compile(r'[A-Za-z0-9.%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
_R_PHONE   = re.compile(r'(?<!\d)(\+?\d[\d\-\s()]{7,}\d)')
_R_IBAN    = re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b')
_R_LONGDIG = re.compile(r'\b\d{8,}\b')
_R_DATE    = re.compile(r'\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[-/]\d{2}[-/]\d{2})\b')
_R_RISKY   = re.compile(r'\b(suicide|self harm|kill|rape|porn|nude|bomb|gun|knife|terror)\b', re.I)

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
def _resp_to_text(resp) -> str:
    """Get plain text from Azure Responses API object across SDK variants."""
    # 1) Newest SDK often exposes output_text directly
    txt = getattr(resp, "output_text", None)
    if txt:
        return txt.strip()

    # 2) Walk the structured payload
    try:
        for msg in resp.output:               # list of messages
            for part in msg.content:          # list of content parts
                # part.type is usually "output_text" or "text"
                t = getattr(part, "text", None)
                if t:
                    return t.strip()
    except Exception:
        pass
    return ""

def _text_to_json(text: str) -> dict:
    """Parse model text into a dict {'subtopics': [...]} robustly."""
    # strip code fences if any
    text = re.sub(r"^(?:json)?|$", "", text.strip(), flags=re.MULTILINE)
    # try json first
    try:
        return json.loads(text)
    except Exception:
        # sometimes models return single-quoted or slightly non-JSON
        try:
            obj = ast.literal_eval(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"subtopics": []}

#########################

# Uncomment to run Open AI models:
endpoint = "https://x7125-me92xe19-eastus2.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview"

model_name = "gpt-5-mini"
deployment = "gpt-5-mini"
logging.info(f"starting {model_name}")

subscription_key = "api"
api_version = "2025-04-01-preview"

client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)

df = pd.read_csv(r"<address>") 
# transcriptions_short.csv
# final_full_transcriptions.csv

df["full_text"] = df["Transcription"].apply(
    lambda x: ' '.join(map(str, (ast.literal_eval(x) if isinstance(x, str) and x.strip().startswith('[') else x)))
    if isinstance(x, (list, tuple)) or (isinstance(x, str) and x.strip().startswith('['))
    else ('' if pd.isna(x) else str(x))
)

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
        "4. Output in JSON with keys: subtopics."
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
            response_topic_subtopic = client.responses.create(
                model=deployment,
                input=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ],
            )
            txt  = _resp_to_text(response_topic_subtopic)
        except Exception as e:
            print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
            return FALLBACK_TOPIC_SUBTOPIC

        if not txt or "cannot assist" in txt.lower() or "sorry" in txt.lower():
            return FALLBACK_TOPIC_SUBTOPIC

        data = _text_to_json(txt)
        
        # subs = data.get("subtopics", [])
        subs = [t for t in data.get("subtopics", []) if str(t).strip()]

        print(f"init subs {subs}")

        VALID_PAIRS = set(taxonomy)
        
        print(f"VALID_PAIRS {VALID_PAIRS}")
        
        subs = [str(s).strip() for s in subs if str(s).strip()]
    
        pred_subs = []
        for sub in subs:                       # raw like "Others-Others" or just "Others"
            if sub in VALID_PAIRS:            # keep only valid subs for this topic
                pred_subs.append(sub)
        
        response_subtopics_final = []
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

logging.info(f"ending {model_name}")

print("Done")

