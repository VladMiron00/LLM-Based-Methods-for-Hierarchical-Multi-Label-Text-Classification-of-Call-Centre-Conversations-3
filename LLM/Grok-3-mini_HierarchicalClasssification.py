import os, json, ast
import pandas as pd

import json, re, ast
import Config
import ast

from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential

from openai import OpenAI
import time
import logging
logging.basicConfig(filename = r'<address>',
                    level = logging.INFO,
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
def extract_json(text: str) -> dict:
    m = re.search(r'\{[\s\S]*\}', text)

    if not m:
        return {}

    candidate = m.group(0)
    print(f"candidate {json.loads(candidate)}")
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

def extract_topics(text: str) -> list:
    obj = extract_json(text)

    return obj.get("topics", [])

endpoint = "https://x7125-me92xe19-eastus2.services.ai.azure.com/models/chat/completions?api-version=2024-05-01-preview"

model_name = "grok-3-mini"
deployment_name = "grok-3-mini"
logging.info(f"starting {model_name} hierarchical")

api_key = "apikey"
api_version = "2024-05-01-preview" #"2025-03-01-preview"

AZURE_AI_KEY = os.getenv("apikey")
AZURE_AI_BASE = "https://westeurope.services.ai.azure.com/"

client = OpenAI(
    api_key= api_key, #AZURE_AI_KEY,
    base_url= f"{endpoint}/models" #AZURE_AI_BASE
    ,default_query={"api-version": api_version},
)
print("aici")

df = pd.read_csv(r"<address>") 
# transcriptions_short.csv
# final_full_transcriptions.csv

df["full_text"] = df["Transcription"].apply(
    lambda x: ' '.join(map(str, (ast.literal_eval(x) if isinstance(x, str) and x.strip().startswith('[') else x)))
    if isinstance(x, (list, tuple)) or (isinstance(x, str) and x.strip().startswith('['))
    else ('' if pd.isna(x) else str(x))
)

taxonomy=Config.taxonomy_hierarchical

def classify_conversation(transcript: str):
    MAX_BLANK = 10
    FALLBACK_TOPIC = ["Others"]
    FALLBACK_SUBTOPIC = ["Others"]
    # track blanks for THIS recording
    blanks = 0

    system_msg = (
        "You are a call center conversation classifier. You must:\n"
        "1. Read the conversation.\n"
        "2. Determine one or more topics from the list provided. You must output AT LEAST one topic. The topic you choose must exactly match the letter and length of one or more of the topic-subtopic pairs provided as options.\n"
        "3. If none fit, return the fallback topics 'Others'. Never quote the transcript or include PII; output JSON only.\n"
        "4. Output strictly in the format {\"topics\": [\"<Topic1>\", \"<Topic2>\",... etc]} \n"
        "5. Output in JSON with keys: topics."
    )
    
    
    topics_text="\n".join(f"- {topic}" for topic in taxonomy)

    clean = sanitize(transcript)

    user_msg = f"""
        Choose one of the topics from the list, exactly as they are written.\n
        <TOPICS>\n
        {topics_text}\n
        </TOPICS>\n
        END_OF_TOPICS\n
        You must choose at least one topic.\n
        The transcript that needs to be classified is: {clean}
        """

    # -------- TOPIC SELECTION --------
    while True:
        # ... build system_msg, user_msg, call the model ...
        try:
            time.sleep(1)
            print("inainte de create")
            response_topic = client.chat.completions.create(
                model= model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ],
                temperature=0)
            print("dupa")

            response_topic = response_topic.choices[0].message.content

            print(f"here response_topic {response_topic}")
        except Exception as e:
            print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
            topics = FALLBACK_TOPIC
            response_subtopics_final = FALLBACK_SUBTOPIC
            predicted_label = ['Others-Others']
            return [topics, response_subtopics_final, predicted_label]
        
        response_topic = extract_topics(response_topic)
        print(f"3 response_topic_subtopic {response_topic}")
        
        topics = response_topic

        print(f"init topics {topics}")
        
        # topics = [t for t in data.get("topics", []) if str(t).strip()]
        VALID_TOPICS = set(Config.taxonomy_hierarchical.keys())
        
        print(f"init topics {topics}")
        print(f"VALID_TOPICS {VALID_TOPICS}")

        if topics != [] and set(map(str.strip, topics)).issubset(VALID_TOPICS):
            break
        
        print(f"set(map(str.strip, topics)) {set(map(str.strip, topics))}")
        
        blanks += 1                                # <<< NEW
        if blanks >= MAX_BLANK:                   # <<< NEW
            return (FALLBACK_TOPIC, FALLBACK_SUBTOPIC)

    # -------- SUBTOPIC SELECTION (per topic) --------
    response_subtopics_final = []
    predicted_label = []

    for topic in topics:
        system_msg_top = (
            "You are a call center conversation classifier. You must:\n"
            "1. Read the conversation.\n"
            "2. Determine one or more subtopics from the list provided. You must output AT LEAST one subtopic. The topic you choose must exactly match the letter and length of one or more of the subtopics provided as options.\n"
            "3. If none fit, return the fallback subtopic 'Others-Others'. Never quote the transcript or include PII; output JSON only.\n"
            "4. Output strictly in the format {\"subtopics\": [\"<Subtopic1>\", \"<Subtopic2>\",... etc]} \n"
            "5. Output in JSON with keys: subtopics."
        )
        subtopics_text="\n".join(f"- {subtopic}" for subtopic in taxonomy.get(topic))

        print(f"subtopics_allowed {subtopics_text}")
        
        user_msg_sub = f"""
            Choose one of the subtopics from the list, exactly as they are written.\n
            <SUBTOPICS>\n
            {subtopics_text}\n
            </SUBTOPICS>\n
            END_OF_SUBTOPICS\n
            You must choose at least one subtopic.\n
            The transcript that needs to be classified is: {clean}
            """
            
        while True:
            # ... build per-topic prompt, call the model ...
            try:
                time.sleep(1)
                response_subtopic = client.chat.completions.create(
                    model= model_name,
                    messages=[
                        {"role": "system", "content": system_msg_top},
                        {"role": "user", "content": user_msg_sub}
                    ],
                temperature=0)
                
                response_subtopic = response_subtopic.choices[0].message.content
                print(f"here response_topic_subtopic {response_subtopic}")
                
            except Exception as e:
                print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
                topics = FALLBACK_TOPIC
                response_subtopics_final = FALLBACK_SUBTOPIC
                predicted_label = ['Others-Others']
                
                return [topics, response_subtopics_final, predicted_label]

            # data = _text_to_json(txt)
            
            # subtopics = data.get("subtopics", [])
            response_subtopic = extract_subtopics(response_subtopic)
            print(f"3 response_topic_subtopic {response_subtopic}")

            subs = response_subtopic
                            
            # allowed subtopics for this topic
            ALLOWED_SUBS = {x for x in Config.taxonomy_hierarchical.get(topic, [])}

            print(f"ALLOWED_SUBS 2 {ALLOWED_SUBS}")

            valid_subs = []
            for sub in subs:                       # raw like "Others-Others" or just "Others"
                if sub in ALLOWED_SUBS:            # keep only valid subs for this topic
                    valid_subs.append(sub)

            if valid_subs != []:                         # got something non-empty
                response_subtopics_final.append(valid_subs)
                
                predicted_label.extend(f"{topic.strip()}-{s.strip()}" for s in valid_subs)
                
                break

            blanks += 1                            # <<< NEW
            if blanks >= MAX_BLANK:               # <<< NEW
                return (FALLBACK_TOPIC, FALLBACK_SUBTOPIC) # was return ([FALLBACK_TOPIC], [[FALLBACK_SUBTOPIC]])

    print(f"final topics {topics}")
    print(f"response_subtopics_final {response_subtopics_final}")

    Label_pair = [topics]
    
    return [topics, response_subtopics_final, predicted_label]

df["result"] = df["full_text"].apply(classify_conversation)

df[["topics", "subtopics", "predicted_label"]] = pd.DataFrame(df["result"].tolist(), index=df.index)

df.to_csv(rf"<address>_{model_name}.csv"
          , index=False)
logging.info(f"starting {model_name} hierarchical")

print("Done")

