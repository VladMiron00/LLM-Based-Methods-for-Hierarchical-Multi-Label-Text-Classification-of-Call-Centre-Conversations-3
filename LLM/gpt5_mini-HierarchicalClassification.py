import os, json, ast
from openai import AzureOpenAI
import pandas as pd

import json, re, ast
import Config
import ast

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

endpoint = "https://x7125-me92xe19-eastus2.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview"

model_name = "gpt-5-mini"
deployment = "gpt-5-mini"

subscription_key = "api"
api_version = "2025-03-01-preview"

logging.info(f"starting {model_name}-hierarchical")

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
        "2. Determine one or more main topics from the list provided. You must output AT LEAST one topic. The topic you choose must exactly match the letter and length of one or more of the topics provided as options.\n"
        "3. If none fit, return the fallback label 'Others'. Never quote the transcript or include PII; output JSON only.\n"
        "4. Output in JSON with keys: topics."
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
            resp = client.responses.create(
                model=deployment,
                input=[{"role":"system","content":system_msg},
                    {"role":"user","content":user_msg}],
                # keep your response_format / max_output_tokens if you use them
            )
            txt  = _resp_to_text(resp)#.strip() 
        except Exception as e:
            print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
            topics = FALLBACK_TOPIC
            response_subtopics_final = FALLBACK_SUBTOPIC
            predicted_label = ['Others-Others']
            
            return [topics, response_subtopics_final, predicted_label]
        
        
        # Heuristic: if it looks like a refusal or empty, use fallback
        if not txt or "cannot assist" in txt.lower() or "sorry" in txt.lower():
            topics = FALLBACK_TOPIC
            response_subtopics_final = FALLBACK_SUBTOPIC
            predicted_label = ['Others-Others']
            
            return [topics, response_subtopics_final, predicted_label]
        
        data = _text_to_json(txt)                   

        # print(f"init txt {txt}")
        # print(f"init data {data}")
        # data_topics = data.get("topics", [])
        # print(f"data.get(topics, []) {data_topics}")
        
        topics = [t for t in data.get("topics", []) if str(t).strip()]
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
        system_msg_sub = (
            "You are a call center conversation classifier. You must:\n"
            "1. Read the conversation.\n"
            "2. Determine one or subtopics from the list provided. You must output AT LEAST one subtopic. The subtopic you choose must exactly match the letter and length of one or more of the subtopics provided as options.\n"
            "3. If none fit, return the fallback label 'Others'. Never quote the transcript or include PII; output JSON only.\n"
            "4. Output in JSON with keys: subtopics."
        )
        
        subtopics_text="\n".join(f"- {subtopic}" for subtopic in taxonomy.get(topic))

        print(f"subtopics_text {subtopics_text}")
        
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
                resp_sub = client.responses.create(
                    model=deployment,
                    input=[{"role":"system","content":system_msg_sub},
                        {"role":"user","content":user_msg_sub}],
                )
                txt  = _resp_to_text(resp_sub).strip()
                
            except Exception as e:
                print(f"☠️☠️☠️☠️Azure error in topics☠️☠️☠️☠️: {e}")
                topics = FALLBACK_TOPIC
                response_subtopics_final = FALLBACK_SUBTOPIC
                predicted_label = ['Others-Others']
                
                return [topics, response_subtopics_final, predicted_label]

            data = _text_to_json(txt)
            
            subtopics = data.get("subtopics", [])
            
            print(f"txt 2 {txt}")
            print(f"data 2 {data}")
                            
            # allowed subtopics for this topic
            ALLOWED_SUBS = {x for x in Config.taxonomy_hierarchical.get(topic, [])}

            print(f"ALLOWED_SUBS 2 {ALLOWED_SUBS}")

            valid_subs = []
            for sub in subtopics:                       # raw like "Others-Others" or just "Others"
                if sub in ALLOWED_SUBS:            # keep only valid subs for this topic
                    valid_subs.append(sub)

            if valid_subs != []:                         # got something non-empty
                response_subtopics_final.append(valid_subs)
                
                predicted_label.extend(f"{topic.strip()}-{s.strip()}" for s in valid_subs)
                
                break

            # empty → count a blank, maybe bail out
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

logging.info(f"ending {model_name}-hierarchical")
print("Done")

