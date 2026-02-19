import os, wave
import sys
import csv
import time
import logging
from pathlib import Path
from datetime import datetime
from pydub import AudioSegment
import azure.cognitiveservices.speech as speechsdk
from azure.cognitiveservices.speech import translation as spt  
import threading


import subprocess, shutil

# <<< EDIT to your actual ffmpeg install >>>
FFMPEG_BIN  = r"<address>\ffmpeg.exe"
FFPROBE_BIN = r"<address>\ffprobe.exe"

# Tell pydub explicitly
AudioSegment.converter = FFMPEG_BIN
AudioSegment.ffmpeg = FFMPEG_BIN
AudioSegment.ffprobe   = FFPROBE_BIN

# Also add to PATH for any other libs that may shell out
os.environ["PATH"] = os.pathsep.join([os.path.dirname(FFMPEG_BIN), os.environ.get("PATH", "")])

# Sanity checks (will fail fast if paths are wrong)
assert os.path.isfile(FFMPEG_BIN),  f"ffmpeg not found at: {FFMPEG_BIN}"
assert os.path.isfile(FFPROBE_BIN), f"ffprobe not found at: {FFPROBE_BIN}"

# Optional: prove they run
subprocess.run([FFMPEG_BIN,  "-version"],  check=True, stdout=subprocess.DEVNULL)
subprocess.run([FFPROBE_BIN, "-version"],  check=True, stdout=subprocess.DEVNULL)
print("[ffmpeg/ffprobe] OK")


import re, ast
import pandas as pd

# === Allowlist source (the file you created earlier that has Files_list) ===
ALLOWLIST_PATH  = r"<address>" #mod here
ALLOWLIST_SHEET = "Sheet1"     # change if needed
ALLOWLIST_COLS  = ("Files_list", "Files")  # it will try these in order

import os, wave
from pydub import AudioSegment
import azure.cognitiveservices.speech as speechsdk

# --- add near your imports ---
import os, csv, wave
from pydub import AudioSegment

REENCODE_SR = 16000   # Hz
REENCODE_CH = 1       # mono
REENCODE_SW = 2       # 16-bit

def ensure_pcm_wav(src_path: str, dst_path: str) -> str:
    """Return a WAV path that Azure Speech SDK can open. Re-encodes to 16k/mono/16-bit if needed."""
    try:
        if os.path.isfile(dst_path):
            with wave.open(dst_path, "rb") as w:
                if (w.getframerate()==REENCODE_SR and
                    w.getnchannels()==REENCODE_CH and
                    w.getsampwidth()==REENCODE_SW):
                    return dst_path
    except Exception:
        pass

    print(f"src_path {src_path}")    
    
    audio = AudioSegment.from_file(src_path)
    audio = audio.set_frame_rate(REENCODE_SR).set_channels(REENCODE_CH).set_sample_width(REENCODE_SW)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    audio.export(dst_path, format="wav")
    return dst_path


def _parse_files_cell(cell: str):
    """Return list of filenames from either a Python-list-like cell or a free text cell."""
    s = str(cell)
    # try Python list literal first: ['IRCall_...wav', '...']
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple)):
            return [os.path.basename(str(x)) for x in val]
    except Exception:
        pass
    # fallback: regex any IRCall_*.wav in the text
    return re.findall(r"IRCall_[\dA-Za-z\-_() ]+\.wav", s, flags=re.I)

def _parse_label_cell(cell: str):
    """Return list of labels from 'Label' cell which may be a Python-list string."""
    s = str(cell)
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val]
    except Exception:
        pass
    # single label string
    s = s.strip()
    return [s] if s else []

def load_allowlist_and_labels(path: str, sheet_name="Sheet1"):
    """Returns (allowed_filenames_set, filename->label_string)"""
    if path.lower().endswith((".xlsx", ".xls")):
        df_in = pd.read_excel(path, sheet_name=sheet_name)
    else:
        df_in = pd.read_csv(path)

    # choose whichever exists in your file: Files_list or Files
    files_col = "Files_list" if "Files_list" in df_in.columns else ("Files" if "Files" in df_in.columns else None)
    if files_col is None:
        raise KeyError("Neither 'Files_list' nor 'Files' found in allowlist file.")

    # labels column
    label_col = "Label" if "Label" in df_in.columns else None

    allowed = set()
    label_map_sets = {}  # filename(lower) -> set(labels)

    for _, row in df_in.iterrows():
        fns = _parse_files_cell(row[files_col])
        labels = _parse_label_cell(row[label_col]) if label_col else []
        for fn in fns:
            fn_low = fn.lower()
            allowed.add(fn_low)
            if labels:
                label_map_sets.setdefault(fn_low, set()).update(labels)

    # collapse sets to exact string format: ['a', 'b', ...]
    label_map = {
        k: "[" + ", ".join(f"'{lab}'" for lab in sorted(v)) + "]"
        for k, v in label_map_sets.items()
    }
    return allowed, label_map


ALLOWED_FILES, LABEL_BY_FILE = load_allowlist_and_labels(ALLOWLIST_PATH, ALLOWLIST_SHEET)
print(f"[INFO] Loaded allowlist: {len(ALLOWED_FILES)} files; label coverage: {len(LABEL_BY_FILE)} files")


# Optional: show a few
print(list(sorted(ALLOWED_FILES))[:5])


def translate_file_to_english(wav_path: str) -> str:
    tconfig = spt.SpeechTranslationConfig(
        subscription=AZURE_SPEECH_KEY,
        region=AZURE_SERVICE_REGION
    )
    tconfig.speech_recognition_language = "nl-NL"     # source is Dutch
    tconfig.add_target_language("en")                 # target English
    audio_cfg = speechsdk.audio.AudioConfig(filename=wav_path)
    translator = spt.TranslationRecognizer(
        translation_config=tconfig,
        audio_config=audio_cfg
    )
    done = threading.Event()
    en_chunks = []
    def on_recognized(evt: speechsdk.translation.TranslationRecognitionEventArgs):
        if evt.result.reason == speechsdk.ResultReason.TranslatedSpeech:
            en_text = evt.result.translations.get("en", "")
            if en_text:
                en_chunks.append(en_text)
    def on_stopped(_):
        done.set()
    def on_canceled(_):
        done.set()
    translator.recognized.connect(on_recognized)
    translator.session_stopped.connect(on_stopped)
    translator.canceled.connect(on_canceled)
    translator.start_continuous_recognition()         # listen to end of file
    done.wait()
    translator.stop_continuous_recognition()
    return " ".join(en_chunks).strip()

def load_with_ffmpeg(path):
    p = subprocess.Popen([AudioSegment.ffmpeg, "-i", path, "-f", "wav", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return AudioSegment.from_file(p.stdout, format="wav")

def convert(path, outputPath):
    audio=load_with_ffmpeg(path=path)
    audio=audio.set_channels(1)
    audio.export(outputPath, format="wav")
    return outputPath
#ok
sys.path.insert(0, os.path.abspath(r'\\santander.local\dfs25nl\SalesMarketing\Python_Scripts'))


# 🔧 Azure Speech Configuration
AZURE_SPEECH_KEY = "4DDvwnzD8gz4nb3c3i8ol8HPlITwRM7Yt1H1MB94jSCmGjaML5V5JQQJ99BJAC5RqLJXJ3w3AAAYACOG5P6O" #mod here
AZURE_SERVICE_REGION = "westeurope"

import subprocess
ffmpeg_path=r"<address>"

# 📁 Paths
input_folder = r'<address>' #mod here

wav_reformat_folder = r'<address>'
OUTPUT_CSV = r'<address>' #mod here


     
import threading
done = threading.Event()
lines=[]

def conversation_transcriber_recognition_canceled_cb(evt: speechsdk.SessionEventArgs):
    print('Canceled event')

def conversation_transcriber_session_stopped_cb(evt: speechsdk.SessionEventArgs):
    print('SessionStopped event')

def conversation_transcriber_transcribed_cb(evt: speechsdk.SpeechRecognitionEventArgs):
    global lines
    print('\nTRANSCRIBED:')
    if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
        #print('\tText={}'.format(evt.result.text))
        lines.append(evt.result.text)
        #print('\tSpeaker ID={}\n'.format(evt.result.speaker_id))
    elif evt.result.reason == speechsdk.ResultReason.NoMatch:
        print('\tNOMATCH: Speech could not be TRANSCRIBED: {}'.format(evt.result.no_match_details))

def conversation_transcriber_transcribing_cb(evt: speechsdk.SpeechRecognitionEventArgs):
    print('TRANSCRIBING:')
   # print('\tText={}'.format(evt.result.text))
    #print('\tSpeaker ID={}'.format(evt.result.speaker_id))

def conversation_transcriber_session_started_cb(evt: speechsdk.SessionEventArgs):
    print('SessionStarted event')
     
    
# --- replace your function with this ---
def transcribe_audio_files():
    global lines

    speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SERVICE_REGION)
    speech_config.speech_recognition_language = "nl-NL"
    speech_config.set_property(
        property_id=speechsdk.PropertyId.SpeechServiceResponse_DiarizeIntermediateResults,
        value='true'
    )

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        # HEADER — write it ONCE
        writer.writerow(["Filename", "Transcription", "Label"])

        # process only allowed .wav files
        for filename in sorted(os.listdir(input_folder)):
            if not filename.lower().endswith(".wav"):
                continue
            if ALLOWED_FILES and filename.lower() not in ALLOWED_FILES:
                continue

            src_path = os.path.join(input_folder, filename)
            if not os.path.isfile(src_path):
                print(f"❌ Source missing: {src_path}")
                continue

            # ensure Speech-SDK-friendly WAV and use THAT path for recognition
            dst_path    = os.path.join(wav_reformat_folder, filename)
            wav_for_sdk = ensure_pcm_wav(src_path, dst_path)

            try:
                # your existing function – now fed the safe WAV path
                english_text = translate_file_to_english(wav_for_sdk)
            except Exception as e:
                print(f"❌ translate failed for {filename}: {e}")
                english_text = ""

            # get label (may be "") for this file
            label_str = LABEL_BY_FILE.get(filename.lower(), "")

            # one row per file
            writer.writerow([filename, english_text, label_str])
            print(f"✅ {filename} done")

    print(f"📄 Transcription completed. Results saved to {OUTPUT_CSV}")


def main():
    print("🚀 Starting audio processing...")
    transcribe_audio_files()
    print("🎉 All done!")

if __name__ == '__main__':
    main()
