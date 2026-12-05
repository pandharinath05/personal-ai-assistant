#!/usr/bin/env python3
"""
Personal AI Desktop Assistant - Phase 3.2 (Offline-Aware)
Local -> Knowledge -> Cloud fallback. Cloud uses general knowledge.
Offline = strict local mode, no cloud attempts.
"""
import subprocess
import sounddevice as sd
import numpy as np
import wavio
import requests
import pyttsx3
import tempfile
import os
import sys
import json
import time
import socket
from datetime import datetime
from vosk import Model, KaldiRecognizer
from memory import MemoryEngine
import winsound
from router import QueryRouter
from cloud_agent import ask_groq
from usage_tracker import UsageTracker

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
RECORD_SECONDS = 8
SAMPLE_RATE = 16000
VOSK_MODEL_PATH = "vosk-model-en-us-0.22"

# ═══════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════
last_ai_response = ""
quiet_mode = False
force_cloud = False
force_local = False
current_voice = "female"

# Cache internet check result (refresh every 30 sec)
_last_internet_check = {"time": 0, "status": False}

# ═══════════════════════════════════════════════════════════════
# INITIALIZATION
# ═══════════════════════════════════════════════════════════════
print("🔧 Initializing Personal AI Phase 3.2...")

memory = MemoryEngine()

print(f"🧠 Loading Vosk from '{VOSK_MODEL_PATH}'...")
if not os.path.exists(VOSK_MODEL_PATH):
    print(f"❌ Model folder not found: {VOSK_MODEL_PATH}")
    sys.exit(1)

vosk_model = Model(VOSK_MODEL_PATH)
print("✅ Ready!\n")

# ═══════════════════════════════════════════════════════════════
# INTERNET CHECK
# ═══════════════════════════════════════════════════════════════

def check_internet(host="8.8.8.8", port=53, timeout=2):
    """Fast internet check. Returns True if online, False if offline.
    Caches result for 30 seconds so offline queries don't delay every time."""
    global _last_internet_check
    now = time.time()
    if now - _last_internet_check["time"] < 30:
        return _last_internet_check["status"]
    
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        _last_internet_check = {"time": now, "status": True}
        return True
    except Exception:
        _last_internet_check = {"time": now, "status": False}
        return False


# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT BUILDERS
# ═══════════════════════════════════════════════════════════════

def build_local_prompt(user_query: str) -> str:
    """Strict prompt for local AI — ONLY uses profile and files."""
    now = datetime.now()
    time_str = now.strftime("%I:%M %p")
    date_str = now.strftime("%A, %B %d, %Y")

    base = f"""You are a helpful personal AI assistant running locally on the user's desktop.
The current time is {time_str}. Today is {date_str}.

CRITICAL RULES:
1. ONLY answer using information from the USER PROFILE and KNOWLEDGE FILES below.
2. If the answer is NOT in the provided data, say exactly: "I don't have that information in my knowledge base."
3. NEVER invent facts about the user.
4. NEVER say "you mentioned earlier" unless it's in the conversation history.
5. Keep responses to 2-4 sentences max."""

    profile_info = memory.get_profile_prompt()
    if profile_info:
        base += f"\n\n=== USER PROFILE ===\n{profile_info}"

    knowledge = memory.search_knowledge(user_query)
    if knowledge:
        base += "\n\n=== KNOWLEDGE FILES ==="
        for snippet in knowledge:
            base += f"\n{snippet}"

    recent = memory.get_recent_context(limit=2)
    if recent:
        base += "\n\n=== RECENT CONVERSATION ==="
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            base += f"\n{role}: {msg['content']}"

    base += f"\n\nUser: {user_query}\nAssistant:"
    return base


def build_cloud_prompt(user_query: str) -> str:
    """General prompt for cloud AI — uses its own knowledge + user context."""
    now = datetime.now()
    time_str = now.strftime("%I:%M %p")
    date_str = now.strftime("%A, %B %d, %Y")

    base = f"""You are a helpful, knowledgeable AI assistant.
The current time is {time_str}. Today is {date_str}.

Use your general knowledge to answer the user's question.
Be concise (2-4 sentences). Be direct and helpful."""

    # Still include profile so cloud knows user's name/preferences
    profile_info = memory.get_profile_prompt()
    if profile_info:
        base += f"\n\n=== USER PROFILE ===\n{profile_info}"

    # Include recent conversation for context
    recent = memory.get_recent_context(limit=2)
    if recent:
        base += "\n\n=== RECENT CONVERSATION ==="
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            base += f"\n{role}: {msg['content']}"

    base += f"\n\nUser: {user_query}\nAssistant:"
    return base


def is_local_failure(response: str) -> bool:
    """Check if local AI failed to answer."""
    fail_phrases = [
        "don't have that information",
        "i don't have",
        "i do not have",
        "not in my knowledge",
        "i don't know",
        "i do not know",
        "no information about",
    ]
    r = response.lower()
    return any(p in r for p in fail_phrases)


# ═══════════════════════════════════════════════════════════════
# APP OPENER
# ═══════════════════════════════════════════════════════════════

def open_application(app_name: str) -> str:
    """Open common Windows applications."""
    app_map = {
        "spotify": "spotify",
        "chrome": "chrome",
        "brave": "brave",
        "notepad": "notepad",
        "calculator": "calc",
        "file explorer": "explorer",
        "vscode": "code",
        "settings": "ms-settings:",
        "task manager": "taskmgr",
        "paint": "mspaint",
        "terminal": "wt",
        "cmd": "cmd",
    }

    cmd = app_map.get(app_name.lower().strip())
    if cmd:
        try:
            subprocess.Popen(f"start {cmd}", shell=True)
            return f"Opening {app_name}."
        except Exception as e:
            return f"Couldn't open {app_name}: {str(e)}"
    return f"I don't know how to open {app_name}. I can open: {', '.join(app_map.keys())}"


# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════

def log_exchange(user_query: str, ai_response: str):
    today = datetime.now().strftime("%Y-%m-%d")
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/chat_log_{today}.txt"
    time_str = datetime.now().strftime("%I:%M %p")

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{time_str}] You: {user_query}\n")
        f.write(f"[{time_str}] AI:  {ai_response}\n")
        f.write("-" * 50 + "\n")


def show_log_file():
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = f"logs/chat_log_{today}.txt"
    if os.path.exists(log_file):
        return f"Today's conversation log: {os.path.abspath(log_file)}"
    return "No conversation log found for today."


# ═══════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def record_audio(duration=RECORD_SECONDS, sample_rate=SAMPLE_RATE):
    print(f"🎤 Listening... ({duration}s)")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype=np.int16)
    sd.wait()
    temp_file = tempfile.mktemp(suffix=".wav")
    wavio.write(temp_file, audio, sample_rate, sampwidth=2)
    return temp_file


def transcribe(audio_path):
    print("📝 Transcribing...")
    import wave
    wf = wave.open(audio_path, "rb")
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() not in (8000, 16000, 32000, 48000):
        print("⚠️  Audio format not compatible.")
        wf.close()
        os.remove(audio_path)
        return ""
    rec = KaldiRecognizer(vosk_model, wf.getframerate())
    rec.SetWords(True)
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        rec.AcceptWaveform(data)
    wf.close()
    os.remove(audio_path)
    result = json.loads(rec.FinalResult())
    text = result.get("text", "").strip()
    # Strip trailing "the" which Vosk hallucinates at end of sentences
    if text.lower().endswith(" the"):
        text = text[:-4].strip()
    
    if not text:
        partial = json.loads(rec.PartialResult())
    if text:
        print(f'👤 You: "{text}"')
    else:
        print("⚠️  No speech detected")
    return text


def query_ollama(prompt: str) -> str:
    print("🤖 AI is thinking...")
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 500}
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()["response"].strip()
    except requests.exceptions.Timeout:
        return "⚠️ The AI took too long to respond. Please try a simpler question."
    except requests.exceptions.ConnectionError:
        return "⚠️ Ollama is not running. Start it with: ollama serve"
    except Exception as e:
        return f"⚠️ Error: {str(e)}"


# ═══════════════════════════════════════════════════════════════
# TTS: Piper with dynamic voice switching
# ═══════════════════════════════════════════════════════════════

PIPER_EXE = r"piper_windows_amd64\piper\piper.exe"

def speak(text):
    """Convert text to speech using Piper."""
    clean_text = text.replace("*", "").replace("#", "").replace("`", "")
    
    # STRIP EMOJIS — Piper/Windows can't handle them
    import re
    clean_text = re.sub(r'[^\x00-\x7F]+', '', clean_text)

    print("🤖 AI:")
    words = clean_text.split()
    line = "    "
    for word in words:
        if len(line) + len(word) + 1 > 74:
            print(line)
            line = "    " + word
        else:
            line += " " + word if line != "    " else word
    if line.strip():
        print(line)

    if quiet_mode:
        print("   🔇 [Quiet mode: text only]")
        return

    # Pick voice model dynamically
    voice_model = "en_US-ryan-medium.onnx" if current_voice == "male" else "en_US-lessac-medium.onnx"

    wav_file = None
    try:
        print("   🔊 Generating voice with Piper...")
        wav_file = tempfile.mktemp(suffix=".wav")

        result = subprocess.run(
            [PIPER_EXE, "--model", voice_model, "--output_file", wav_file],
            input=clean_text,
            text=True,
            capture_output=True,
            timeout=30
        )

        if result.returncode != 0:
            print(f"   ⚠️ Piper error: {result.stderr[:200]}")
            raise Exception("Piper failed")

        if not os.path.exists(wav_file) or os.path.getsize(wav_file) < 1000:
            print("   ⚠️ Piper generated empty file")
            raise Exception("Empty WAV")

        print("   🔊 Playing voice...")
        winsound.PlaySound(wav_file, winsound.SND_FILENAME)
        print("   ✅ Done")

    except Exception as e:
        print(f"   ⚠️ Piper failed: {e}")
        print("   🔊 Falling back to robot voice...")
        try:
            tts = pyttsx3.init()
            tts.setProperty('rate', 160)
            tts.say(clean_text)
            tts.runAndWait()
        except:
            pass
    finally:
        if wav_file and os.path.exists(wav_file):
            try:
                os.remove(wav_file)
            except:
                pass


# ═══════════════════════════════════════════════════════════════
# SPECIAL COMMANDS (Fuzzy matching for Vosk errors)
# ═══════════════════════════════════════════════════════════════

def handle_special_commands(query: str):
    global quiet_mode, last_ai_response, force_cloud, force_local, current_voice
    q = query.lower().strip()

    # ── Voice Mode Switching (Fuzzy) ──
    male_triggers = ["change voice to male", "change voice to man", "use male voice", 
                     "use man voice", "switch to male", "switch to man", "boy voice",
                     "gentleman voice", "male voice"]
    if any(t in q for t in male_triggers):
        current_voice = "male"
        return "Voice changed to male."

    female_triggers = ["change voice to female", "change voice to woman", "use female voice",
                       "use woman voice", "switch to female", "switch to woman", "girl voice",
                       "lady voice", "female voice"]
    if any(t in q for t in female_triggers):
        current_voice = "female"
        return "Voice changed to female."

    # ── Brain Mode Switching ──
    if any(t in q for t in ["use cloud", "switch to cloud", "go online", "online mode"]):
        force_cloud = True
        force_local = False
        return "Cloud mode enabled. I'll use the online brain for your next question."

    if any(t in q for t in ["use local", "switch to local", "go offline", "offline mode"]):
        force_local = True
        force_cloud = False
        return "Local mode enabled. I'll use the offline brain for your next question."

    if any(t in q for t in ["auto mode", "normal mode", "default mode"]):
        force_cloud = False
        force_local = False
        return "Auto mode restored. I'll decide local or cloud based on your question."

    # ── Repeat ──
    if any(t in q for t in ["repeat that", "say that again", "what did you say", "come again", "say again", "pardon"]):
        if last_ai_response:
            return f"[REPEATING] {last_ai_response}"
        return "I don't have anything to repeat yet."

    # ── Quiet Mode ──
    if any(t in q for t in ["quiet mode", "mute", "stop talking", "be quiet", "text only", "silent mode"]):
        quiet_mode = not quiet_mode
        status = "ON" if quiet_mode else "OFF"
        return f"Quiet mode is now {status}. I will {'only show text' if quiet_mode else 'speak aloud'} from now on."

    # ── Time / Date ──
    if any(t in q for t in ["what time is it", "current time", "what's the time", "tell me the time"]):
        now = datetime.now()
        return f"The current time is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')}."

    if any(t in q for t in ["what day is it", "what's today", "today's date", "current date"]):
        now = datetime.now()
        return f"Today is {now.strftime('%A, %B %d, %Y')}."

    # ── Log ──
    if any(t in q for t in ["show log", "conversation log", "where is my chat saved", "chat log"]):
        return show_log_file()

    # ── Memory ──
    if "my name is" in q:
        name = q.split("my name is")[-1].strip().title()
        memory.update_profile("name", name)
        return f"Got it. I'll remember your name is {name}."

    if q.startswith("remember that") or q.startswith("remember"):
        fact = query.strip()
        memory.update_profile("facts", fact)
        return "I've noted that down."

    if q.startswith("what did i ask about") or q.startswith("do you remember"):
        keyword = q.replace("what did i ask about", "").replace("do you remember", "").strip()
        results = memory.search_memory(keyword)
        if results:
            return f"Yes, you mentioned: {results[0]['content'][:100]}..."
        return "I don't have anything about that in my memory."

    if "what files do you know" in q or "list knowledge" in q:
        files = memory.list_knowledge()
        if files:
            return f"I have access to: {', '.join(files)}"
        return "I don't have any files in my knowledge folder yet."

    # ── Open Apps ──
    if q.startswith("open "):
        app = q.replace("open ", "").strip()
        return open_application(app)

    return None


def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL_NAME not in models and not any(MODEL_NAME in m for m in models):
            print(f"⚠️  Model '{MODEL_NAME}' not found.")
            return False
        return True
    except:
        print("⚠️  Ollama is not running!")
        return False


# ═══════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════

def main():
    global force_cloud, force_local, last_ai_response

    print("=" * 60)
    print("🧠  PERSONAL AI - PHASE 3.2 (OFFLINE-AWARE)")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"STT:   Vosk (offline)")
    print(f"TTS:   Piper (dynamic voice)")
    print(f"Memory: SQLite + Smart File RAG")
    print(f"Log:    Auto-saved to logs/chat_log_YYYY-MM-DD.txt")
    print("-" * 60)
    print("Input Controls:")
    print("  T  →  Type a question")
    print("  V  →  Start voice query")
    print("  Q  →  Quit")
    print("-" * 60)
    print("New Commands:")
    print('  "What time is it?"       →  Tells real current time')
    print('  "Repeat that"            →  Repeats last response')
    print('  "Quiet mode"             →  Toggle voice on/off')
    print('  "Show log"               →  Where chats are saved')
    print('  "Open Spotify"           →  Opens applications')
    print('  "Use cloud" / "Use local" →  Manual brain switch')
    print('  "Change voice to male"   →  Switch voice')
    print("-" * 60)
    print("Memory Commands:")
    print('  "My name is John"        →  Remembers your name')
    print('  "Remember that I..."     →  Stores a fact')
    print('  "What did I ask about X" →  Searches memory')
    print("=" * 60 + "\n")

    router = QueryRouter()
    tracker = UsageTracker()

    if not check_ollama():
        sys.exit(1)

    print("✅ All systems ready!\n")
    stats = tracker.today_summary()
    print(f"   📊 Today: {stats['local']} local, {stats['cloud']} cloud queries\n")

    try:
        while True:
            print("\n" + "-" * 60)
            print("⌨️  Text: T")
            print("🎤 Voice: V")
            print("❌ Quit: Q")

            choice = input("Choose [T/V/Q]: ").strip().lower()

            if choice == "q":
                print("👋 Goodbye!")
                break

            elif choice == "t":
                query = input("\n⌨️  You: ").strip()

            elif choice == "v":
                audio_file = record_audio()
                query = transcribe(audio_file)

            else:
                print("⚠️ Please enter T, V, or Q.")
                continue

            if not query:
                print("⚠️ No question entered.")
                continue

            special_response = handle_special_commands(query)

            if special_response:
                print(f"🧠 Command: {special_response}")
                speak(special_response)
                memory.save_exchange(query, special_response)
                log_exchange(query, special_response)
            else:
                # ═══════════════════════════════════════════════════════
                # INTERNET-AWARE ROUTING
                # ═══════════════════════════════════════════════════════
                has_internet = check_internet()

                if not has_internet:
                    # OFFLINE: Skip router, force local, use FULL Llama knowledge
                    print("   📴 Offline mode — using local brain (full knowledge)")
                    # Use general model knowledge during offline inference
                    offline_prompt = build_cloud_prompt(query)
                    response = query_ollama(offline_prompt)
                    tracker.log("local", query)
                else:
                    # ONLINE: Use smart router as normal
                    route = router.route(query)

                    # Manual override
                    if force_cloud:
                        route = {"target": "cloud", "agent": "groq", "reason": "manual cloud override"}
                        force_cloud = False
                    elif force_local:
                        route = {"target": "local", "agent": "ollama", "reason": "manual local override"}
                        force_local = False

                    print(f"   {'🏠' if route['target'] == 'local' else '☁️'}  {route['reason']}")

                    if route["target"] == "cloud":
                        # Cloud gets general knowledge prompt
                        cloud_prompt = build_cloud_prompt(query)
                        response = ask_groq(cloud_prompt)
                        tracker.log("cloud", query)
                    else:
                        # Local gets strict prompt (profile/files only)
                        local_prompt = build_local_prompt(query)
                        response = query_ollama(local_prompt)
                        tracker.log("local", query)

                        # FALLBACK: if local doesn't know, try cloud (only when online)
                        if is_local_failure(response):
                            print("   🔄 Local didn't know. Trying cloud brain...")
                            cloud_prompt = build_cloud_prompt(query)
                            response = ask_groq(cloud_prompt)
                            tracker.log("cloud", query)
                            print("   ☁️  Cloud answered instead.")

                last_ai_response = response
                speak(response)
                memory.save_exchange(query, response)
                log_exchange(query, response)

            print("-" * 60)

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()