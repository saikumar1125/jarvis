"""
JARVIS — jarvis.py
All core logic: Brain (Groq + Gemini), Voice (listen/speak), Skills, Memory.
"""

# ─────────────────────────────────────────────
#  STANDARD LIBRARY
# ─────────────────────────────────────────────
import os
import re
import json
import math
import uuid
import struct
import platform
import subprocess
import threading
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

# ─────────────────────────────────────────────
#  THIRD-PARTY (install via requirements.txt)
# ─────────────────────────────────────────────
try:
    import pyaudio
    import speech_recognition as sr
    from groq import Groq
    import google.generativeai as genai
    from gtts import gTTS
    from playsound import playsound
except ImportError as e:
    print(f"[JARVIS] Missing dependency: {e}\nRun: pip install -r requirements.txt")
    raise

# ─────────────────────────────────────────────
#  SETTINGS  (edit or use .env / env vars)
# ─────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY      = os.getenv("GEMINI_API_KEY", "")
PORCUPINE_KEY       = os.getenv("PORCUPINE_ACCESS_KEY", "")
WEATHER_API_KEY     = os.getenv("WEATHER_API_KEY", "")

GROQ_MODEL          = "llama3-70b-8192"
GEMINI_MODEL        = "gemini-1.5-pro"
WAKE_WORD           = "hey jarvis"
TTS_LANG            = "en"
MEMORY_MAX          = 50
NOTES_FILE          = Path("notes.json")
MEMORY_FILE         = Path("memory.json")

SYSTEM_PROMPT = (
    "You are JARVIS, a concise, professional AI assistant. "
    "Answer briefly — this is a voice interface. No markdown."
)

OS = platform.system()  # "Windows", "Darwin", "Linux"


# ══════════════════════════════════════════════════════════════════════
#  MEMORY
# ══════════════════════════════════════════════════════════════════════

class Memory:
    def __init__(self):
        self._history: list[dict] = []
        self._load()

    def add(self, role: str, content: str):
        self._history.append({
            "role": role, "content": content,
            "ts": datetime.utcnow().isoformat()
        })
        if len(self._history) > MEMORY_MAX:
            self._history = self._history[-MEMORY_MAX:]
        self._save()

    def get(self) -> list[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self._history]

    def clear(self):
        self._history = []
        self._save()

    def _save(self):
        try:
            MEMORY_FILE.write_text(json.dumps(self._history, indent=2))
        except Exception:
            pass

    def _load(self):
        if MEMORY_FILE.exists():
            try:
                self._history = json.loads(MEMORY_FILE.read_text())
            except Exception:
                self._history = []


# ══════════════════════════════════════════════════════════════════════
#  BRAIN  (Groq ⚡ + Gemini 🧠)
# ══════════════════════════════════════════════════════════════════════

class Brain:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Check your .env or environment.")
        self.groq = Groq(api_key=GROQ_API_KEY)

        self.gemini = None
        if GEMINI_API_KEY:
            genai.configure(api_key=GEMINI_API_KEY)
            self.gemini = genai.GenerativeModel(GEMINI_MODEL)

    def chat(self, user_message: str, history: list[dict]) -> str:
        """Route to Gemini for complex queries, Groq for everything else."""
        if self.gemini and self._needs_gemini(user_message):
            return self._gemini(user_message, history)
        return self._groq(user_message, history)

    def analyze_image(self, image_path: str, prompt: str) -> str:
        if not self.gemini:
            return "Gemini API key required for image analysis."
        import PIL.Image
        img = PIL.Image.open(image_path)
        return self.gemini.generate_content([prompt, img]).text.strip()

    # ── private ──────────────────────────────

    def _groq(self, msg: str, history: list[dict]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += history[-10:]
        messages.append({"role": "user", "content": msg})
        resp = self.groq.chat.completions.create(
            model=GROQ_MODEL, messages=messages,
            temperature=0.7, max_tokens=512
        )
        return resp.choices[0].message.content.strip()

    def _gemini(self, msg: str, history: list[dict]) -> str:
        ctx = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history[-6:])
        prompt = f"{ctx}\nUser: {msg}\nAssistant:"
        return self.gemini.generate_content(prompt).text.strip()

    def _needs_gemini(self, text: str) -> bool:
        deep = ["explain", "analyze", "compare", "summarize", "write a", "generate",
                "create", "why does", "how does", "difference between"]
        return len(text.split()) > 30 or any(k in text.lower() for k in deep)


# ══════════════════════════════════════════════════════════════════════
#  VOICE  —  Listener + Speaker
# ══════════════════════════════════════════════════════════════════════

class Listener:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = 0.8
        self.recognizer.energy_threshold = 300
        self._porcupine = None
        self._pa = None
        self._stream = None
        if PORCUPINE_KEY:
            self._init_porcupine()

    def _init_porcupine(self):
        try:
            import pvporcupine
            self._porcupine = pvporcupine.create(
                access_key=PORCUPINE_KEY, keywords=["jarvis"]
            )
            self._pa = pyaudio.PyAudio()
            self._stream = self._pa.open(
                rate=self._porcupine.sample_rate, channels=1,
                format=pyaudio.paInt16, input=True,
                frames_per_buffer=self._porcupine.frame_length,
            )
        except Exception as e:
            print(f"[Wake-word] Unavailable ({e}) — using Enter-key fallback.")
            self._porcupine = None

    def wait_for_wake_word(self) -> bool:
        if self._porcupine and self._stream:
            while True:
                pcm = self._stream.read(self._porcupine.frame_length, exception_on_overflow=False)
                unpacked = struct.unpack_from("h" * self._porcupine.frame_length, pcm)
                if self._porcupine.process(unpacked) >= 0:
                    print(f"[JARVIS] Wake word detected!")
                    return True
        else:
            input("\n🎙  Press Enter to speak... ")
            return True

    def listen(self, timeout: int = 10, phrase_limit: int = 15) -> str | None:
        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.3)
            try:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_limit)
            except sr.WaitTimeoutError:
                return None
        try:
            return self.recognizer.recognize_google(audio)
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            print(f"[SR Error] {e}")
            return None

    def __del__(self):
        if self._stream:  self._stream.close()
        if self._pa:      self._pa.terminate()
        if self._porcupine: self._porcupine.delete()


class Speaker:
    def say(self, text: str):
        if not text:
            return
        print(f"🔊 JARVIS: {text}")
        try:
            tts = gTTS(text=text, lang=TTS_LANG, slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
                tmp = f.name
            tts.save(tmp)
            playsound(tmp)
            os.unlink(tmp)
        except Exception:
            # Silent fallback — text already printed above
            pass


# ══════════════════════════════════════════════════════════════════════
#  SKILLS
# ══════════════════════════════════════════════════════════════════════

# ── System Control ────────────────────────────

class SystemSkill:
    def handle(self, text: str) -> str | None:
        import pyautogui
        lower = text.lower()

        if "open " in lower:
            app = self._after(lower, "open ")
            return self._open(app)
        if "close " in lower:
            app = self._after(lower, "close ")
            return self._close(app)
        if "volume up" in lower:
            pyautogui.press("volumeup"); return "Volume up."
        if "volume down" in lower:
            pyautogui.press("volumedown"); return "Volume down."
        if "mute" in lower:
            pyautogui.press("volumemute"); return "Muted."
        if "screenshot" in lower:
            path = os.path.expanduser(f"~/Desktop/jarvis_{datetime.now():%Y%m%d_%H%M%S}.png")
            pyautogui.screenshot(path); return f"Screenshot saved to {path}."
        if "shutdown" in lower or "shut down" in lower:
            self._shutdown(); return "Shutting down. Goodbye!"
        if "restart" in lower or "reboot" in lower:
            self._restart(); return "Restarting now."
        if "what time" in lower or " time" in lower:
            return f"It's {datetime.now():%I:%M %p}."
        if "what date" in lower or "today's date" in lower:
            return f"Today is {datetime.now():%A, %B %d, %Y}."
        return None

    def _after(self, text, kw): return text[text.find(kw)+len(kw):].strip()

    def _open(self, app):
        try:
            if OS == "Windows": os.startfile(app)
            elif OS == "Darwin": subprocess.Popen(["open", "-a", app])
            else: subprocess.Popen([app])
            return f"Opening {app}."
        except Exception as e: return f"Couldn't open {app}: {e}"

    def _close(self, app):
        try:
            if OS == "Windows": subprocess.call(["taskkill", "/f", "/im", f"{app}.exe"])
            else: subprocess.call(["pkill", "-f", app])
            return f"Closing {app}."
        except Exception as e: return f"Couldn't close {app}: {e}"

    def _shutdown(self):
        if OS == "Windows": subprocess.call(["shutdown", "/s", "/t", "5"])
        elif OS == "Darwin": subprocess.call(["sudo", "shutdown", "-h", "+1"])
        else: subprocess.call(["sudo", "shutdown", "-h", "now"])

    def _restart(self):
        if OS == "Windows": subprocess.call(["shutdown", "/r", "/t", "5"])
        else: subprocess.call(["sudo", "reboot"])


# ── Web Search + Weather ──────────────────────

class WebSkill:
    def handle(self, text: str) -> str | None:
        lower = text.lower()
        if "weather" in lower:
            city = self._city(lower)
            return self._weather(city)
        if any(k in lower for k in ["search", "who is", "what is", "tell me about", "news"]):
            return self._search(self._clean(text))
        return None

    def _search(self, query: str) -> str:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))
            return results[0].get("body", "No result found.") if results else "Nothing found."
        except Exception as e:
            return f"Search failed: {e}"

    def _weather(self, city: str) -> str:
        if not WEATHER_API_KEY:
            return "Weather API key not set. Add WEATHER_API_KEY to .env."
        try:
            import requests
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
            d = requests.get(url, timeout=5).json()
            if d.get("cod") != 200: return f"Couldn't get weather for {city}."
            desc = d["weather"][0]["description"]
            temp = d["main"]["temp"]
            feels = d["main"]["feels_like"]
            return f"{city}: {desc}, {temp:.1f}°C (feels like {feels:.1f}°C)."
        except Exception as e:
            return f"Weather lookup failed: {e}"

    def _clean(self, text: str) -> str:
        for kw in ["search for", "search", "who is", "what is", "tell me about"]:
            if kw in text.lower():
                return text[text.lower().find(kw)+len(kw):].strip()
        return text.strip()

    def _city(self, text: str) -> str:
        for kw in ["weather in ", "weather for "]:
            if kw in text: return text.split(kw)[-1].strip()
        return "London"


# ── Calculator ────────────────────────────────

class CalcSkill:
    _SAFE = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    _SAFE.update({"abs": abs, "round": round})

    def handle(self, text: str) -> str | None:
        triggers = ["calculate", "compute", "what is", "how much is", "solve"]
        lower = text.lower()
        if not any(t in lower for t in triggers) and not re.search(r"[\d+\-*/]", text):
            return None
        expr = self._extract(lower)
        if not expr: return None
        try:
            expr = expr.replace("squared","**2").replace("cubed","**3").replace("^","**").replace("x","*")
            expr = re.sub(r"[^0-9+\-*/().\s]", "", expr).strip()
            result = eval(expr, {"__builtins__": {}}, self._SAFE)  # noqa: S307
            if isinstance(result, float) and result == int(result): result = int(result)
            return f"The answer is {result}."
        except ZeroDivisionError: return "That's a division by zero."
        except Exception: return None

    def _extract(self, text: str) -> str:
        for kw in ["calculate", "compute", "what is", "how much is", "solve"]:
            text = text.replace(kw, "")
        return text.strip()


# ── Notes ─────────────────────────────────────

class NotesSkill:
    def __init__(self):
        self._notes: list[dict] = []
        self._load()

    def handle(self, text: str) -> str | None:
        lower = text.lower()
        if any(k in lower for k in ["take a note", "note that", "write down"]):
            content = self._after(text, ["take a note", "note that", "write down"])
            return self._add(content)
        if any(k in lower for k in ["list notes", "show notes", "read my notes"]):
            return self._list()
        if "delete note" in lower or "remove note" in lower:
            kw = self._after(text, ["delete note", "remove note"])
            return self._delete(kw)
        if "search notes" in lower or "find note" in lower:
            kw = self._after(text, ["search notes", "find note"])
            return self._search(kw)
        return None

    def _add(self, content: str) -> str:
        note = {"id": str(uuid.uuid4())[:6], "content": content, "ts": datetime.now().isoformat()}
        self._notes.append(note)
        self._save()
        return f"Note saved: '{content}'."

    def _list(self) -> str:
        if not self._notes: return "No notes saved."
        return "Notes:\n" + "\n".join(f"[{n['id']}] {n['content']}" for n in self._notes[-10:])

    def _delete(self, kw: str) -> str:
        before = len(self._notes)
        self._notes = [n for n in self._notes if kw.lower() not in n["content"].lower()]
        self._save()
        return f"Deleted {before - len(self._notes)} note(s)."

    def _search(self, kw: str) -> str:
        matches = [n for n in self._notes if kw.lower() in n["content"].lower()]
        if not matches: return f"No notes found for '{kw}'."
        return "\n".join(f"[{n['id']}] {n['content']}" for n in matches)

    def _after(self, text: str, keywords: list) -> str:
        lower = text.lower()
        for kw in keywords:
            if kw in lower:
                return text[lower.find(kw)+len(kw):].strip(" .:,")
        return text

    def _save(self):
        try: NOTES_FILE.write_text(json.dumps(self._notes, indent=2))
        except Exception: pass

    def _load(self):
        if NOTES_FILE.exists():
            try: self._notes = json.loads(NOTES_FILE.read_text())
            except Exception: self._notes = []


# ── Reminders ─────────────────────────────────

class ReminderSkill:
    def __init__(self, speaker: "Speaker"):
        self.speaker = speaker
        self._reminders: list[dict] = []
        threading.Thread(target=self._tick, daemon=True).start()

    def handle(self, text: str) -> str | None:
        lower = text.lower()
        if "remind me" in lower:
            return self._set(text)
        if "my reminders" in lower or "list reminders" in lower:
            return self._list()
        return None

    def _set(self, text: str) -> str:
        try:
            lower = text.lower()
            minutes = 1
            if "in " in lower:
                parts = lower.split("in ")[-1].split()
                minutes = int(parts[0])
            msg = text
            for kw in ["to ", "about "]:
                if kw in lower:
                    msg = text[text.lower().find(kw)+len(kw):]
                    break
            fire_at = datetime.now() + timedelta(minutes=minutes)
            self._reminders.append({"msg": msg.strip(), "fire_at": fire_at, "fired": False})
            return f"Reminder set: '{msg.strip()}' in {minutes} minute(s)."
        except Exception:
            return "Try: 'Remind me in 5 minutes to call John'."

    def _list(self) -> str:
        pending = [r for r in self._reminders if not r["fired"]]
        if not pending: return "No pending reminders."
        return "Reminders:\n" + "\n".join(
            f"• {r['msg']} at {r['fire_at']:%H:%M}" for r in pending
        )

    def _tick(self):
        while True:
            for r in self._reminders:
                if not r["fired"] and datetime.now() >= r["fire_at"]:
                    r["fired"] = True
                    print(f"\n🔔 Reminder: {r['msg']}")
                    self.speaker.say(f"Reminder: {r['msg']}")
            time.sleep(15)


# ══════════════════════════════════════════════════════════════════════
#  ASSISTANT  — ties everything together
# ══════════════════════════════════════════════════════════════════════

class Assistant:
    def __init__(self):
        print("Initialising JARVIS...")
        self.memory   = Memory()
        self.brain    = Brain()
        self.listener = Listener()
        self.speaker  = Speaker()

        self.skills = [
            SystemSkill(),
            WebSkill(),
            CalcSkill(),
            NotesSkill(),
            ReminderSkill(self.speaker),
        ]
        print("✓ JARVIS online. Say 'Hey JARVIS' or press Enter to speak.\n")

    def start(self):
        while True:
            if self.listener.wait_for_wake_word():
                self.speaker.say("Yes?")
                self._handle()

    def _handle(self):
        text = self.listener.listen()
        if not text:
            self.speaker.say("I didn't catch that.")
            return

        print(f"\n👤 You: {text}")
        self.memory.add("user", text)

        # Try each skill first
        response = None
        for skill in self.skills:
            response = skill.handle(text)
            if response:
                break

        # Fall back to LLM
        if not response:
            response = self.brain.chat(text, self.memory.get())

        self.memory.add("assistant", response)
        self.speaker.say(response)
