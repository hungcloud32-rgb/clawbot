#!/usr/bin/env python3
"""
ClawBot v5.0 — Self-Learning Telegram Sales AI
================================================
- Per-user conversation state machine (new → interested → closing → done)
- Persistent memory: conversations, learned rules, user sessions
- Dynamic rule hot-reload without restart
- Background AI feedback loop for continuous improvement
- State-aware OpenAI prompting with conversation history
- Auto-restart on crash, permanent lifecycle

Runs on VPS only. Config from /opt/clawbot/config.json.
Memory in /opt/clawbot/memory/.
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
import traceback
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# =============================================================================
#  LOGGING
# =============================================================================

LOG_FILE = Path(__file__).parent / "clawbot.log"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_FILE), encoding="utf-8"),
    ],
)
log = logging.getLogger("clawbot")


# =============================================================================
#  PATHS + CONSTANTS
# =============================================================================

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.json"
MEMORY_DIR = BASE_DIR / "memory"
SESSION_NAME = str(BASE_DIR / "clawbot_session")

CONVERSATIONS_FILE = MEMORY_DIR / "conversations.json"
LEARNED_RULES_FILE = MEMORY_DIR / "learned_rules.json"
USER_SESSIONS_FILE = MEMORY_DIR / "user_sessions.json"
FEEDBACK_LOG_FILE = MEMORY_DIR / "feedback_log.json"

RESTART_DELAY = 5
MAX_RAPID_FAILURES = 50
MAX_HISTORY_PER_USER = 20
MAX_CONVERSATIONS_FILE = 2000
SAVE_INTERVAL_SEC = 60
FEEDBACK_INTERVAL_SEC = 300
RULES_RELOAD_SEC = 30


# =============================================================================
#  CONVERSATION STATES
# =============================================================================

class State:
    NEW = "new"
    ASKING = "asking"
    INTERESTED = "interested"
    CLOSING = "closing"
    PAYMENT_SENT = "payment_sent"
    WAITING_PAYMENT = "waiting_payment"
    COMPLETED = "completed"
    SUPPORT = "support_redirected"

    ALL = {NEW, ASKING, INTERESTED, CLOSING, PAYMENT_SENT,
           WAITING_PAYMENT, COMPLETED, SUPPORT}

    # Vietnamese + English intent keywords
    INTEREST_KW = [
        "mua", "lấy", "chốt", "triển", "đăng ký", "order", "buy",
        "purchase", "want", "need", "lấy gói", "chọn gói", "đặt",
        "quan tâm", "interested", "sign up",
    ]
    PAYMENT_KW = [
        "chuyển", "thanh toán", "trả", "payment", "paid", "transferred",
        "đã chuyển", "bank", "momo", "zalopay", "chuyển khoản",
        "gửi tiền", "đã trả",
    ]
    SUPPORT_KW = [
        "lỗi", "hỏng", "error", "bug", "không hoạt động", "broken",
        "problem", "issue", "sự cố", "hỗ trợ kỹ thuật", "technical",
    ]
    CLOSING_KW = [
        "giá", "bao nhiêu", "price", "cost", "how much", "báo giá",
        "quote", "deal", "giảm giá", "khuyến mãi", "discount",
    ]
    GREETING_KW = [
        "hello", "hi", "hey", "alo", "xin chào", "chào",
        "good morning", "good evening",
    ]
    THANKS_KW = [
        "thanks", "thank", "cảm ơn", "cám ơn", "tks", "ty", "ok cảm ơn",
    ]
    BYE_KW = [
        "bye", "goodbye", "tạm biệt", "see you", "hẹn gặp",
    ]


# =============================================================================
#  CONFIG LOADER
# =============================================================================

def load_config() -> dict:
    if not CONFIG_PATH.exists():
        log.critical("FATAL: config.json not found at %s", CONFIG_PATH)
        sys.exit(1)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        log.critical("FATAL: config.json invalid JSON: %s", exc)
        sys.exit(1)


class Config:
    def __init__(self, raw: dict):
        tg = raw.get("telegram", raw)
        self.api_id = int(str(tg.get("api_id", tg.get("telegram_api_id", "0"))).strip())
        self.api_hash = str(tg.get("api_hash", tg.get("telegram_api_hash", ""))).strip()
        if self.api_id <= 0 or len(self.api_hash) < 5:
            log.critical("FATAL: Missing telegram credentials")
            sys.exit(1)

        oai = raw.get("openai", raw)
        self.openai_key = str(oai.get("api_key", oai.get("openai_api_key", ""))).strip()
        self.openai_model = str(oai.get("model", "gpt-4o")).strip() or "gpt-4o"
        self.system_prompt = str(oai.get("system_prompt", "You are a helpful assistant.")).strip()
        self.conversation_rules = oai.get("conversation_rules", [])
        self.reply_strategy = oai.get("reply_strategy", {})

        bot = raw.get("bot", {})
        self.auto_reply = bot.get("auto_reply", True)
        self.max_retries = int(bot.get("max_retries", 3))
        self.fallback_reply = self.reply_strategy.get(
            "fallback_reply", "Xin lỗi, em chưa xử lý được. Anh/chị thử lại nhé!")
        self.max_reply_tokens = int(self.reply_strategy.get("max_reply_length", 1024))
        self.escalation_trigger = self.reply_strategy.get("escalation_trigger", "").lower()
        self.greeting_template = self.reply_strategy.get(
            "greeting_template", "Xin chào! Em có thể giúp gì cho anh/chị?")
        log.info("Config OK: api_id=%s model=%s rules=%d",
                 self.api_id, self.openai_model, len(self.conversation_rules))


# =============================================================================
#  MEMORY MANAGER — sessions, conversations, dynamic rules
# =============================================================================

class MemoryManager:
    """Thread-safe persistent memory for all runtime learning."""

    def __init__(self):
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.sessions: dict[int, dict] = {}
        self.histories: dict[int, list[dict]] = defaultdict(list)
        self.learned_rules: list[str] = []
        self._feedback_queue: list[dict] = []
        self._rules_mtime: float = 0
        self._load_sessions()
        self._load_rules()
        log.info("MemoryManager: %d sessions, %d learned rules",
                 len(self.sessions), len(self.learned_rules))

    # ── User Sessions ────────────────────────────────────────────────

    def _new_session(self) -> dict:
        return {
            "state": State.NEW, "last_intent": "",
            "last_reply_time": "", "first_seen": datetime.now().isoformat(),
            "msg_count": 0, "name": "",
        }

    def get_session(self, uid: int) -> dict:
        with self._lock:
            if uid not in self.sessions:
                self.sessions[uid] = self._new_session()
            return dict(self.sessions[uid])

    def update_session(self, uid: int, **kwargs):
        with self._lock:
            if uid not in self.sessions:
                self.sessions[uid] = self._new_session()
            self.sessions[uid].update(kwargs)

    def _load_sessions(self):
        if USER_SESSIONS_FILE.exists():
            try:
                with open(USER_SESSIONS_FILE, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.sessions = {int(k): v for k, v in raw.items()}
                log.info("Loaded %d user sessions", len(self.sessions))
            except Exception as e:
                log.warning("Session load failed: %s", e)

    def save_sessions(self):
        with self._lock:
            try:
                data = {str(k): v for k, v in self.sessions.items()}
                with open(USER_SESSIONS_FILE, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                log.error("Session save error: %s", e)

    # ── Per-user History (in-memory ring buffer) ─────────────────────

    def add_turn(self, uid: int, user_msg: str, bot_reply: str,
                 state: str, intent: str = ""):
        entry = {
            "user": user_msg[:500], "bot": bot_reply[:500],
            "state": state, "intent": intent,
            "ts": datetime.now().isoformat(),
        }
        with self._lock:
            h = self.histories[uid]
            h.append(entry)
            if len(h) > MAX_HISTORY_PER_USER:
                self.histories[uid] = h[-MAX_HISTORY_PER_USER:]

    def get_history(self, uid: int, limit: int = 10) -> list[dict]:
        with self._lock:
            return list(self.histories.get(uid, []))[-limit:]

    # ── Conversation Log (disk-persisted) ────────────────────────────

    def log_conversation(self, uid: int, name: str, user_msg: str,
                         bot_reply: str, state: str):
        entry = {
            "uid": uid, "name": name, "user": user_msg[:500],
            "bot": bot_reply[:500], "state": state,
            "ts": datetime.now().isoformat(),
        }
        try:
            with self._lock:
                data = []
                if CONVERSATIONS_FILE.exists():
                    try:
                        with open(CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
                            data = json.load(f)
                    except Exception:
                        data = []
                data.append(entry)
                if len(data) > MAX_CONVERSATIONS_FILE:
                    data = data[-MAX_CONVERSATIONS_FILE:]
                with open(CONVERSATIONS_FILE, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            log.error("Conv log error: %s", e)

    # ── Dynamic Learned Rules (hot-reload) ───────────────────────────

    def _load_rules(self):
        if LEARNED_RULES_FILE.exists():
            try:
                with open(LEARNED_RULES_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.learned_rules = [str(r) for r in data if r]
                elif isinstance(data, dict):
                    self.learned_rules = [str(r) for r in data.get("rules", []) if r]
                self._rules_mtime = LEARNED_RULES_FILE.stat().st_mtime
                log.info("Loaded %d learned rules", len(self.learned_rules))
            except Exception as e:
                log.warning("Rules load failed: %s", e)

    def check_reload_rules(self):
        """Hot-reload if file changed on disk (e.g. GUI pushed new rules)."""
        try:
            if not LEARNED_RULES_FILE.exists():
                return
            mtime = LEARNED_RULES_FILE.stat().st_mtime
            if mtime > self._rules_mtime:
                self._load_rules()
                log.info("Rules hot-reloaded: %d rules", len(self.learned_rules))
        except Exception:
            pass

    def append_rule(self, rule: str):
        with self._lock:
            if rule and rule not in self.learned_rules:
                self.learned_rules.append(rule)
                self._save_rules()

    def _save_rules(self):
        try:
            with open(LEARNED_RULES_FILE, "w", encoding="utf-8") as f:
                json.dump({"rules": self.learned_rules,
                           "updated": datetime.now().isoformat()},
                          f, indent=2, ensure_ascii=False)
        except Exception as e:
            log.error("Rules save error: %s", e)

    # ── Feedback Queue ───────────────────────────────────────────────

    def queue_feedback(self, uid: int, user_msg: str, bot_reply: str,
                       state: str, reason: str = ""):
        self._feedback_queue.append({
            "uid": uid, "user": user_msg[:300], "bot": bot_reply[:300],
            "state": state, "reason": reason,
            "ts": datetime.now().isoformat(),
        })
        if len(self._feedback_queue) > 100:
            self._feedback_queue = self._feedback_queue[-80:]

    def drain_feedback(self, limit: int = 10) -> list[dict]:
        items = self._feedback_queue[:limit]
        self._feedback_queue = self._feedback_queue[limit:]
        return items


# =============================================================================
#  STATE ENGINE — intent detection + state transitions
# =============================================================================

class StateEngine:

    @staticmethod
    def detect_intent(text: str) -> str:
        lower = text.lower().strip()
        if any(kw in lower for kw in State.PAYMENT_KW):
            return "payment"
        if any(kw in lower for kw in State.INTEREST_KW):
            return "purchase_interest"
        if any(kw in lower for kw in State.CLOSING_KW):
            return "asking_price"
        if any(kw in lower for kw in State.SUPPORT_KW):
            return "support"
        if any(kw in lower for kw in State.BYE_KW):
            return "farewell"
        if any(kw in lower for kw in State.THANKS_KW):
            return "thanks"
        if any(kw in lower for kw in State.GREETING_KW):
            return "greeting"
        return "general"

    @staticmethod
    def transition(current: str, intent: str) -> str:
        if intent == "payment":
            return State.PAYMENT_SENT
        if intent == "support":
            return State.SUPPORT

        T = {
            State.NEW: {
                "greeting": State.NEW,
                "purchase_interest": State.INTERESTED,
                "asking_price": State.INTERESTED,
                "_default": State.ASKING,
            },
            State.ASKING: {
                "purchase_interest": State.INTERESTED,
                "asking_price": State.CLOSING,
                "_default": State.ASKING,
            },
            State.INTERESTED: {
                "asking_price": State.CLOSING,
                "_default": State.INTERESTED,
            },
            State.CLOSING: {
                "purchase_interest": State.CLOSING,
                "_default": State.CLOSING,
            },
            State.PAYMENT_SENT: {
                "_default": State.WAITING_PAYMENT,
            },
            State.WAITING_PAYMENT: {
                "thanks": State.COMPLETED,
                "farewell": State.COMPLETED,
                "_default": State.WAITING_PAYMENT,
            },
            State.COMPLETED: {
                "purchase_interest": State.INTERESTED,
                "asking_price": State.INTERESTED,
                "_default": State.COMPLETED,
            },
            State.SUPPORT: {
                "purchase_interest": State.INTERESTED,
                "asking_price": State.INTERESTED,
                "thanks": State.COMPLETED,
                "farewell": State.COMPLETED,
                "_default": State.SUPPORT,
            },
        }

        state_map = T.get(current, {"_default": current})
        return state_map.get(intent, state_map.get("_default", current))

    @staticmethod
    def state_instruction(state: str) -> str:
        return {
            State.NEW: (
                "NEW user. Greet warmly. Ask how you can help. "
                "Introduce products/services briefly. Be friendly and concise."
            ),
            State.ASKING: (
                "User is ASKING questions. Answer clearly. "
                "Guide them toward matching products. Don't repeat yourself."
            ),
            State.INTERESTED: (
                "User is INTERESTED in buying. DO NOT ask basic questions again. "
                "Present specific options, pricing, how to order. "
                "Push toward closing. They already showed intent — respect that."
            ),
            State.CLOSING: (
                "User is asking about PRICE/DEALS. Provide exact pricing. "
                "Give payment instructions. Create urgency. Be decisive."
            ),
            State.PAYMENT_SENT: (
                "User says they paid. Thank warmly. Confirm you'll verify. "
                "Ask for transaction details if needed."
            ),
            State.WAITING_PAYMENT: (
                "Waiting for payment. Be patient. "
                "Provide payment details again if asked. Don't pressure."
            ),
            State.COMPLETED: (
                "Transaction done. Thank the user. "
                "Offer after-sales support. Invite them back."
            ),
            State.SUPPORT: (
                "User needs SUPPORT. Be empathetic and solution-focused. "
                "Gather issue details. Provide step-by-step help."
            ),
        }.get(state, "Respond helpfully and naturally.")


# =============================================================================
#  OPENAI — STATE-AWARE REPLY GENERATION
# =============================================================================

_ai_client = None


def _get_ai(key: str):
    global _ai_client
    if _ai_client is not None:
        return _ai_client
    if not key:
        return None
    try:
        from openai import OpenAI
        _ai_client = OpenAI(api_key=key)
        log.info("OpenAI client ready")
        return _ai_client
    except Exception as e:
        log.error("OpenAI init failed: %s", e)
        return None


def _build_system(cfg: Config, mem: MemoryManager,
                  session: dict, state: str) -> str:
    parts = [cfg.system_prompt]

    # State instruction
    parts.append(f"\n\n=== CONVERSATION STATE: {state.upper()} ===")
    parts.append(StateEngine.state_instruction(state))

    # Trained rules
    if cfg.conversation_rules:
        parts.append("\n=== TRAINED RULES ===")
        for r in cfg.conversation_rules:
            parts.append(f"- {r}")

    # Learned rules (live experience)
    if mem.learned_rules:
        parts.append("\n=== LEARNED RULES (from live chats) ===")
        for r in mem.learned_rules[-20:]:
            parts.append(f"- {r}")

    # User context
    mc = session.get("msg_count", 0)
    li = session.get("last_intent", "")
    if mc > 0:
        parts.append(f"\n=== USER CONTEXT ===")
        parts.append(f"Messages so far: {mc}")
        if li:
            parts.append(f"Last intent: {li}")
        parts.append(f"Name: {session.get('name', 'Unknown')}")

    # Hard rules
    parts.append("\n=== CRITICAL RULES ===")
    parts.append("- NEVER repeat info you already gave this user.")
    parts.append("- If user showed interest, go STRAIGHT to pricing/ordering.")
    parts.append("- Match user language (Vietnamese→Vietnamese, English→English).")
    parts.append("- Keep replies SHORT (2-4 sentences) unless detail needed.")
    parts.append("- Be a real sales person, not a keyword robot.")
    parts.append("- NEVER tell user to 'go to support group' — YOU are support.")

    return "\n".join(parts)


def _build_messages(cfg: Config, mem: MemoryManager, uid: int,
                    session: dict, state: str, text: str) -> list[dict]:
    system = _build_system(cfg, mem, session, state)
    msgs = [{"role": "system", "content": system}]

    # Conversation history for continuity
    for turn in mem.get_history(uid, limit=8):
        msgs.append({"role": "user", "content": turn["user"]})
        msgs.append({"role": "assistant", "content": turn["bot"]})

    msgs.append({"role": "user", "content": text})
    return msgs


def generate_reply(cfg: Config, mem: MemoryManager, uid: int,
                   session: dict, state: str, text: str) -> str:
    client = _get_ai(cfg.openai_key)
    if not client:
        return cfg.fallback_reply

    messages = _build_messages(cfg, mem, uid, session, state, text)

    for attempt in range(1, cfg.max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=cfg.openai_model,
                messages=messages,
                temperature=0.7,
                max_tokens=cfg.max_reply_tokens,
            )
            reply = (resp.choices[0].message.content or "").strip()
            if reply:
                return reply
            log.warning("Empty reply (attempt %d)", attempt)
        except Exception as e:
            log.error("OpenAI error (%d/%d): %s", attempt, cfg.max_retries, e)
            if attempt < cfg.max_retries:
                time.sleep(1.5 * attempt)

    return cfg.fallback_reply


# =============================================================================
#  BACKGROUND FEEDBACK ENGINE — AI reviews its own conversations
# =============================================================================

class FeedbackEngine:
    """Periodically asks AI to evaluate recent conversations
    and generate improvement rules. Non-blocking background task."""

    def __init__(self, cfg: Config, mem: MemoryManager):
        self.cfg = cfg
        self.mem = mem
        self._running = False

    async def start(self, loop):
        self._running = True
        log.info("FeedbackEngine started (every %ds)", FEEDBACK_INTERVAL_SEC)
        while self._running:
            await asyncio.sleep(FEEDBACK_INTERVAL_SEC)
            try:
                await loop.run_in_executor(None, self._evaluate)
            except Exception as e:
                log.error("Feedback error: %s", e)

    def stop(self):
        self._running = False

    def _evaluate(self):
        items = self.mem.drain_feedback(limit=5)
        if not items:
            return

        client = _get_ai(self.cfg.openai_key)
        if not client:
            return

        log.info("FeedbackEngine reviewing %d conversation(s)", len(items))

        conv = ""
        for it in items:
            conv += (
                f"[State: {it['state']}] Reason: {it.get('reason', '?')}\n"
                f"User: {it['user']}\n"
                f"Bot: {it['bot']}\n\n"
            )

        prompt = (
            "You are a Sales AI Quality Analyzer.\n\n"
            f"=== CONVERSATIONS ===\n{conv}\n"
            "=== TASK ===\n"
            "1. Was each bot reply appropriate? (yes/no + why)\n"
            "2. Generate 0-3 NEW behavioral rules to improve.\n\n"
            "Return ONLY JSON:\n"
            '{"new_rules": ["rule1", ...], "analysis": "brief summary"}\n'
            "Empty new_rules if all good."
        )

        try:
            resp = client.chat.completions.create(
                model=self.cfg.openai_model,
                messages=[
                    {"role": "system", "content": "Sales AI optimizer. Output ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=500,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]

            data = json.loads(text.strip())
            rules = data.get("new_rules", [])
            analysis = data.get("analysis", "")

            for rule in rules[:3]:
                r = str(rule).strip()
                if r and len(r) > 10:
                    self.mem.append_rule(r)
                    log.info("NEW RULE: %s", r[:120])

            if analysis:
                log.info("Feedback: %s", analysis[:200])

            # Persist feedback log
            try:
                fb = []
                if FEEDBACK_LOG_FILE.exists():
                    with open(FEEDBACK_LOG_FILE, "r") as f:
                        fb = json.load(f)
                fb.append({
                    "ts": datetime.now().isoformat(),
                    "reviewed": len(items),
                    "new_rules": rules, "analysis": analysis,
                })
                if len(fb) > 200:
                    fb = fb[-150:]
                with open(FEEDBACK_LOG_FILE, "w") as f:
                    json.dump(fb, f, indent=2, ensure_ascii=False)
            except Exception:
                pass

        except json.JSONDecodeError:
            log.warning("Feedback response not valid JSON, skipping")
        except Exception as e:
            log.error("Feedback eval failed: %s", e)


# =============================================================================
#  TELETHON BOT — ASYNC CORE WITH STATE MACHINE
# =============================================================================

async def run_bot(cfg: Config) -> None:
    from telethon import TelegramClient, events
    from telethon.tl.types import User

    log.info("=" * 56)
    log.info("  ClawBot v5.0 — Self-Learning Sales AI")
    log.info("  PID: %s  |  Session: %s", os.getpid(), SESSION_NAME)
    log.info("=" * 56)

    memory = MemoryManager()

    client = TelegramClient(SESSION_NAME, cfg.api_id, cfg.api_hash)
    await client.connect()

    if not await client.is_user_authorized():
        log.critical("Not authorized! Run installer GUI phone auth first.")
        await client.disconnect()
        sys.exit(2)

    me = await client.get_me()
    my_id = me.id
    log.info("Authorized as: %s %s (id=%s)", me.first_name, me.last_name or "", my_id)

    stats = {"received": 0, "replied": 0, "errors": 0, "started": datetime.now()}
    loop = asyncio.get_running_loop()

    # Start background engines
    feedback = FeedbackEngine(cfg, memory)
    asyncio.ensure_future(feedback.start(loop))

    async def _maintenance():
        while True:
            await asyncio.sleep(SAVE_INTERVAL_SEC)
            try:
                memory.save_sessions()
                memory.check_reload_rules()
            except Exception as e:
                log.error("Maintenance: %s", e)

    asyncio.ensure_future(_maintenance())

    # ── Main Message Handler ─────────────────────────────────────────

    @client.on(events.NewMessage(incoming=True))
    async def on_message(event):
        try:
            if not event.is_private:
                return

            sender = await event.get_sender()
            if not isinstance(sender, User) or sender.id == my_id or sender.bot:
                return

            text = (event.raw_text or "").strip()
            if not text:
                return

            uid = sender.id
            name = sender.first_name or "Unknown"
            stats["received"] += 1
            log.info("MSG IN  [%s/%s]: %s", name, uid, text[:200])

            if not cfg.auto_reply:
                return

            # ── State Machine ────────────────────────────────────
            session = memory.get_session(uid)
            session["name"] = name
            session["msg_count"] = session.get("msg_count", 0) + 1
            old_state = session.get("state", State.NEW)

            intent = StateEngine.detect_intent(text)
            new_state = StateEngine.transition(old_state, intent)

            session["state"] = new_state
            session["last_intent"] = intent
            session["last_reply_time"] = datetime.now().isoformat()
            memory.update_session(uid, **session)

            log.info("STATE   [%s/%s]: %s → %s (intent=%s)",
                     name, uid, old_state, new_state, intent)

            # ── Escalation ───────────────────────────────────────
            if cfg.escalation_trigger and cfg.escalation_trigger in text.lower():
                reply = "Em sẽ kết nối anh/chị với nhân viên hỗ trợ. Vui lòng chờ ạ!"
                await event.reply(reply)
                stats["replied"] += 1
                memory.add_turn(uid, text, reply, new_state, intent)
                memory.log_conversation(uid, name, text, reply, new_state)
                return

            # ── AI Reply (state-aware, with history) ─────────────
            reply = await loop.run_in_executor(
                None, generate_reply, cfg, memory, uid, session, new_state, text)

            if reply:
                await event.reply(reply)
                stats["replied"] += 1
                log.info("REPLY   [%s/%s][%s]: %s", name, uid, new_state, reply[:200])
            else:
                reply = cfg.fallback_reply
                await event.reply(reply)
                stats["replied"] += 1

            # ── Persist ──────────────────────────────────────────
            memory.add_turn(uid, text, reply, new_state, intent)
            memory.log_conversation(uid, name, text, reply, new_state)

            # ── Queue for feedback (20% sample + state changes + support) ──
            if (stats["received"] % 5 == 0
                    or old_state != new_state
                    or intent == "support"):
                reason = "state_change" if old_state != new_state else "routine"
                memory.queue_feedback(uid, text, reply, new_state, reason)

        except Exception as exc:
            stats["errors"] += 1
            log.error("Handler error: %s\n%s", exc, traceback.format_exc())
            try:
                await event.reply(cfg.fallback_reply)
            except Exception:
                pass

    # ── Self-commands: .status .rules .memory ────────────────────────

    @client.on(events.NewMessage(pattern=r"^\.status$", outgoing=True))
    async def on_status(event):
        up = datetime.now() - stats["started"]
        active = sum(1 for s in memory.sessions.values()
                     if s.get("state", State.NEW) not in (State.NEW, State.COMPLETED))
        states_count = defaultdict(int)
        for s in memory.sessions.values():
            states_count[s.get("state", "?")] += 1
        state_lines = "\n".join(f"  {k}: {v}" for k, v in
                                sorted(states_count.items(), key=lambda x: -x[1]))
        await event.reply(
            f"**ClawBot v5.0 Status**\n"
            f"Uptime: {up}\n"
            f"Messages: {stats['received']} in / {stats['replied']} out\n"
            f"Errors: {stats['errors']}\n"
            f"Users: {len(memory.sessions)} (active: {active})\n"
            f"Learned rules: {len(memory.learned_rules)}\n"
            f"Model: {cfg.openai_model}\n"
            f"\n**States:**\n{state_lines}"
        )

    @client.on(events.NewMessage(pattern=r"^\.rules$", outgoing=True))
    async def on_rules(event):
        if not memory.learned_rules:
            await event.reply("No learned rules yet.")
            return
        lines = [f"{i+1}. {r}" for i, r in enumerate(memory.learned_rules[-15:])]
        await event.reply(
            f"**Learned Rules ({len(memory.learned_rules)})**\n" + "\n".join(lines))

    @client.on(events.NewMessage(pattern=r"^\.memory\s*(\d*)$", outgoing=True))
    async def on_memory(event):
        uid_str = event.pattern_match.group(1)
        if uid_str:
            uid = int(uid_str)
            s = memory.sessions.get(uid, {})
            h = memory.get_history(uid, 5)
            msg = (f"**User {uid}**\n"
                   f"State: {s.get('state', '?')}\n"
                   f"Intent: {s.get('last_intent', '?')}\n"
                   f"Messages: {s.get('msg_count', 0)}\n")
            for t in h:
                msg += f"\nU: {t['user'][:80]}\nB: {t['bot'][:80]}\n"
            await event.reply(msg[:4000])
        else:
            st = defaultdict(int)
            for s in memory.sessions.values():
                st[s.get("state", "?")] += 1
            msg = f"**Memory: {len(memory.sessions)} users**\n"
            for k, v in sorted(st.items(), key=lambda x: -x[1]):
                msg += f"  {k}: {v}\n"
            msg += f"Rules: {len(memory.learned_rules)}"
            await event.reply(msg)

    # ── Lifecycle ────────────────────────────────────────────────────

    log.info("Handlers: %d", len(client.list_event_handlers()))
    log.info("Sessions loaded: %d users", len(memory.sessions))
    log.info("Learned rules: %d", len(memory.learned_rules))
    log.info("Bot running. Listening for messages ...")
    log.info("-" * 56)

    try:
        await client.run_until_disconnected()
    finally:
        feedback.stop()
        memory.save_sessions()
        log.warning("Bot stopped. Sessions saved.")


# =============================================================================
#  STARTUP + AUTO-RESTART
# =============================================================================

def main() -> None:
    log.info("=" * 56)
    log.info("  ClawBot v5.0 — Self-Learning Sales AI")
    log.info("  %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log.info("=" * 56)

    raw = load_config()
    cfg = Config(raw)

    def _sig(sig, _):
        nm = signal.Signals(sig).name if hasattr(signal, "Signals") else str(sig)
        log.info("Signal %s — shutting down", nm)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    fails = 0
    while fails < MAX_RAPID_FAILURES:
        log.info("Lifecycle attempt %d ...", fails + 1)
        t0 = time.monotonic()

        try:
            lp = asyncio.new_event_loop()
            asyncio.set_event_loop(lp)
            try:
                lp.run_until_complete(run_bot(cfg))
            finally:
                for t in asyncio.all_tasks(lp):
                    t.cancel()
                lp.run_until_complete(asyncio.gather(
                    *asyncio.all_tasks(lp), return_exceptions=True))
                lp.run_until_complete(lp.shutdown_asyncgens())
                lp.close()

        except SystemExit:
            raise
        except KeyboardInterrupt:
            break
        except Exception as exc:
            elapsed = time.monotonic() - t0
            log.error("CRASH: %s\n%s", exc, traceback.format_exc())
            fails = 0 if elapsed > 60 else fails + 1
            if fails >= MAX_RAPID_FAILURES:
                log.critical("Too many crashes. Exiting.")
                sys.exit(3)
            log.info("Restart in %ds (%d/%d)", RESTART_DELAY, fails, MAX_RAPID_FAILURES)
            time.sleep(RESTART_DELAY)
            try:
                raw = load_config()
                cfg = Config(raw)
            except SystemExit:
                raise
            except Exception:
                pass
        else:
            fails += 1
            time.sleep(RESTART_DELAY)

    log.info("ClawBot exiting.")


if __name__ == "__main__":
    main()
