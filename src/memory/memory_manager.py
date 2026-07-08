"""
Double-layer Memory (no LangChain deps)
"""
from langchain_openai import ChatOpenAI
from src.config import settings

class ConversationMemory:
    def __init__(self, window_size=5, summarize_interval=6):
        self.llm = ChatOpenAI(model=settings.OPENAI_MODEL_NAME,
            temperature=0, openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL)
        self.window_size = window_size
        self._short_term = []
        self.long_term_summary = ""
        self._full_history = []
        self.turn_count = 0
        self.summarize_interval = summarize_interval

    def add_turn(self, user_query, ai_response):
        self._short_term.append({"role":"user","content":user_query})
        self._short_term.append({"role":"assistant","content":ai_response})
        if len(self._short_term) > self.window_size * 2:
            self._short_term = self._short_term[-(self.window_size*2):]
        self._full_history.append("User: "+user_query)
        self._full_history.append("Assistant: "+ai_response)
        self.turn_count += 1
        if self.turn_count % self.summarize_interval == 0:
            self._refresh_summary()

    def get_context(self):
        parts = []
        if self.long_term_summary:
            parts.append("[Conversation Summary]:\n"+self.long_term_summary)
        if self._short_term:
            lines = []
            for msg in self._short_term:
                r = "User" if msg["role"]=="user" else "Assistant"
                lines.append(r+": "+msg["content"])
            parts.append("[Recent History]:\n"+"\n".join(lines))
        return "\n\n".join(parts)

    def clear(self):
        self._short_term.clear()
        self._full_history.clear()
        self.long_term_summary = ""
        self.turn_count = 0

    def _refresh_summary(self):
        if not self._full_history: return
        prompt = "Summarize key facts from this conversation:\n\n"+"\n".join(self._full_history)+"\n\nSummary:"
        try:
            resp = self.llm.invoke(prompt)
            self.long_term_summary = resp.content
        except Exception as e:
            print("[Memory] Summary failed:", e)
