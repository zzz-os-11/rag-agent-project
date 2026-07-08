import os

BASE = r"D:\codex\codex2\rag-agent-project"

code = '''"""
Dual-Layer Memory Management (难点2核心)
======================================

面试必问：RAG为什么需要记忆？
  用户连续问"退款政策是什么？" → "那节假日呢？"
  如果没有记忆，Agent不知道"那"指的是"退款政策"

方案：双层记忆
  短期 (Sliding Window) | 长期 (Summary Compression)
  --------------------+--------------------------
  最近N轮完整对话       | 早期对话LLM压缩摘要
  保证精度              | 保证覆盖
  token固定消耗         | token可控增长

LangChain 1.2 适配说明：
  ConversationBufferWindowMemory / ConversationSummaryMemory
  在 langchain.memory 中仍然可用。为了更好的兼容性，
  这里对长期记忆做了手动LLM摘要（不依赖框架内置类）。
"""
from typing import List
from langchain.memory import ConversationBufferWindowMemory
from langchain_openai import ChatOpenAI
from src.config import settings


class ConversationMemory:
    """
    双层记忆：
      Layer 1 - 短期记忆：ConversationBufferWindowMemory (最近N轮)
      Layer 2 - 长期记忆：手动LLM摘要 (每M轮触发一次压缩)
    """

    def __init__(self, window_size: int = 5, summarize_interval: int = 6):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL_NAME,
            temperature=0,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
        )

        # Layer 1: 短期 - 滑动窗口记忆
        self.short_term = ConversationBufferWindowMemory(
            k=window_size,
            return_messages=True,
            memory_key="chat_history",
        )

        # Layer 2: 长期 - 手动维护的摘要
        self.long_term_summary = ""
        self.turn_count = 0
        self.summarize_interval = summarize_interval

        # 完整对话历史（用于生成摘要）
        self._full_history: List[str] = []

    def add_turn(self, user_query: str, ai_response: str):
        """记录一轮对话到短期记忆，并定期更新长期摘要。"""
        # 存入短期
        self.short_term.save_context(
            {"input": user_query}, {"output": ai_response}
        )

        # 保存完整历史用于摘要
        self._full_history.append(f"User: {user_query}")
        self._full_history.append(f"Assistant: {ai_response}")
        self.turn_count += 1

        # 每 summarize_interval 轮刷新一次长期摘要
        if self.turn_count % self.summarize_interval == 0:
            self._refresh_summary()

    def _refresh_summary(self):
        """用 LLM 将早期对话压缩成摘要。"""
        if not self._full_history:
            return

        # 只摘要前70%的对话（最新的30%由短期记忆覆盖）
        history_text = "\\n".join(self._full_history)

        prompt = f"""Please summarize the following conversation, 
keeping key facts, user intents, and important information.
Focus on information that might be useful for future reference.

Conversation:
{history_text}

Summary:"""

        try:
            response = self.llm.invoke(prompt)
            self.long_term_summary = response.content
        except Exception as e:
            print(f"  Summary generation failed (non-critical): {e}")

    def get_context(self) -> str:
        """构建完整的上下文（摘要 + 近期历史），供 RAG Prompt 使用。"""
        parts = []

        # 1. 长期摘要
        if self.long_term_summary:
            parts.append(
                f"[Conversation Summary]:\\n{self.long_term_summary}"
            )

        # 2. 短期历史
        history = self.short_term.load_memory_variables({}).get("chat_history", [])
        if history:
            history_str = "\\n".join(
                [
                    f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
                    for m in history
                ]
            )
            parts.append(f"[Recent History]:\\n{history_str}")

        return "\\n\\n".join(parts)

    def clear(self):
        """重置所有记忆。"""
        self.short_term.clear()
        self.long_term_summary = ""
        self._full_history = []
        self.turn_count = 0
'''

full = os.path.join(BASE, "src/memory/memory_manager.py")
with open(full, "w", encoding="utf-8") as f:
    f.write(code)
print("  Updated: memory_manager.py")
