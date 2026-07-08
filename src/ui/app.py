"""
Streamlit UI - RAG Agent (中英双语界面)
"""
import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from src.agent.rag_agent import RAGAgent
from src.document_loader.loader import MultiFormatLoader


import glob
from src.multimodal import IMAGE_DIR as _IMG_DIR

def _show_source_images(source_name: str):
    """Display extracted images matching the source document name."""
    base_name = source_name.rsplit(".", 1)[0].replace(" ", "_")[:20]
    # Also show any uploaded images
    for ext in ("png", "jpg", "jpeg"):
        pattern = os.path.join(_IMG_DIR, f"img_{base_name}_*." + ext)
        for img_path in sorted(glob.glob(pattern)):
            st.image(img_path, use_container_width=True)
    # Show standalone uploaded images
    pattern = os.path.join(_IMG_DIR, "*." + ext)
    for img_path in glob.glob(pattern):
        if base_name not in img_path:
            continue
        st.image(img_path, use_container_width=True)


def init_session():
    if "agent" not in st.session_state:
        st.session_state.agent = RAGAgent()
        st.session_state.messages = []
        st.session_state.kb_loaded = False


def main():
    st.set_page_config(page_title="RAG Agent | 智能知识问答", layout="wide")
    st.title("📚 RAG 智能问答 Agent")
    st.caption("💡 上传文档后即可提问，Agent 会基于知识库检索相关内容并生成带来源引用的答案")

    init_session()
    agent = st.session_state.agent

        # ─── 侧边栏：文档管理 ───
    with st.sidebar:
        st.header("📁 知识库管理")

        uploaded_files = st.file_uploader(
            "📄 上传文档（PDF / Word / Markdown / TXT）",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
        )

        # Multi-modal: upload images
        uploaded_images = st.file_uploader(
            "🖼️ 上传图片（PNG / JPG）",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="image_uploader",
        )

        data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_docs")
        if os.path.exists(data_path):
            st.caption(f"📂 也可将文档放入 data/sample_docs/ 目录")

        if st.button("📥 加载文档和图片", type="primary"):
            with st.spinner("⏳ 正在解析文档和图片..."):
                docs = []
                if uploaded_files:
                    import tempfile
                    for f in uploaded_files:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f.name) as tmp:
                            tmp.write(f.getvalue())
                            tmp_path = tmp.name
                        try:
                            loaded = MultiFormatLoader.load(tmp_path)
                            docs.extend(loaded)
                            st.success(f"✅ 已加载: {f.name}")
                        finally:
                            os.unlink(tmp_path)

                if os.path.exists(data_path):
                    local_docs = MultiFormatLoader.load_directory(data_path)
                    docs.extend(local_docs)

                # Save uploaded images for multi-modal display
                from src.multimodal import IMAGE_DIR
                if uploaded_images:
                    for img_file in uploaded_images:
                        img_path = os.path.join(IMAGE_DIR, img_file.name)
                        with open(img_path, "wb") as f_img:
                            f_img.write(img_file.getbuffer())
                        st.success(f"🖼 已保存图片: {img_file.name}")

                if docs:
                    agent.ingest_documents(docs)
                    st.session_state.kb_loaded = True
                    st.success(f"✅ 索引完成！共 {len(docs)} 个文档块")
                else:
                    st.warning("⚠️ 未找到文档，请先上传")

        if st.session_state.kb_loaded:
            st.info("🟢 知识库已就绪，可以开始提问")
            if st.button("🔄 重置对话"):
                agent.reset_conversation()
                st.session_state.messages = []
                st.success("对话已重置")
# ─── 主聊天区 ───
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg:
                    with st.expander("📎 查看来源文档"):
                        for i, s in enumerate(msg["sources"]):
                            src = s.metadata.get("source", "unknown")
                            st.write(f"**[{i+1}] {src}**")
                            st.caption(s.page_content[:300])
                            _show_source_images(src)

    # ─── 输入框 ───
    if prompt := st.chat_input("🔍 输入你的问题..."):
        if not st.session_state.kb_loaded:
            st.warning("⚠️ 请先上传文档再提问")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("⏳ 思考中..."):
                    response, sources, confidence = agent.query(prompt)
                    st.markdown(response)
                    st.caption(f"📊 置信度: {confidence:.2%}")
                    if confidence < 0.5:
                        st.warning("⚠️ 置信度较低，建议换个问法或补充更多文档")

                    if sources:
                        with st.expander("📎 参考来源"):
                            for i, s in enumerate(sources):
                                src = s.metadata.get("source", "unknown")
                                st.write(f"**[{i+1}] {src}**")
                                st.caption(s.page_content[:300])
                                _show_source_images(src)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": sources,
            })


if __name__ == "__main__":
    main()
