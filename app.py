import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="RBI/SEBI Assistant", page_icon="📜")
st.title("📜 RBI / SEBI Regulations Assistant")
st.caption("Answers come only from the indexed documents, with verbatim quotes. If it isn't there, it says so.")

q = st.text_input("Ask a question", placeholder="What are the KYC re-verification requirements for high-risk customers?")
reg = st.selectbox("Regulator filter", ["Any", "RBI", "SEBI"])
if st.button("Ask") and q.strip():
    body = {"question": q, "regulator": None if reg == "Any" else reg}
    with st.spinner("Searching..."):
        r = requests.post(f"{API}/ask", json=body, timeout=300).json()
    if r["found"]:
        st.markdown(r["answer"])
        for c in r["citations"]:
            tag = "✅" if c["verified"] else "⚠️ unverified"
            with st.expander(f"{c['title']} — {c['section'] or 'n/a'} — pp. {c['pages'][0]}-{c['pages'][1]} {tag}"):
                st.write(f"> {c['quote']}")
    else:
        st.warning("Not found in the documents.")
    m = r["metrics"]
    st.caption(f"{m['retrieve_ms'] + m['generate_ms']} ms · {m['input_tokens']}+{m['output_tokens']} tokens · ${m['cost_usd']:.5f}")