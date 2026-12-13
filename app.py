"""
NewsCheck – upload a news video / report, see whether it matches verified reporting.
Run:  streamlit run app.py
"""
import json
import os
import re
import tempfile
from datetime import datetime
from urllib.parse import quote_plus, urlparse

import feedparser
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
st.set_page_config(page_title="NewsCheck – Fake News Detector", page_icon="🛡️", layout="wide")

TRUSTED = {
    "timesofindia.indiatimes.com": "Times of India",
    "thehindu.com": "The Hindu",
    "indianexpress.com": "The Indian Express",
    "ndtv.com": "NDTV",
    "hindustantimes.com": "Hindustan Times",
    "reuters.com": "Reuters",
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    "apnews.com": "Associated Press",
    "pib.gov.in": "PIB (Govt. of India)",
    "livemint.com": "Mint",
    "business-standard.com": "Business Standard",
}
FACT_CHECKERS = {
    "altnews.in": "Alt News",
    "boomlive.in": "BOOM",
    "factly.in": "Factly",
    "factcheck.afp.com": "AFP Fact Check",
    "vishvasnews.com": "Vishvas News",
}
ALL_SOURCES = {**TRUSTED, **FACT_CHECKERS}
MODEL = st.secrets.get("CLAUDE_MODEL", "claude-sonnet-5-5") if hasattr(st, "secrets") else "claude-sonnet-5-5"

# --------------------------------------------------------------------------
# STYLE
# --------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg,#6C5CE7 0%,#00B4D8 100%);
       padding: 2rem 2.2rem; border-radius: 20px; margin-bottom: 1.5rem;}
.hero h1 {color:#fff; margin:0; font-size:2.2rem;}
.hero p {color:#EAF6FF; margin:.4rem 0 0 0; font-size:1.05rem;}
.verdict {padding:1.4rem 1.6rem; border-radius:16px; margin:1rem 0; border:1px solid #ffffff22;}
.v-real {background:#0E3B2B;}  .v-fake {background:#4A1620;}  .v-unv {background:#4A3A10;}
.verdict h2 {margin:0 0 .3rem 0;}
.card {background:#1A1F36; border:1px solid #2B3157; border-radius:14px; padding:.9rem 1.1rem; margin-bottom:.7rem;}
.card a {color:#8FD3FF; text-decoration:none; font-weight:600;}
.badge {display:inline-block; padding:2px 10px; border-radius:99px; font-size:.75rem;
        background:#6C5CE733; color:#CFC8FF; margin-right:6px;}
.badge-fc {background:#FF9F4333; color:#FFD3A1;}
.small {color:#9AA3D0; font-size:.82rem;}
</style>
<div class="hero">
  <h1>🛡️ NewsCheck</h1>
  <p>Upload a news video, audio or report — we cross-check it against verified Indian &amp; global newsrooms and fact-checkers.</p>
</div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# HELPERS – INPUT EXTRACTION
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_whisper(size: str):
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(file, size="base") -> str:
    suffix = os.path.splitext(file.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.getbuffer())
        path = tmp.name
    try:
        model = load_whisper(size)
        segments, info = model.transcribe(path, beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segments)
    finally:
        os.remove(path)


def read_pdf(file) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(file).pages)


def read_url(url: str) -> str:
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 NewsCheck"})
    soup = BeautifulSoup(r.text, "html.parser")
    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    return " ".join(paras)[:8000]


# --------------------------------------------------------------------------
# HELPERS – CLAIM EXTRACTION & SEARCH
# --------------------------------------------------------------------------
STOP = set("""a an the and or but if of to in on at for with by from is are was were be been being this that these those
it its as he she they them his her their we you i not no so than then there here about into over after before said says
will would can could should may might has have had do does did also just very more most such who whom which what when where""".split())


def get_claude():
    key = st.secrets.get("ANTHROPIC_API_KEY", None) or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    import anthropic
    return anthropic.Anthropic(api_key=key)


def fallback_query(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOP and len(w) > 2]
    freq = {}
    for w in words[:200]:
        freq[w.lower()] = freq.get(w.lower(), 0) + 1
    top = sorted(freq, key=lambda k: (-freq[k], words.index(next(x for x in words if x.lower() == k))))[:8]
    return " ".join(top)


def extract_claims(text: str):
    """Return (search_query, [claims])."""
    client = get_claude()
    if client:
        try:
            msg = client.messages.create(
                model=MODEL,
                max_tokens=600,
                messages=[{
                    "role": "user",
                    "content": (
                        "From the news text below, return ONLY JSON: "
                        '{"search_query": "<=8 word news search query", "claims": ["up to 4 specific checkable factual claims"]}\n\n'
                        f"TEXT:\n{text[:6000]}"
                    ),
                }],
            )
            raw = msg.content[0].text
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return data["search_query"], data.get("claims", [])
        except Exception:
            pass
    return fallback_query(text), []


def domain_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def match_source(url: str):
    d = domain_of(url)
    for dom, name in ALL_SOURCES.items():
        if d == dom or d.endswith("." + dom):
            return dom, name
    return None, None


@st.cache_data(ttl=600, show_spinner=False)
def search_news(query: str, days: int):
    """Google News RSS, keep only trusted outlets / fact-checkers."""
    sites = " OR ".join(f"site:{d}" for d in ALL_SOURCES)
    queries = [f"{query} when:{days}d", f"{query} ({sites}) when:{days}d"]
    out, seen = [], set()
    for q in queries:
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(url)
        for e in feed.entries:
            src = e.get("source", {})
            dom, name = match_source(src.get("href", ""))
            if not dom or e.link in seen:
                continue
            seen.add(e.link)
            summary = BeautifulSoup(e.get("summary", ""), "html.parser").get_text(" ", strip=True)
            out.append({
                "title": e.title, "link": e.link, "source": name, "domain": dom,
                "is_factcheck": dom in FACT_CHECKERS,
                "published": e.get("published", ""), "summary": summary,
            })
    return out


def score_articles(text: str, articles):
    if not articles:
        return articles
    docs = [text[:5000]] + [a["title"] + " " + a["summary"] for a in articles]
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
    sims = cosine_similarity(tfidf[0:1], tfidf[1:])[0]
    for a, s in zip(articles, sims):
        a["match"] = float(s)
    return sorted(articles, key=lambda a: a["match"], reverse=True)


def ai_verdict(text, claims, articles):
    """Ask Claude to reason ONLY from retrieved headlines. Returns dict or None."""
    client = get_claude()
    if not client:
        return None
    evidence = "\n".join(
        f"- [{a['source']}{' / FACT-CHECK' if a['is_factcheck'] else ''}] {a['title']} — {a['summary'][:250]}"
        for a in articles[:10]
    ) or "(no matching articles found)"
    prompt = f"""You are a careful fact-checking assistant. Judge the USER TEXT using ONLY the EVIDENCE list.
Rules: if evidence is thin, say "Unverified" — never guess. If a fact-checker article debunks the claim, say "Likely Fake".
Return ONLY JSON: {{"verdict":"Likely Real|Unverified|Likely Fake","confidence":0-100,"reasoning":"2-4 sentences","red_flags":["..."]}}

CLAIMS: {claims}
USER TEXT: {text[:3000]}
EVIDENCE:
{evidence}"""
    try:
        msg = client.messages.create(model=MODEL, max_tokens=700, messages=[{"role": "user", "content": prompt}])
        return json.loads(re.search(r"\{.*\}", msg.content[0].text, re.S).group(0))
    except Exception:
        return None


def rule_verdict(articles):
    good = [a for a in articles if a["match"] >= 0.20 and not a["is_factcheck"]]
    fc = [a for a in articles if a["match"] >= 0.20 and a["is_factcheck"]]
    if fc:
        return {"verdict": "Likely Fake", "confidence": 60,
                "reasoning": "A fact-checking outlet has published an article closely matching this content. Read it below.",
                "red_flags": []}
    if len(good) >= 2:
        return {"verdict": "Likely Real", "confidence": min(90, 50 + 10 * len(good)),
                "reasoning": f"{len(good)} verified outlets report closely matching stories.", "red_flags": []}
    return {"verdict": "Unverified", "confidence": 40,
            "reasoning": "No (or too few) matching stories from verified outlets were found. This does NOT prove it is fake.",
            "red_flags": []}


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    days = st.slider("Search news from last N days", 1, 30, 7)
    whisper_size = st.selectbox("Speech model (video/audio)", ["tiny", "base", "small"], index=1,
                                help="Bigger = more accurate but slower.")
    st.divider()
    st.caption("Verified sources used")
    for n in sorted(set(TRUSTED.values())):
        st.markdown(f"✅ {n}")
    for n in FACT_CHECKERS.values():
        st.markdown(f"🔎 {n}")
    st.divider()
    st.caption("AI reasoning: " + ("**ON** (Claude)" if get_claude() else "OFF – add ANTHROPIC_API_KEY for better results"))

# --------------------------------------------------------------------------
# MAIN UI
# --------------------------------------------------------------------------
tab_video, tab_text, tab_url, tab_live = st.tabs(["🎥 Video / Audio", "📝 Text / PDF", "🔗 Article link", "📰 Live verified news"])

text = ""
with tab_video:
    vf = st.file_uploader("Upload a news clip", type=["mp4", "mov", "mkv", "webm", "mp3", "wav", "m4a"])
    if vf:
        st.video(vf) if vf.type.startswith("video") else st.audio(vf)
        if st.button("Check this clip", type="primary", key="b_vid"):
            with st.spinner("Transcribing speech…"):
                text = transcribe(vf, whisper_size)
with tab_text:
    pasted = st.text_area("Paste the news report / forwarded message", height=200)
    pf = st.file_uploader("…or upload a .txt / .pdf report", type=["txt", "pdf"])
    if st.button("Check this report", type="primary", key="b_txt"):
        if pf:
            text = read_pdf(pf) if pf.name.lower().endswith(".pdf") else pf.read().decode("utf-8", "ignore")
        else:
            text = pasted
with tab_url:
    link = st.text_input("Paste a link to an article / social post")
    if st.button("Check this link", type="primary", key="b_url"):
        try:
            with st.spinner("Reading page…"):
                text = read_url(link)
        except Exception as e:
            st.error(f"Could not read that link: {e}")
with tab_live:
    topic = st.text_input("Topic (leave blank for top headlines)", placeholder="e.g. Delhi air quality")
    if st.button("Fetch verified news", key="b_live"):
        with st.spinner("Fetching…"):
            items = search_news(topic or "India news", days)
        if not items:
            st.info("Nothing found. Try a different topic or a longer time window.")
        for a in items[:15]:
            st.markdown(
                f"<div class='card'><span class='badge{' badge-fc' if a['is_factcheck'] else ''}'>{a['source']}</span>"
                f"<a href='{a['link']}' target='_blank'>{a['title']}</a>"
                f"<div class='small'>{a['published']}</div></div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# ANALYSIS
# --------------------------------------------------------------------------
if text and len(text.split()) >= 8:
    with st.expander("📄 Extracted text", expanded=False):
        st.write(text[:4000])

    with st.spinner("Extracting claims & searching verified sources…"):
        query, claims = extract_claims(text)
        articles = score_articles(text, search_news(query, days))
        result = ai_verdict(text, claims, articles) or rule_verdict(articles)

    v = result["verdict"]
    cls = {"Likely Real": "v-real", "Likely Fake": "v-fake"}.get(v, "v-unv")
    icon = {"Likely Real": "✅", "Likely Fake": "🚫"}.get(v, "⚠️")
    st.markdown(
        f"<div class='verdict {cls}'><h2>{icon} {v}</h2>"
        f"<div>Confidence: <b>{result.get('confidence', '?')}%</b></div>"
        f"<p style='margin-top:.6rem'>{result['reasoning']}</p></div>", unsafe_allow_html=True)
    if result.get("red_flags"):
        st.markdown("**Red flags:** " + " • ".join(result["red_flags"]))
    if claims:
        st.markdown("**Claims we checked**")
        for c in claims:
            st.markdown(f"- {c}")
    st.caption(f"Search query used: `{query}`")

    st.subheader("📰 What verified sources are reporting")
    if not articles:
        st.info("No matching stories from verified outlets in this time window.")
    for a in articles[:10]:
        st.markdown(
            f"<div class='card'><span class='badge{' badge-fc' if a['is_factcheck'] else ''}'>"
            f"{'Fact-check · ' if a['is_factcheck'] else ''}{a['source']}</span>"
            f"<span class='badge'>match {a['match']*100:.0f}%</span>"
            f"<br><a href='{a['link']}' target='_blank'>{a['title']}</a>"
            f"<div class='small'>{a['published']}</div></div>", unsafe_allow_html=True)

    st.warning(
        "⚠️ This tool checks whether the **story** is reported by verified outlets. It cannot detect edited/AI-generated "
        "video (deepfakes) or confirm brand-new breaking events. Always open the linked sources before sharing."
    )
elif text:
    st.error("Not enough text found to analyse. Try a longer clip or report.")
