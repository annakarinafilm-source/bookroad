"""
책길, 전북 — AI 기반 전북특별자치도 책문화·문학 여행 플랫폼
기술: Gemini API + LangChain (RAG) + Streamlit 웹 앱
"""
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from data import LIBRARIES, FESTIVALS, WRITERS, PLACES, COURSES, RESTAURANTS, SPECIALTIES, BOOKS, build_knowledge_texts

st.set_page_config(page_title="책길, 전북", page_icon="📚", layout="wide")


# ───────────────────────── RAG: 지식 검색기 (LangChain Retriever) ─────────────────────────
def tokenize(text: str):
    """한국어는 조사가 붙어 있어서 '글자 2개씩 묶음(bigram)'으로 쪼개 검색 정확도를 높입니다."""
    text = "".join(ch for ch in text if ch.isalnum() or ch.isspace())
    tokens = []
    for word in text.split():
        tokens.append(word)
        tokens += [word[i:i + 2] for i in range(len(word) - 1)]
    return tokens


class JeonbukRetriever(BaseRetriever):
    """전북 도서관·작가·축제 자료에서 질문과 관련된 문서를 찾아주는 LangChain 검색기"""
    docs: list
    bm25: object
    k: int = 4

    def _get_relevant_documents(self, query, *, run_manager=None):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[: self.k] if scores[i] > 0]


@st.cache_resource
def get_retriever():
    docs = [Document(page_content=t, metadata=m) for t, m in build_knowledge_texts()]
    bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])
    return JeonbukRetriever(docs=docs, bm25=bm25)


# ───────────────────────── Gemini (LangChain 연결) ─────────────────────────
def get_api_key():
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        return None


@st.cache_resource
def get_llm(api_key: str, model: str):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.6)


def get_model_name():
    try:
        return st.secrets.get("GEMINI_MODEL", "gemini-flash-latest")
    except Exception:
        return "gemini-flash-latest"


SYSTEM_RULES = (
    "너는 전북특별자치도의 도서관, 책 축제, 지역 작가와 문학 공간을 안내하는 여행 가이드 '책길이'야. "
    "반드시 아래 [참고 자료]를 우선 근거로 답하고, 자료에 없는 내용은 추측하지 말고 "
    "'방문 전 공식 누리집에서 확인해 주세요'라고 안내해. 운영시간·요금은 단정하지 마. "
    "작가의 논란이 자료에 있으면 숨기지 말고 균형 있게 소개해. "
    "책 추천을 부탁받거나 독서대전·읽을 책 이야기가 나오면 [추천 도서]에 있는 전북 작가의 책을 먼저 소개하고, "
    "자료에 적힌 내용만으로 설명하며 빌릴 수 있는 도서관도 알려줘. 친절한 한국어로 답해."
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES + "\n\n[참고 자료]\n{context}"),
    ("human", "{question}"),
])

course_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES + "\n\n[참고 자료]\n{context}"),
    ("human",
     "다음 조건에 맞는 전북 책길 여행 코스를 만들어 줘.\n"
     "- 지역: {region}\n- 일정: {days}\n- 관심사: {interests}\n- 동행: {companion}\n- 추가 요청: {extra}\n\n"
     "형식: 1) 코스 제목  2) 시간대별 일정(장소, 할 일, 이동 팁)  3) 함께 읽으면 좋은 책 2~3권과 이유  "
     "4) 여행 기록 미션 한 가지. 참고 자료에 있는 장소를 중심으로 구성해."),
])


def format_docs(docs):
    return "\n".join(f"- {d.page_content}" for d in docs) or "(관련 자료 없음)"


def run_chain(prompt, inputs: dict, search_query: str):
    """LangChain 체인: 검색(RAG) → 프롬프트 → Gemini → 답변 텍스트"""
    api_key = get_api_key()
    if not api_key:
        return None, []
    docs = get_retriever().invoke(search_query)
    # 코스 만들기나 책 관련 질문에는 전북 작가 추천 도서를 항상 함께 넘겨줍니다.
    if prompt is course_prompt or any(w in search_query for w in ("책", "추천", "독서", "읽")):
        names = {d.metadata.get("name") for d in docs}
        docs += [d for d in get_retriever().docs if d.metadata.get("type") == "추천 도서" and d.metadata["name"] not in names]
    chain = prompt | get_llm(api_key, get_model_name()) | StrOutputParser()
    answer = chain.invoke({**inputs, "context": format_docs(docs)})
    return answer, docs


# ───────────────────────── 화면 ─────────────────────────
st.markdown(
    """
    <div style="padding:28px 24px;border-radius:16px;background:linear-gradient(135deg,#2f4a3a,#6b8f5e);color:white;">
      <div style="font-size:13px;letter-spacing:3px;opacity:.85">JEONBUK BOOK &amp; CULTURE ROAD</div>
      <div style="font-size:40px;font-weight:800;margin:4px 0">책길, 전북</div>
      <div style="font-size:18px">책을 만나고, 작가를 걷고, 전북을 여행하다.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

if not get_api_key():
    st.warning("Gemini API 키가 아직 설정되지 않았어요. 배포 사이트의 Settings → Secrets에 GOOGLE_API_KEY를 넣으면 AI 기능이 켜집니다.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📚 01 도서관을 걷다", "🎪 02 책의 축제", "✒️ 03 전북 문학의 뿌리", "🗺️ 04 책 밖의 전북", "🤖 05 AI 나만의 책길",
])

# CHAPTER 01
with tab1:
    st.subheader("전북의 아름다운 도서관")
    city = st.selectbox("지역 선택", ["전체"] + sorted({l["city"] for l in LIBRARIES}))
    libs = [l for l in LIBRARIES if city == "전체" or l["city"] == city]
    for l in libs:
        with st.container(border=True):
            st.markdown(f"### {l['name']}  ·  {l['city']}")
            st.write(l["desc"])
            st.caption(" ".join(f"#{t}" for t in l["tags"]))
    st.map(pd.DataFrame(libs)[["lat", "lon"]], zoom=8)
    st.caption("※ 운영시간과 휴관일은 방문 전 각 도서관 누리집에서 확인해 주세요.")

# CHAPTER 02
with tab2:
    st.subheader("책의 축제를 만나다")
    st.info("2026년 행사는 모두 끝났어요. 아래는 지난 행사 기록(아카이브)이며, 2027년 일정이 나오면 업데이트됩니다.")
    for f in FESTIVALS:
        with st.container(border=True):
            st.markdown(f"### {f['name']}")
            st.write(f"📅 {f['date_2026']} · **{f['status']}**")
            st.write(f["desc"])
            st.write("🎯 프로그램: " + " · ".join(f["program"]))
            st.write("🚶 행사 후 함께 가볼 곳: " + " → ".join(f["nearby"]))

    st.markdown("#### 📖 전주독서대전 시민작가의 책")
    st.caption("전주 출신 시민작가들이 쓴 책이에요. 축제에서 만난 작가의 책을 도서관에서 빌려 읽어 보세요.")
    for col, b in zip(st.columns(len(BOOKS)), BOOKS):
        with col.container(border=True):
            st.markdown(f"**『{b['title']}』**  \n{b['author']} · {b['hometown']} 출신")
            st.write(b["about"].replace(" 전주독서대전 시민작가의 작품.", ""))
            if b["library"]:
                st.caption(f"📚 {b['library']}에서 대여 (대출 가능 여부는 도서관 누리집에서 확인)")
            else:
                st.caption("📚 소장 도서관은 도서관 누리집에서 확인해 주세요")

# CHAPTER 03
with tab3:
    st.subheader("전북 문학의 뿌리")
    name = st.radio("작가 선택", [w["name"] for w in WRITERS], horizontal=True)
    w = next(x for x in WRITERS if x["name"] == name)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"## {w['name']}  \n{w['years']} · {w['city']}")
        st.write(w["life"])
        st.markdown("**대표작:** " + ", ".join(f"『{x}』" for x in w["works"]))
        if w["note"]:
            st.info(w["note"])
    with c2:
        st.markdown("**📍 찾아갈 문학 공간**")
        for p in w["places"]:
            st.write("• " + p)
    st.divider()
    q = st.text_input(f"{w['name']} 작가에 대해 AI에게 물어보세요", placeholder="예: 대표작은 어떤 이야기인가요?")
    if st.button("질문하기", key="writer_q") and q:
        with st.spinner("자료를 찾고 답을 쓰는 중..."):
            try:
                ans, _ = run_chain(qa_prompt, {"question": f"{w['name']} 작가: {q}"}, f"{w['name']} {q}")
                st.write(ans or "API 키를 먼저 설정해 주세요.")
            except Exception as e:
                st.error(f"AI 호출 중 문제가 생겼어요: {e}")

# CHAPTER 04
with tab4:
    st.subheader("책 밖의 전북을 여행하다 — 통합 지도")
    df = pd.DataFrame(PLACES + [{"name": l["name"], "city": l["city"], "type": "도서관",
                                  "lat": l["lat"], "lon": l["lon"]} for l in LIBRARIES])
    colors = {"도서관": "#2f80ed", "문학관": "#e2574c", "생가": "#f2994a", "문화공간": "#27ae60", "관광지": "#9b51e0",
              "먹거리": "#d4a017", "숙소": "#555555"}
    df["color"] = df["type"].map(colors)
    df = df[["name", "lat", "lon", "color"]]
    st.map(df, latitude="lat", longitude="lon", color="color", size=400, zoom=7)
    st.markdown(" ".join(f"<span style='color:{c}'>●</span> {t}" for t, c in colors.items()), unsafe_allow_html=True)
    st.markdown("#### 지역별 책길 코스 (예시)")
    for region, stops in COURSES.items():
        st.write(f"**{region}** : " + " → ".join(stops))
    st.caption("※ 기획 예시 코스입니다. 이동 거리와 운영시간은 방문 전 확인해 주세요.")
    st.markdown("#### 🍚 책길 위의 맛집 (지역 추천)")
    cols = st.columns(len(RESTAURANTS))
    for col, r in zip(cols, RESTAURANTS):
        with col.container(border=True):
            st.markdown(f"**{r['name']}**  \n{r['city']}")
            if r["near"]:
                st.caption(f"📍 {r['near']} 근처")
            if r["menu"]:
                st.write(r["menu"])
            st.caption(r["address"] or "주소 확인 중")
    st.caption("※ 지역 주민 추천으로 모은 곳입니다. 영업시간과 휴무일은 방문 전 확인해 주세요.")

    st.markdown("#### 🍶 고창의 맛 — 특산물")
    for col, s in zip(st.columns(len(SPECIALTIES)), SPECIALTIES):
        with col.container(border=True):
            st.markdown(f"**{s['name']}**")
            st.write(s["desc"])
            if s["book"]:
                st.info("📖 책길 이야기: " + s["book"])

    st.markdown("#### 🌾 체험 & 🏨 숙소")
    extra = [p for p in PLACES if p["type"] in ("숙소",) or p["name"] == "상하농원"]
    for col, p in zip(st.columns(len(extra)), extra):
        with col.container(border=True):
            icon = "🏨" if p["type"] == "숙소" else "🌾"
            st.markdown(f"{icon} **{p['name']}**")
            st.caption(p["desc"])
    st.caption("※ 요금과 예약 조건은 각 누리집에서 확인해 주세요.")

# CHAPTER 05
with tab5:
    st.subheader("AI 나만의 책길 만들기")
    with st.form("course"):
        c1, c2 = st.columns(2)
        region = c1.selectbox("어디로 갈까요?", list(COURSES.keys()) + ["전북 여러 지역"])
        days = c2.selectbox("일정", ["당일치기", "1박 2일", "2박 3일"])
        interests = st.multiselect("관심사", ["도서관", "소설", "시", "한옥", "근대 역사", "자연 산책", "독립서점", "사진"],
                                   default=["도서관", "소설"])
        companion = st.radio("누구와 함께?", ["혼자", "친구", "가족(아이 동반)", "연인"], horizontal=True)
        extra = st.text_input("추가 요청 (선택)", placeholder="예: 걷는 거리는 짧게, 카페도 넣어 주세요")
        submitted = st.form_submit_button("✨ AI 코스 만들기")
    if submitted:
        with st.spinner("전북 책길 자료를 찾아 코스를 짜는 중..."):
            try:
                ans, docs = run_chain(
                    course_prompt,
                    {"region": region, "days": days, "interests": ", ".join(interests) or "제한 없음",
                     "companion": companion, "extra": extra or "없음"},
                    f"{region} {' '.join(interests)} 코스 도서관 작가 문학관",
                )
                if ans:
                    st.markdown(ans)
                    with st.expander("🔎 AI가 참고한 자료 (RAG 검색 결과)"):
                        for d in docs:
                            st.write("• " + d.page_content)
                else:
                    st.warning("API 키를 먼저 설정해 주세요.")
            except Exception as e:
                st.error(f"AI 호출 중 문제가 생겼어요: {e}")

    st.divider()
    st.markdown("#### 💬 책길이에게 무엇이든 물어보세요")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role).write(msg)
    if user_q := st.chat_input("예: 군산에서 채만식 작품 배경을 따라 걷고 싶어요"):
        st.session_state.chat.append(("user", user_q))
        st.chat_message("user").write(user_q)
        try:
            ans, _ = run_chain(qa_prompt, {"question": user_q}, user_q)
            ans = ans or "API 키를 먼저 설정해 주세요."
        except Exception as e:
            ans = f"AI 호출 중 문제가 생겼어요: {e}"
        st.session_state.chat.append(("assistant", ans))
        st.chat_message("assistant").write(ans)

st.divider()
st.caption("책길, 전북 · Gemini API + LangChain(RAG) + Streamlit · 전북특별자치도 생성형 AI 활용 교육 최종 프로젝트")
