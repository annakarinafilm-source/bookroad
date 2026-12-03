"""
책길, 전북 — AI 기반 전북특별자치도 책문화·문학 여행 플랫폼
기술: Gemini API + LangChain (RAG) + Streamlit 웹 앱
"""
import pandas as pd
import base64
import streamlit as st
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ═════════════ 콘텐츠 데이터 (예전 data.py 내용) ═════════════


# ── CHAPTER 01. 도서관을 걷다 ─────────────────────────────
LIBRARIES = [
    {
        "name": "연화정도서관",
        "city": "전주",
        "lat": 35.8475, "lon": 127.1215,
        "desc": "덕진공원 연못 위 한옥 건물에 자리한 도서관. 연꽃이 피는 여름 풍경이 특히 아름답고, 시와 한옥을 주제로 한 책을 모아 두었다.",
        "tags": ["한옥", "공원", "산책", "사진명소"],
    },
    {
        "name": "전주시립도서관 꽃심",
        "city": "전주",
        "lat": 35.8660, "lon": 127.1220,
        "desc": "전주의 대표 공공도서관. 넓은 열람 공간과 다양한 독서 프로그램을 운영한다.",
        "tags": ["공공도서관", "가족", "프로그램"],
    },
    {
        "name": "고창황윤석도서관",
        "city": "고창",
        "lat": 35.4300, "lon": 126.7050,
        "desc": "조선 후기 고창 출신 실학자 이재 황윤석의 이름을 딴 도서관(2025년 12월 개관). 건축가 유현준이 종묘 정전에서 영감을 받아 설계한 목조 건축물로, "
                "숲속 나뭇가지 아래에서 읽는 듯한 공간과 '북마운틴', 황윤석의 학문을 만나는 실학·고문헌 전시실이 있다. 약 7만 4천 권 장서.",
        "tags": ["건축", "목조", "실학", "가족", "고창 여행"],
    },
    {
        "name": "군산 금강도서관",
        "city": "군산",
        "lat": 35.9650, "lon": 126.7350,
        "desc": "군산에서 가장 최근에 문을 연 도서관. 1층은 아이들을 위한 공간, 2층은 음악을 들으며 차와 책을 즐길 수 있는 종합자료실이다. "
                "아이와 함께 가기 좋다. 군산시 궁포3로 30.",
        "tags": ["가족", "어린이", "채만식 코스와 함께"],
    },
    {
        "name": "남원어울림도서관",
        "city": "남원",
        "lat": 35.4100, "lon": 127.3850,
        "desc": "2024년 10월 문을 연 남원의 복합문화형 도서관. 지하 1층~지상 4층 규모로 유아자료실, 어린이자료실과 영어특화실, "
                "일반자료실과 영상 관람석, 디지털존을 갖췄다. 남원시 금동로 32.",
        "tags": ["새 도서관", "디지털존", "혼불 코스와 함께"],
    },
    {
        "name": "익산 금마도서관 (한옥도서관)",
        "city": "익산",
        "lat": 36.0000, "lon": 127.0600,
        "desc": "전북 최초의 한옥형 도서관으로 금마면에 계획·조성되었고, 백제 고도 익산의 역사 자료를 특화했다. "
                "미륵사지·가람 이병기 생가와 함께 둘러보기 좋다.",
        "tags": ["한옥", "백제 역사", "가람 코스와 함께"],
    },
    {
        "name": "부안군립도서관",
        "city": "부안",
        "lat": 35.7300, "lon": 126.7350,
        "desc": "부안읍 매창로 125에 있는 부안의 대표 공공도서관. 부안은 조선의 여류 시인 매창과 시인 신석정의 고장으로, "
                "석정문학관과 함께 부안의 시인들을 만나는 코스로 좋다.",
        "tags": ["시인의 고장", "석정 코스와 함께"],
    },
    {
        "name": "정읍시립중앙도서관",
        "city": "정읍",
        "lat": 35.5700, "lon": 126.8700,
        "desc": "정읍시 내장상동 옛 정수장 부지에 새로 지은 4층 도서관(2014년 개관). 1층 어린이도서관, 2층 종합자료실과 큰 글씨 책을 갖춘 "
                "실버코너가 있어 온 가족이 이용하기 좋다. 내장산 여행과 함께 들르기 좋다.",
        "tags": ["가족", "어르신 친화", "내장산 코스와 함께"],
    },
    {
        "name": "무주형설지공도서관",
        "city": "무주",
        "lat": 36.0080, "lon": 127.6600,
        "desc": "무주읍 최북로 7. 김환태문학관·최북미술관과 가까워 무주의 문학·미술 산책과 함께 둘러보기 좋다.",
        "tags": ["무주읍", "김환태 코스와 함께"],
    },
    {
        "name": "삼례책마을",
        "city": "완주",
        "lat": 35.9080, "lon": 127.0700,
        "desc": "옛 양곡창고를 고쳐 만든 책 문화 공간. 헌책방, 북갤러리, 전시가 함께 있어 책과 근대 건축을 같이 볼 수 있다.",
        "tags": ["헌책방", "근대건축", "전시"],
    },
]

# ── CHAPTER 02. 책의 축제를 만나다 ─────────────────────────
FESTIVALS = [
    {
        "name": "전주책쾌",
        "city": "전주",
        "date_2026": "2026년 7월 17일 ~ 18일",
        "status": "종료 (아카이브)",
        "desc": "독립출판 작가, 독립서점, 출판사가 만나는 북페어. 개성 있는 독립출판물을 발견할 수 있다.",
        "program": ["강연", "전시", "체험", "북마켓"],
        "nearby": ["최명희문학관", "완판본문화관", "전주 한옥마을"],
    },
    {
        "name": "전주독서대전 (제9회)",
        "city": "전주",
        "date_2026": "2026년 9월 11일 ~ 13일",
        "status": "종료 (아카이브)",
        "desc": "시민, 작가, 독자가 함께하는 전북 대표 책문화 축제.",
        "program": ["작가와의 만남", "북마켓", "독서 프로그램", "전시"],
        "nearby": ["완판본문화관", "최명희문학관", "연화정도서관"],
    },
]

# ── CHAPTER 03. 전북 문학의 뿌리 ───────────────────────────
WRITERS = [
    {
        "name": "최명희",
        "years": "1947 ~ 1998",
        "city": "전주 · 남원",
        "works": ["혼불"],
        "life": "전주에서 태어났다. 17년에 걸쳐 대하소설 『혼불』을 썼으며, 1930년대 남원 매안 마을 양반가의 삶과 민속, 우리말의 아름다움을 섬세하게 담아냈다.",
        "places": ["최명희문학관 (전주 한옥마을)", "혼불문학관 (남원 사매면)", "혼불문학마을 (남원 노봉마을)"],
        "note": "작가가 태어난 집터(생가터)와 실제 건물이 남은 생가는 다르니 구분해서 안내한다.",
    },
    {
        "name": "채만식",
        "years": "1902 ~ 1950",
        "city": "군산",
        "works": ["탁류", "태평천하", "레디메이드 인생"],
        "life": "군산 임피에서 태어났다. 『탁류』는 일제강점기 군산을 배경으로 식민지 사회의 모순을 풍자적으로 그렸다.",
        "places": ["채만식문학관 (군산)", "군산 근대역사문화거리 (『탁류』의 배경)"],
        "note": "일제 말기 친일 성격의 글을 쓴 행적이 있으며, 해방 후 「민족의 죄인」에서 이를 스스로 성찰했다. 공과를 함께 소개한다.",
    },
    {
        "name": "가람 이병기",
        "years": "1891 ~ 1968",
        "city": "익산",
        "works": ["가람시조집", "가람일기"],
        "life": "익산 여산에서 태어난 시조시인이자 국문학자. 현대 시조를 새롭게 일으키고 고전 문학 연구에 힘썼다.",
        "places": ["가람 이병기 생가 (익산 여산면)", "가람문학관"],
        "note": "",
    },
    {
        "name": "김용택",
        "years": "1948 ~",
        "city": "임실",
        "works": ["섬진강"],
        "life": "임실 덕치면 진뫼마을에서 태어나 오랫동안 고향 초등학교 교사로 지냈다. '섬진강 시인'으로 불린다.",
        "places": ["김용택 시인 생가 (김용택의 작은 학교)", "진뫼마을", "섬진강 산책길"],
        "note": "현재 활동 중인 작가이므로 생가 방문 시 주민 생활을 배려한다.",
    },
    {
        "name": "신석정",
        "years": "1907 ~ 1974",
        "city": "부안",
        "works": ["촛불", "슬픈 목가"],
        "life": "부안에서 태어난 시인. 자연과 이상향을 노래한 목가적인 시로 알려져 있다.",
        "places": ["석정문학관 (부안)"],
        "note": "",
    },
    {
        "name": "서정주",
        "years": "1915 ~ 2000",
        "city": "고창",
        "works": ["화사집", "국화 옆에서", "질마재 신화"],
        "life": "고창 부안면 선운리 질마재 마을에서 태어났다. 한국어의 아름다움을 극한까지 끌어올린 시인으로 평가받는다.",
        "places": ["미당시문학관 (고창, 옛 선운분교)", "서정주 생가"],
        "note": "친일 및 독재 정권 찬양 행적으로 비판을 받는다. 문학적 성취와 함께 이 논란도 소개한다.",
    },
    {
        "name": "조정래",
        "years": "1943 ~",
        "city": "김제 (작품 배경)",
        "works": ["아리랑"],
        "life": "대하소설 『아리랑』(전 12권)은 일제강점기 40여 년 동안 김제를 시작으로 세계 곳곳으로 흩어진 민족의 고난과 투쟁을 그렸다. "
                "소설은 지평선이 보이는 김제·만경 평야에서 시작한다. 작가는 전남 순천 출신으로, 김제는 작품의 무대다.",
        "places": ["아리랑문학관 (김제 벽골제 단지)", "아리랑문학마을 (김제 죽산면)"],
        "note": "",
    },
    {
        "name": "김환태",
        "years": "1909 ~ 1944",
        "city": "무주",
        "works": ["문학평론"],
        "life": "무주 출신 문학평론가로 호는 눌인. 일제강점기에 정치에 휘둘리지 않는 순수문학 비평의 이론을 세운 선구자로 평가받는다.",
        "places": ["김환태문학관·최북미술관 (무주 반딧불전통공예문화촌)"],
        "note": "",
    },
]

# ── 지도에 표시할 문학·문화 공간 ─────────────────────────────
PLACES = [
    {"name": "아리랑문학관", "city": "김제", "type": "문학관", "lat": 35.7600, "lon": 126.8650,
     "desc": "조정래 대하소설 『아리랑』의 원고와 시각자료를 전시한 문학관. 2003년 김제 벽골제 단지 안에 문을 열었다. 벽골제와 함께 둘러보기 좋다."},
    {"name": "아리랑문학마을", "city": "김제", "type": "문학관", "lat": 35.8100, "lon": 126.8300,
     "desc": "『아리랑』의 무대를 재현한 마을. 주재소, 면사무소, 우체국, 정미소, 하얼빈역 등으로 일제강점기 근대사를 배울 수 있다. 김제시 죽산면 화초로 180. 입장 무료(방문 전 확인)."},
    {"name": "김환태문학관·최북미술관", "city": "무주", "type": "문학관", "lat": 36.0070, "lon": 127.6610,
     "desc": "무주 반딧불전통공예문화촌 안에 평론가 김환태의 문학관과 조선 화가 최북의 미술관이 나란히 있다. 무주읍 최북로 15. 무료, 월요일 휴관(방문 전 확인)."},
    {"name": "운일암반일암", "city": "진안", "type": "관광지", "lat": 35.9700, "lon": 127.4300,
     "desc": "진안 주천면의 깊은 계곡으로 진안8경 중 하나. 기암괴석과 숲길, 무지개다리가 있다. 복선 작가의 소설 『시선』의 공간적 배경이기도 하다."},
    {"name": "마이산", "city": "진안", "type": "관광지", "lat": 35.7600, "lon": 127.4150,
     "desc": "말의 귀를 닮은 두 봉우리로 유명한 진안의 상징. 탑사의 돌탑과 함께 둘러보기 좋다."},
    {"name": "논개 생가", "city": "장수", "type": "생가", "lat": 35.7230, "lon": 127.5900,
     "desc": "임진왜란 때 진주성에서 왜장을 안고 순국한 의암 주논개가 태어난 장수 장계면 주촌마을에 복원한 생가와 민속마을."},
    {"name": "정읍사 공원", "city": "정읍", "type": "문화공간", "lat": 35.5650, "lon": 126.8550,
     "desc": "현재 전하는 유일한 백제 가요 「정읍사」를 기리는 공원. 행상 나간 남편을 기다리는 아내의 노래가 이 고장에서 나왔다."},
    {"name": "강천산", "city": "순창", "type": "관광지", "lat": 35.4050, "lon": 127.0650,
     "desc": "맑은 계곡과 단풍으로 유명한 순창의 대표 산. 가볍게 걷기 좋은 산책로가 있다."},
    {"name": "최명희문학관", "city": "전주", "type": "문학관", "lat": 35.8155, "lon": 127.1530},
    {"name": "완판본문화관", "city": "전주", "type": "문화공간", "lat": 35.8135, "lon": 127.1540},
    {"name": "혼불문학관", "city": "남원", "type": "문학관", "lat": 35.4560, "lon": 127.3550},
    {"name": "채만식문학관", "city": "군산", "type": "문학관", "lat": 35.9918, "lon": 126.7265},
    {"name": "군산 근대역사박물관", "city": "군산", "type": "관광지", "lat": 35.9890, "lon": 126.7110},
    {"name": "가람문학관", "city": "익산", "type": "문학관", "lat": 36.0700, "lon": 127.0870},
    {"name": "김용택 시인 생가", "city": "임실", "type": "생가", "lat": 35.5300, "lon": 127.2000},
    {"name": "석정문학관", "city": "부안", "type": "문학관", "lat": 35.7300, "lon": 126.7300},
    {"name": "미당시문학관", "city": "고창", "type": "문학관", "lat": 35.5200, "lon": 126.6000},
    {"name": "고창 무장읍성", "city": "고창", "type": "관광지", "lat": 35.4980, "lon": 126.5770,
     "desc": "조선 태종 17년(1417) 왜구를 막기 위해 쌓은 평지 읍성으로 국가 사적이다. 남문 진무루와 동헌, 객사가 남아 있고, "
             "1894년 동학농민혁명이 처음 봉기한 역사의 현장이기도 하다. 군기고 터에서 조선의 화약 무기 비격진천뢰 11점이 출토되었다. "
             "고창군 무장면 무장읍성길 45. 관람료·운영 정보는 방문 전 확인."},
    {"name": "상하농원", "city": "고창", "type": "관광지", "lat": 35.4420, "lon": 126.4720,
     "desc": "매일유업과 고창군이 만든 체험형 농촌 테마파크. 햄·빵·과일·치즈 공방, 소시지·쿠키 만들기 체험교실, "
             "미니돼지·양·젖소가 있는 동물농장이 있어 아이와 함께 가기 좋다. 고창 농가의 재료로 만든 먹거리를 맛보고 살 수 있다. "
             "고창군 상하면 상하농원길 11-23. 입장료·체험 예약은 방문 전 누리집 확인."},
    {"name": "선운사 풍천장어 거리", "city": "고창", "type": "먹거리", "lat": 35.5040, "lon": 126.5900,
     "desc": "선운사 입구(아산면 선운사로 일대)에 풍천장어 전문 식당이 모여 있다. 고창은 전국 민물장어 생산량의 30% 이상을 차지하는 "
             "제1의 민물장어 산지다. 장어구이에는 고창 복분자주를 곁들이는 것이 전통이다."},
    # 숙소
    {"name": "상하농원 파머스빌리지", "city": "고창", "type": "숙소", "lat": 35.4430, "lon": 126.4700,
     "desc": "상하농원 전경이 내려다보이는 언덕 위 친환경 팜스테이 호텔. 흙·벽돌·목재 등 자연 재료로 지었고, "
             "숙박객은 상하농원과 스파를 이용할 수 있다(혜택은 예약 시 확인). 가족 여행 숙소로 인기. 고창군 상하면 상하농원길 11-23."},
    {"name": "웰파크호텔 고창", "city": "고창", "type": "숙소", "lat": 35.4100, "lon": 126.7000,
     "desc": "고창읍 석정2로 173. 고창읍 쪽에 있어 고창황윤석도서관·고창읍성 일정과 잇기 좋은 숙소."},
    {"name": "선운산관광호텔", "city": "고창", "type": "숙소", "lat": 35.5030, "lon": 126.5880,
     "desc": "고창군 중촌길 21. 선운사·풍천장어 거리·미당시문학관 일정과 잇기 좋은 숙소."},
]

# ── 전북 작가 추천 도서 (지역 추천) ───────────────────────────────
# 책을 추천할 때 AI가 가장 먼저 소개하는 책들입니다.
BOOKS = [
    {"title": "나의 민원 일지", "author": "최현경", "hometown": "전북 전주",
     "about": "전주 출신 최현경 작가의 책. 아이를 키우며 살아가는 한 여성이 민원을 통해 세상과 부딪히는 이야기. "
              "억울함에서 시작된 말이 점점 힘을 갖고, 그 힘이 다시 관계를 흔드는 과정을 담았다. "
              "육아와 일상, 사회와 개인의 관계에 관심 있는 독자에게 추천.",
     "library": "전주시립도서관 꽃심"},
    {"title": "시선", "author": "복선", "hometown": "전북 전주",
     "about": "전주 출신 복선 작가의 소설. 서로를 본다고 생각하지만 실은 보고 싶은 것만 보는 사람들 사이의 간극을 그린다. "
              "직장을 잃은 중년 남자, 아내의 오십 년 일기를 발견한 노인, 혼자 야구장을 찾은 열두 살 소년, "
              "아버지의 빈소를 홀로 지키는 아들 등 다섯 사람의 이야기에 끝내 전하지 못한 말들이 조용히 흐른다. "
              "군산, 진안 운일암반일암 등 전북 곳곳이 공간적 배경이라, 책을 읽고 그 장소를 찾아가는 책길 여행에 잘 어울린다.",
     "library": "전주시립도서관 꽃심"},
    {"title": "새벽 네시, 나는 아스널을 기록한다", "author": "박영지·김세일", "hometown": "전북 전주",
     "about": "전주 출신 박영지·김세일 작가가 함께 쓴 축구 성장 에세이. 축구 경기를 보며 얻은 경험과 감정을 담아, "
              "축구를 사랑하는 마음이 한 사람의 삶에 어떤 영향을 주는지 따뜻하게 보여준다. 축구 팬, 성장 이야기를 좋아하는 독자에게 추천.",
     "library": "전주시립도서관 꽃심"},
]
# 세 권 모두 전주독서대전 '시민작가'들의 작품입니다.
for _b in BOOKS:
    _b["about"] = _b["about"] + " 전주독서대전 시민작가의 작품."

# ── 전북을 배경으로 한 책 (전북일보 '전북의 문학 명소' 연재 등 참고) ──────────
def _lb(city, title, author, kind, place, desc):
    return {"city": city, "title": title, "author": author, "kind": kind, "place": place, "desc": desc}

LIT_BOOKS = [
    _lb("남원", "혼불", "최명희", "대하소설", "사매면 노봉마을(혼불마을)·구 서도역·혼불문학관",
        "1930년대 말 남원 매안 이씨 종가를 지키는 여인들의 삶을 그린 작품. 강모가 만주로 떠나는 장면의 무대가 서도역이다."),
    _lb("남원", "춘향전", "작자 미상", "고전소설", "광한루원·춘향사당",
        "성춘향과 이몽룡의 사랑 이야기. 광한루원을 걸으며 읽기 좋은 남원의 대표 고전."),
    _lb("남원", "흥부전", "작자 미상", "고전소설", "남원 일대(배경지로 알려짐)",
        "착한 흥부와 욕심 많은 놀부 형제 이야기. 남원에서는 창극·가무악극으로도 자주 무대에 오른다."),
    _lb("남원", "달궁", "서정인", "소설", "지리산 달궁계곡",
        "지리산 달궁을 무대로 한 작품. 산내면 지리산 자락과 함께 읽기 좋다."),
    _lb("군산", "탁류", "채만식", "장편소설", "째보선창·근대역사박물관 앞 탁류 조형물·채만식문학관",
        "1930년대 군산 미두장 주변에서 몰락해 가는 정주사 일가와 딸 초봉의 비극. 군산 구불길 '탁류길'로 소설 속 장소를 걸을 수 있다."),
    _lb("군산", "갯들", "임영춘", "소설", "군산·김제·익산의 근대문화유산",
        "군산·김제·익산 들녘과 근대문화유산이 곳곳에 등장하는 작품."),
    _lb("김제", "아리랑", "조정래", "대하소설", "조정래 아리랑문학관(부량면)·징게맹갱 외에밋들",
        "김제 소작농 방영근이 빚 때문에 군산항에서 하와이행 배를 타는 장면 등, 일제강점기 김제·군산의 수탈사를 담은 대하소설."),
    _lb("김제", "숨은 꽃", "양귀자", "소설", "금산면 귀신사",
        "모악산 자락 귀신사를 배경으로 한 소설. 고즈넉한 절집을 찾아가 함께 읽기 좋다."),
    _lb("익산", "소라단 가는 길", "윤흥길", "연작소설", "소라공원 '소라단 가는 길 문학의 집'",
        "작가가 어린 시절 살았던 이리(익산)에서 겪은 한국전쟁과 이리역 폭격의 상처를 아이들의 눈으로 그렸다."),
    _lb("완주", "콩쥐팥쥐전", "작자 미상", "고전소설", "이서면 앵곡마을(배경지로 알려짐)",
        "착한 콩쥐와 심술궂은 팥쥐 이야기. 완주 이서면이 배경 마을로 알려져 있다."),
    _lb("완주", "화암사, 내 사랑", "안도현", "시", "경천면 화암사",
        "숲속 깊이 숨은 절 화암사를 노래한 시. 화암사 가는 길에 꺼내 읽기 좋다."),
    _lb("순창", "설공찬전", "채수", "고전소설", "순창",
        "조선 시대 최초의 금서로 알려진 소설로, 순창이 배경이다."),
    _lb("순창", "남부군", "이태", "수기·소설", "회문산 일대",
        "한국전쟁 전후 빨치산의 삶을 사실적으로 기록한 작품. 순창이 주요 무대로 꼽힌다."),
    _lb("순창", "들", "윤정모", "소설", "순창 들녘",
        "농민 운동사의 소설적 전형을 보여 준 작품으로, 순창을 바탕으로 했다."),
    _lb("임실", "섬진강", "김용택", "시집", "덕치면 진뫼마을·섬진강",
        "섬진강 시인 김용택의 대표 시집. 강을 따라 걸으며 읽기 좋은 책."),
    _lb("임실", "소리 공책의 비밀", "윤미숙", "동화", "강진면 필봉마을(필봉농악)",
        "임실필봉농악을 소재로 한 동화. 아이와 함께하는 책길에 추천."),
    _lb("진안", "사냥", "이병천", "소설", "진안 매사냥·지리산 자락",
        "진안 매사냥 전통이 담긴 소설로, 한국전쟁 전투 이면의 비극도 그린다."),
    _lb("고창", "녹두장군", "송기숙", "대하소설", "선운사 동불암지 마애여래좌상",
        "동학농민혁명을 그린 대하소설. 고창 선운사 마애불이 작품에 등장한다. 정읍·고창의 동학 유적과 함께 읽기 좋다."),
    _lb("정읍", "정읍사", "백제 여인(작자 미상)", "백제 가요", "정읍사 공원",
        "행상 나간 남편이 무사히 돌아오기를 비는 아내의 노래. 현재 전하는 유일한 백제 가요로 알려져 있다."),
    _lb("부안", "촛불", "신석정", "시집", "석정문학관",
        "부안이 낳은 '목가 시인' 신석정의 첫 시집. 석정문학관과 변산 바다를 함께 찾기 좋다."),
    _lb("전주", "당신에게, 전주", "이병천", "에세이", "한옥마을·전주 곳곳",
        "전주에서 나고 자란 소설가가 들려주는 전주의 역사·음식·골목 이야기. 전주 여행 전후에 읽기 좋은 책."),
    _lb("전주", "누가 무화과나무 꽃을 보았나요", "김저운", "소설집", "전주 남부시장",
        "수록작 「연(緣)」은 한옥마을이 관광지로 떠오르던 시기, 남부시장 안 작은 주막을 연 명창 모녀의 삶을 그린다."),
    _lb("무주", "안국사에서", "김남곤", "시", "적상산 안국사",
        "적상산 안국사 극락전의 풍경이 스민 시. 적상산 단풍길과 함께."),
]

# 도서관 공식 누리집 (확인된 주소만. 개별 누리집을 찾지 못한 곳은 시·군청 누리집)
LIBRARY_URLS = {
    "연화정도서관": ("전주시립도서관 누리집", "https://lib.jeonju.go.kr"),
    "전주시립도서관 꽃심": ("전주시립도서관 누리집", "https://lib.jeonju.go.kr"),
    "고창황윤석도서관": ("고창황윤석도서관 누리집", "https://www.gochang.go.kr/library/"),
    "군산 금강도서관": ("군산시청 누리집", "https://www.gunsan.go.kr"),
    "남원어울림도서관": ("남원시 공공도서관 누리집", "https://www.namwon.go.kr/lib/"),
    "익산 금마도서관 (한옥도서관)": ("익산시 통합도서관 누리집", "https://lib.iksan.go.kr"),
    "정읍시립중앙도서관": ("정읍시청 누리집", "https://www.jeongeup.go.kr"),
    "무주형설지공도서관": ("무주형설지공도서관 누리집", "https://library.muju.go.kr/main/"),
    "삼례책마을": ("삼례책마을 누리집", "http://www.koreabookcity.com"),
}

# 도서관 일러스트 (사진 저작권 보호를 위해 직접 그린 SVG 그림. 실제 건물과 세부 모습은 다를 수 있음)
LIBRARY_ART = {
    '연화정도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F7F3EA"/><rect y="170" width="480" height="130" fill="#7FA79A"/><rect y="0" width="480" height="170" fill="#F3E9D2"/><circle cx="400" cy="60" r="26" fill="#E0B062" opacity=".85"/><rect x="150" y="150" width="190" height="22" fill="#A0612A"/><rect x="160" y="170" width="7" height="34" fill="#1F2E25"/><rect x="194" y="170" width="7" height="34" fill="#1F2E25"/><rect x="228" y="170" width="7" height="34" fill="#1F2E25"/><rect x="262" y="170" width="7" height="34" fill="#1F2E25"/><rect x="296" y="170" width="7" height="34" fill="#1F2E25"/><rect x="330" y="170" width="7" height="34" fill="#1F2E25"/><rect x="165" y="100" width="160" height="50" fill="#F7F3EA"/><rect x="168" y="100" width="6" height="50" fill="#A0612A"/><rect x="200" y="100" width="6" height="50" fill="#A0612A"/><rect x="232" y="100" width="6" height="50" fill="#A0612A"/><rect x="264" y="100" width="6" height="50" fill="#A0612A"/><rect x="296" y="100" width="6" height="50" fill="#A0612A"/><rect x="328" y="100" width="6" height="50" fill="#A0612A"/><rect x="180" y="110" width="18" height="30" fill="#C9B48C"/><rect x="212" y="110" width="18" height="30" fill="#C9B48C"/><rect x="244" y="110" width="18" height="30" fill="#C9B48C"/><rect x="276" y="110" width="18" height="30" fill="#C9B48C"/><rect x="308" y="110" width="18" height="30" fill="#C9B48C"/><path d="M142,102 Q154,98 168,76 L322,76 Q336,98 348,102 Q245.0,92 142,102Z" fill="#1F2E25"/><rect x="174" y="68" width="142" height="9" rx="3" fill="#1F2E25"/><path d="M0,200 L150,190" stroke="#A0612A" stroke-width="8"/><ellipse cx="60" cy="240" rx="26" ry="11.700000000000001" fill="#3E6B4E"/><path d="M60,240 L75.6,232.2" stroke="#2C5038" stroke-width="2"/><ellipse cx="110" cy="265" rx="20" ry="9.0" fill="#3E6B4E"/><path d="M110,265 L122.0,259.0" stroke="#2C5038" stroke-width="2"/><ellipse cx="300" cy="250" rx="24" ry="10.8" fill="#3E6B4E"/><path d="M300,250 L314.4,242.8" stroke="#2C5038" stroke-width="2"/><ellipse cx="380" cy="230" rx="30" ry="13.5" fill="#3E6B4E"/><path d="M380,230 L398.0,221.0" stroke="#2C5038" stroke-width="2"/><ellipse cx="440" cy="270" rx="22" ry="9.9" fill="#3E6B4E"/><path d="M440,270 L453.2,263.4" stroke="#2C5038" stroke-width="2"/><ellipse cx="230" cy="280" rx="18" ry="8.1" fill="#3E6B4E"/><path d="M230,280 L240.8,274.6" stroke="#2C5038" stroke-width="2"/><ellipse cx="30" cy="285" rx="16" ry="7.2" fill="#3E6B4E"/><path d="M30,285 L39.6,280.2" stroke="#2C5038" stroke-width="2"/><path d="M95,228 q-8,-16 0,-26 q8,10 0,26z M95,228 q-16,-8 -14,-20 q10,4 14,20z M95,228 q16,-8 14,-20 q-10,4 -14,20z" fill="#E8A0A8"/><path d="M395,212 q-8,-16 0,-26 q8,10 0,26z M395,212 q-16,-8 -14,-20 q10,4 14,20z M395,212 q16,-8 14,-20 q-10,4 -14,20z" fill="#E8A0A8"/><path d="M318,236 q-8,-16 0,-26 q8,10 0,26z M318,236 q-16,-8 -14,-20 q10,4 14,20z M318,236 q16,-8 14,-20 q-10,4 -14,20z" fill="#E8A0A8"/></svg>',
    '전주시립도서관 꽃심': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><rect y="230" width="480" height="70" fill="#9DBB8E"/><rect x="110" y="70" width="260" height="165" rx="6" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><rect x="110" y="70" width="260" height="20" fill="#2F4A3A"/><rect x="126" y="102" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="174" y="102" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="222" y="102" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="270" y="102" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="318" y="102" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="126" y="144" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="174" y="144" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="222" y="144" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="270" y="144" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="318" y="144" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="126" y="186" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="174" y="186" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="222" y="186" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="270" y="186" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="318" y="186" width="38" height="30" rx="3" fill="#BFD6CF"/><rect x="218" y="190" width="44" height="45" fill="#A0612A"/><circle cx="254.0" cy="48.0" r="10" fill="#E8A0A8"/><circle cx="247.0" cy="60.1" r="10" fill="#E8A0A8"/><circle cx="233.0" cy="60.1" r="10" fill="#E8A0A8"/><circle cx="226.0" cy="48.0" r="10" fill="#E8A0A8"/><circle cx="233.0" cy="35.9" r="10" fill="#E8A0A8"/><circle cx="247.0" cy="35.9" r="10" fill="#E8A0A8"/><circle cx="240" cy="48" r="9" fill="#E0B062"/><rect x="51" y="190" width="8" height="45" fill="#A0612A"/><circle cx="55" cy="175" r="30" fill="#4E7A5A"/><rect x="416" y="190" width="8" height="45" fill="#A0612A"/><circle cx="420" cy="175" r="30" fill="#4E7A5A"/><rect x="300" y="236" width="22" height="16" fill="#E0B062"/><rect x="326" y="240" width="18" height="12" fill="#E8A0A8"/></svg>',
    '고창황윤석도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#EAF0F2"/><rect y="225" width="480" height="75" fill="#A9C39A"/><path d="M20,130 L460,130 L440,95 L40,95Z" fill="#1F2E25"/><rect x="40" y="130" width="400" height="95" fill="#D9B98A"/><rect x="46" y="130" width="8" height="95" fill="#A0612A"/><rect x="76" y="130" width="8" height="95" fill="#A0612A"/><rect x="106" y="130" width="8" height="95" fill="#A0612A"/><rect x="136" y="130" width="8" height="95" fill="#A0612A"/><rect x="166" y="130" width="8" height="95" fill="#A0612A"/><rect x="196" y="130" width="8" height="95" fill="#A0612A"/><rect x="226" y="130" width="8" height="95" fill="#A0612A"/><rect x="256" y="130" width="8" height="95" fill="#A0612A"/><rect x="286" y="130" width="8" height="95" fill="#A0612A"/><rect x="316" y="130" width="8" height="95" fill="#A0612A"/><rect x="346" y="130" width="8" height="95" fill="#A0612A"/><rect x="376" y="130" width="8" height="95" fill="#A0612A"/><rect x="406" y="130" width="8" height="95" fill="#A0612A"/><rect x="436" y="130" width="8" height="95" fill="#A0612A"/><rect x="56" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="86" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="116" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="146" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="176" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="206" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="236" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="266" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="296" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="326" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="356" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="386" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="416" y="148" width="18" height="60" fill="#F6E7C4" opacity=".9"/><rect x="20" y="222" width="440" height="8" fill="#EDE6D6"/><circle cx="80" cy="50" r="22" fill="#E0B062" opacity=".8"/></svg>',
    '익산 금마도서관 (한옥도서관)': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><rect y="235" width="480" height="65" fill="#B8CBA4"/><rect x="360.0" y="200" width="70" height="6" fill="#8D8A80"/><rect x="368.0" y="206" width="54" height="18" fill="#A9A59A"/><rect x="364.5" y="176" width="61" height="6" fill="#8D8A80"/><rect x="372.5" y="182" width="45" height="18" fill="#A9A59A"/><rect x="369.0" y="152" width="52" height="6" fill="#8D8A80"/><rect x="377.0" y="158" width="36" height="18" fill="#A9A59A"/><rect x="373.5" y="128" width="43" height="6" fill="#8D8A80"/><rect x="381.5" y="134" width="27" height="18" fill="#A9A59A"/><rect x="378.0" y="104" width="34" height="6" fill="#8D8A80"/><rect x="386.0" y="110" width="18" height="18" fill="#A9A59A"/><rect x="382.5" y="80" width="25" height="6" fill="#8D8A80"/><rect x="390.5" y="86" width="9" height="18" fill="#A9A59A"/><rect x="392" y="56" width="6" height="24" fill="#8D8A80"/><rect x="60" y="150" width="270" height="85" fill="#F7F3EA"/><rect x="62" y="150" width="7" height="85" fill="#A0612A"/><rect x="106" y="150" width="7" height="85" fill="#A0612A"/><rect x="150" y="150" width="7" height="85" fill="#A0612A"/><rect x="194" y="150" width="7" height="85" fill="#A0612A"/><rect x="238" y="150" width="7" height="85" fill="#A0612A"/><rect x="282" y="150" width="7" height="85" fill="#A0612A"/><rect x="326" y="150" width="7" height="85" fill="#A0612A"/><rect x="78" y="165" width="22" height="50" fill="#C9B48C"/><rect x="122" y="165" width="22" height="50" fill="#C9B48C"/><rect x="166" y="165" width="22" height="50" fill="#C9B48C"/><rect x="210" y="165" width="22" height="50" fill="#C9B48C"/><rect x="254" y="165" width="22" height="50" fill="#C9B48C"/><rect x="298" y="165" width="22" height="50" fill="#C9B48C"/><path d="M32,152 Q44,148 58,114 L332,114 Q346,148 358,152 Q195.0,142 32,152Z" fill="#1F2E25"/><rect x="64" y="106" width="262" height="9" rx="3" fill="#1F2E25"/><rect x="40" y="228" width="310" height="10" fill="#8D8A80"/></svg>',
    '삼례책마을': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><rect y="230" width="480" height="70" fill="#C7B796"/><path d="M80,110 L240,50 L400,110Z" fill="#6E4B32"/><rect x="90" y="110" width="300" height="120" fill="#B5643C"/><rect x="92" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="122" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="152" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="182" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="212" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="242" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="272" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="302" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="332" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="362" y="112" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="107" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="137" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="167" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="197" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="227" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="257" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="287" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="317" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="347" y="132" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="92" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="122" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="152" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="182" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="212" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="242" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="272" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="302" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="332" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="362" y="152" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="107" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="137" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="167" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="197" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="227" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="257" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="287" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="317" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="347" y="172" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="92" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="122" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="152" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="182" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="212" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="242" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="272" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="302" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="332" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="362" y="192" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="107" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="137" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="167" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="197" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="227" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="257" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="287" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="317" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="347" y="212" width="26" height="16" fill="none" stroke="#9A4F2C" stroke-width="1.5"/><rect x="200" y="140" width="80" height="90" fill="#1F2E25"/><rect x="206" y="150" width="14" height="30" fill="#E0B062"/><rect x="224" y="150" width="14" height="30" fill="#2F4A3A"/><rect x="242" y="150" width="14" height="30" fill="#A0612A"/><rect x="260" y="150" width="14" height="30" fill="#7FA79A"/><rect x="206" y="186" width="14" height="30" fill="#E8A0A8"/><rect x="224" y="186" width="14" height="30" fill="#E0B062"/><rect x="242" y="186" width="14" height="30" fill="#2F4A3A"/><rect x="260" y="186" width="14" height="30" fill="#A0612A"/><text x="240" y="100" font-family="sans-serif" font-size="20" font-weight="700" fill="#F7F3EA" text-anchor="middle">BOOK</text><rect y="262" width="480" height="5" fill="#1F2E25"/><rect x="0" y="256" width="10" height="16" fill="#A0612A"/><rect x="24" y="256" width="10" height="16" fill="#A0612A"/><rect x="48" y="256" width="10" height="16" fill="#A0612A"/><rect x="72" y="256" width="10" height="16" fill="#A0612A"/><rect x="96" y="256" width="10" height="16" fill="#A0612A"/><rect x="120" y="256" width="10" height="16" fill="#A0612A"/><rect x="144" y="256" width="10" height="16" fill="#A0612A"/><rect x="168" y="256" width="10" height="16" fill="#A0612A"/><rect x="192" y="256" width="10" height="16" fill="#A0612A"/><rect x="216" y="256" width="10" height="16" fill="#A0612A"/><rect x="240" y="256" width="10" height="16" fill="#A0612A"/><rect x="264" y="256" width="10" height="16" fill="#A0612A"/><rect x="288" y="256" width="10" height="16" fill="#A0612A"/><rect x="312" y="256" width="10" height="16" fill="#A0612A"/><rect x="336" y="256" width="10" height="16" fill="#A0612A"/><rect x="360" y="256" width="10" height="16" fill="#A0612A"/><rect x="384" y="256" width="10" height="16" fill="#A0612A"/><rect x="408" y="256" width="10" height="16" fill="#A0612A"/><rect x="432" y="256" width="10" height="16" fill="#A0612A"/><rect x="456" y="256" width="10" height="16" fill="#A0612A"/></svg>',
    '무주형설지공도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#16241C"/><path d="M0,190 L90,110 L170,170 L260,90 L360,165 L480,100 L480,300 L0,300Z" fill="#24372C"/><rect y="235" width="480" height="65" fill="#1B2A21"/><rect x="140" y="140" width="200" height="98" fill="#3B5446"/><rect x="130" y="128" width="220" height="14" fill="#55705E"/><rect x="154" y="156" width="26" height="26" fill="#E0B062"/><rect x="192" y="156" width="26" height="26" fill="#E0B062"/><rect x="230" y="156" width="26" height="26" fill="#E0B062"/><rect x="268" y="156" width="26" height="26" fill="#E0B062"/><rect x="306" y="156" width="26" height="26" fill="#E0B062"/><rect x="154" y="194" width="26" height="26" fill="#E0B062"/><rect x="192" y="194" width="26" height="26" fill="#E0B062"/><rect x="230" y="194" width="26" height="26" fill="#E0B062"/><rect x="268" y="194" width="26" height="26" fill="#E0B062"/><rect x="306" y="194" width="26" height="26" fill="#E0B062"/><circle cx="400" cy="55" r="20" fill="#F7F3EA"/><circle cx="410" cy="50" r="18" fill="#16241C"/><circle cx="175" cy="58" r="6" fill="#F4E27A" opacity=".25"/><circle cx="175" cy="58" r="2.6" fill="#FFF3A0"/><circle cx="212" cy="186" r="6" fill="#F4E27A" opacity=".25"/><circle cx="212" cy="186" r="2.6" fill="#FFF3A0"/><circle cx="34" cy="38" r="6" fill="#F4E27A" opacity=".25"/><circle cx="34" cy="38" r="2.6" fill="#FFF3A0"/><circle cx="430" cy="157" r="6" fill="#F4E27A" opacity=".25"/><circle cx="430" cy="157" r="2.6" fill="#FFF3A0"/><circle cx="58" cy="113" r="6" fill="#F4E27A" opacity=".25"/><circle cx="58" cy="113" r="2.6" fill="#FFF3A0"/><circle cx="308" cy="34" r="6" fill="#F4E27A" opacity=".25"/><circle cx="308" cy="34" r="2.6" fill="#FFF3A0"/><circle cx="269" cy="74" r="6" fill="#F4E27A" opacity=".25"/><circle cx="269" cy="74" r="2.6" fill="#FFF3A0"/><circle cx="29" cy="42" r="6" fill="#F4E27A" opacity=".25"/><circle cx="29" cy="42" r="2.6" fill="#FFF3A0"/><circle cx="232" cy="127" r="6" fill="#F4E27A" opacity=".25"/><circle cx="232" cy="127" r="2.6" fill="#FFF3A0"/><circle cx="45" cy="81" r="6" fill="#F4E27A" opacity=".25"/><circle cx="45" cy="81" r="2.6" fill="#FFF3A0"/><circle cx="56" cy="161" r="6" fill="#F4E27A" opacity=".25"/><circle cx="56" cy="161" r="2.6" fill="#FFF3A0"/><circle cx="227" cy="35" r="6" fill="#F4E27A" opacity=".25"/><circle cx="227" cy="35" r="2.6" fill="#FFF3A0"/><circle cx="433" cy="164" r="6" fill="#F4E27A" opacity=".25"/><circle cx="433" cy="164" r="2.6" fill="#FFF3A0"/><circle cx="73" cy="77" r="6" fill="#F4E27A" opacity=".25"/><circle cx="73" cy="77" r="2.6" fill="#FFF3A0"/><circle cx="332" cy="180" r="6" fill="#F4E27A" opacity=".25"/><circle cx="332" cy="180" r="2.6" fill="#FFF3A0"/><circle cx="308" cy="35" r="6" fill="#F4E27A" opacity=".25"/><circle cx="308" cy="35" r="2.6" fill="#FFF3A0"/><circle cx="305" cy="169" r="6" fill="#F4E27A" opacity=".25"/><circle cx="305" cy="169" r="2.6" fill="#FFF3A0"/><circle cx="213" cy="32" r="6" fill="#F4E27A" opacity=".25"/><circle cx="213" cy="32" r="2.6" fill="#FFF3A0"/><circle cx="123" cy="31" r="6" fill="#F4E27A" opacity=".25"/><circle cx="123" cy="31" r="2.6" fill="#FFF3A0"/><circle cx="295" cy="54" r="6" fill="#F4E27A" opacity=".25"/><circle cx="295" cy="54" r="2.6" fill="#FFF3A0"/><circle cx="158" cy="127" r="6" fill="#F4E27A" opacity=".25"/><circle cx="158" cy="127" r="2.6" fill="#FFF3A0"/><circle cx="83" cy="158" r="6" fill="#F4E27A" opacity=".25"/><circle cx="83" cy="158" r="2.6" fill="#FFF3A0"/><circle cx="70" cy="166" r="6" fill="#F4E27A" opacity=".25"/><circle cx="70" cy="166" r="2.6" fill="#FFF3A0"/><circle cx="167" cy="163" r="6" fill="#F4E27A" opacity=".25"/><circle cx="167" cy="163" r="2.6" fill="#FFF3A0"/><circle cx="427" cy="194" r="6" fill="#F4E27A" opacity=".25"/><circle cx="427" cy="194" r="2.6" fill="#FFF3A0"/><circle cx="102" cy="46" r="6" fill="#F4E27A" opacity=".25"/><circle cx="102" cy="46" r="2.6" fill="#FFF3A0"/></svg>',
    '군산 금강도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><circle cx="80" cy="60" r="24" fill="#E0B062" opacity=".85"/><rect y="210" width="480" height="90" fill="#6F98A8"/><path d="M20,240 q12,-6 24,0 q12,6 24,0" stroke="#D9E7EC" stroke-width="3" fill="none"/><path d="M115,265 q12,-6 24,0 q12,6 24,0" stroke="#D9E7EC" stroke-width="3" fill="none"/><path d="M210,240 q12,-6 24,0 q12,6 24,0" stroke="#D9E7EC" stroke-width="3" fill="none"/><path d="M305,265 q12,-6 24,0 q12,6 24,0" stroke="#D9E7EC" stroke-width="3" fill="none"/><path d="M400,240 q12,-6 24,0 q12,6 24,0" stroke="#D9E7EC" stroke-width="3" fill="none"/><rect y="196" width="480" height="16" fill="#9DBB8E"/><path d="M150,90 L380,70 L380,200 L150,200Z" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><path d="M140,92 L392,68 L392,80 L140,104Z" fill="#2F4A3A"/><rect x="166" y="118" width="30" height="28" fill="#BFD6CF"/><rect x="166" y="156" width="30" height="28" fill="#BFD6CF"/><rect x="208" y="118" width="30" height="28" fill="#BFD6CF"/><rect x="208" y="156" width="30" height="28" fill="#BFD6CF"/><rect x="250" y="118" width="30" height="28" fill="#BFD6CF"/><rect x="250" y="156" width="30" height="28" fill="#BFD6CF"/><rect x="292" y="118" width="30" height="28" fill="#BFD6CF"/><rect x="292" y="156" width="30" height="28" fill="#BFD6CF"/><rect x="334" y="118" width="30" height="28" fill="#BFD6CF"/><rect x="334" y="156" width="30" height="28" fill="#BFD6CF"/><rect x="250" y="168" width="34" height="32" fill="#A0612A"/><path d="M60,262 L120,262 L110,276 L70,276Z" fill="#A0612A"/><rect x="88" y="236" width="3" height="26" fill="#1F2E25"/><path d="M91,238 L110,258 L91,258Z" fill="#F7F3EA"/><path d="M300,40 q6,-6 12,0 q6,-6 12,0" stroke="#1F2E25" stroke-width="2.5" fill="none"/><path d="M330,52 q6,-6 12,0 q6,-6 12,0" stroke="#1F2E25" stroke-width="2.5" fill="none"/><path d="M420,30 q6,-6 12,0 q6,-6 12,0" stroke="#1F2E25" stroke-width="2.5" fill="none"/></svg>',
    '남원어울림도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><path d="M0,170 L70,110 L150,150 L230,90 L320,140 L400,100 L480,150 L480,300 L0,300Z" fill="#9DB79A"/><path d="M0,200 L90,150 L180,190 L280,140 L380,185 L480,160 L480,300 L0,300Z" fill="#7E9F7E"/><rect y="240" width="480" height="60" fill="#B9CBA6"/><rect x="170" y="70" width="150" height="172" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><rect x="170" y="70" width="150" height="4" fill="#2F4A3A"/><rect x="184" y="84" width="34" height="24" fill="#BFD6CF"/><rect x="228" y="84" width="34" height="24" fill="#BFD6CF"/><rect x="272" y="84" width="34" height="24" fill="#BFD6CF"/><rect x="170" y="113" width="150" height="4" fill="#2F4A3A"/><rect x="184" y="127" width="34" height="24" fill="#BFD6CF"/><rect x="228" y="127" width="34" height="24" fill="#BFD6CF"/><rect x="272" y="127" width="34" height="24" fill="#BFD6CF"/><rect x="170" y="156" width="150" height="4" fill="#2F4A3A"/><rect x="184" y="170" width="34" height="24" fill="#BFD6CF"/><rect x="228" y="170" width="34" height="24" fill="#BFD6CF"/><rect x="272" y="170" width="34" height="24" fill="#BFD6CF"/><rect x="170" y="199" width="150" height="4" fill="#2F4A3A"/><rect x="184" y="213" width="34" height="24" fill="#BFD6CF"/><rect x="228" y="213" width="34" height="24" fill="#BFD6CF"/><rect x="272" y="213" width="34" height="24" fill="#BFD6CF"/><rect x="228" y="212" width="34" height="30" fill="#A0612A"/><rect x="112" y="205" width="6" height="36" fill="#A0612A"/><circle cx="115" cy="195" r="22" fill="#E8A0A8"/><circle cx="127" cy="186" r="12" fill="#F0B9BF"/><rect x="367" y="205" width="6" height="36" fill="#A0612A"/><circle cx="370" cy="195" r="22" fill="#E8A0A8"/><circle cx="382" cy="186" r="12" fill="#F0B9BF"/><circle cx="400" cy="50" r="20" fill="#E0B062" opacity=".85"/></svg>',
    '부안군립도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F2DCC0"/><rect width="480" height="300" fill="#F2DCC0"/><circle cx="380" cy="120" r="34" fill="#E89B5C"/><rect y="160" width="480" height="140" fill="#5F8FA0"/><rect x="300" y="170" width="110" height="4" fill="#F2C08A" opacity=".7"/><rect x="314" y="186" width="90" height="4" fill="#F2C08A" opacity=".7"/><rect x="328" y="202" width="70" height="4" fill="#F2C08A" opacity=".7"/><rect x="342" y="218" width="50" height="4" fill="#F2C08A" opacity=".7"/><rect x="0" y="120" width="150" height="14" fill="#8A6A4F"/><rect x="0" y="134" width="144" height="14" fill="#A07D5E"/><rect x="0" y="148" width="138" height="14" fill="#7A5C44"/><rect x="0" y="162" width="132" height="14" fill="#8A6A4F"/><rect x="0" y="176" width="126" height="14" fill="#A07D5E"/><rect x="0" y="190" width="120" height="14" fill="#7A5C44"/><rect x="0" y="204" width="114" height="14" fill="#8A6A4F"/><rect y="230" width="480" height="70" fill="#C9B793"/><rect x="170" y="140" width="160" height="92" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><path d="M160,142 L250,110 L340,142Z" fill="#2F4A3A"/><rect x="184" y="160" width="24" height="26" fill="#BFD6CF"/><rect x="220" y="160" width="24" height="26" fill="#BFD6CF"/><rect x="256" y="160" width="24" height="26" fill="#BFD6CF"/><rect x="292" y="160" width="24" height="26" fill="#BFD6CF"/><rect x="234" y="198" width="32" height="34" fill="#A0612A"/></svg>',
    '정읍시립중앙도서관': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><path d="M0,180 L110,100 L220,170 L330,90 L480,170 L480,300 L0,300Z" fill="#C46A3C" opacity=".55"/><rect y="235" width="480" height="65" fill="#B9A77E"/><rect x="150" y="66" width="180" height="172" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><rect x="150" y="66" width="180" height="16" fill="#2F4A3A"/><rect x="164" y="94" width="30" height="22" fill="#BFD6CF"/><rect x="204" y="94" width="30" height="22" fill="#BFD6CF"/><rect x="244" y="94" width="30" height="22" fill="#BFD6CF"/><rect x="284" y="94" width="30" height="22" fill="#BFD6CF"/><rect x="164" y="128" width="30" height="22" fill="#BFD6CF"/><rect x="204" y="128" width="30" height="22" fill="#BFD6CF"/><rect x="244" y="128" width="30" height="22" fill="#BFD6CF"/><rect x="284" y="128" width="30" height="22" fill="#BFD6CF"/><rect x="164" y="162" width="30" height="22" fill="#BFD6CF"/><rect x="204" y="162" width="30" height="22" fill="#BFD6CF"/><rect x="244" y="162" width="30" height="22" fill="#BFD6CF"/><rect x="284" y="162" width="30" height="22" fill="#BFD6CF"/><rect x="164" y="196" width="30" height="22" fill="#BFD6CF"/><rect x="204" y="196" width="30" height="22" fill="#BFD6CF"/><rect x="244" y="196" width="30" height="22" fill="#BFD6CF"/><rect x="284" y="196" width="30" height="22" fill="#BFD6CF"/><rect x="222" y="206" width="36" height="32" fill="#A0612A"/><rect x="67" y="200" width="6" height="40" fill="#A0612A"/><circle cx="70" cy="186" r="26" fill="#C8432B"/><rect x="107" y="200" width="6" height="40" fill="#A0612A"/><circle cx="110" cy="186" r="26" fill="#E0862F"/><rect x="377" y="200" width="6" height="40" fill="#A0612A"/><circle cx="380" cy="186" r="26" fill="#D9572E"/><rect x="422" y="200" width="6" height="40" fill="#A0612A"/><circle cx="425" cy="186" r="26" fill="#E8A23A"/><path d="M141,277 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M298,248 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M209,278 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M262,280 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M317,244 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M330,240 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M448,270 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M152,275 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M139,252 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M387,270 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M296,275 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M263,265 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M347,249 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/><path d="M138,280 l4,-8 l4,8 l-4,-3z" fill="#D9572E"/></svg>',
}

# ── 지역 특산물 ─────────────────────────────────────────
SPECIALTIES = [
    {"name": "풍천장어", "city": "고창",
     "desc": "바닷물과 민물이 만나는 곳을 옛말로 '풍천'이라 하며, 선운사 어귀 인천강(주진천) 하구 일대의 장어를 풍천장어라 부른다. "
             "숯불구이로 먹는 것이 대표적이며, 선운사 입구에 장어 전문 식당이 모여 있다.",
     "book": "고창의 판소리 이론가 신재효가 정리한 「토별가」(토끼전)에 병든 용왕에게 풍천장어를 올리는 대목이 나온다. "
             "선운사 길가에는 서정주의 시 「선운사 동구」 시비가 있어, 장어 한 끼와 문학 산책을 함께 즐길 수 있다."},
    {"name": "복분자", "city": "고창",
     "desc": "고창을 대표하는 특산물. 복분자주는 기름진 장어와 궁합이 좋아 장어집 어디서나 판다. 복분자 라테·에이드 같은 카페 메뉴도 많다. "
             "매년 여름 선운산도립공원 일대에서 '복분자와 수박 축제'가 열린다(일정은 해마다 확인).",
     "book": ""},
]

# ── 전북의 대표 영화제 ─────────────────────────────────────
FILM_FESTIVALS = [
    {"name": "전주국제영화제 (JIFF)", "city": "전주",
     "date_2026": "제27회 · 2026년 4월 29일 ~ 5월 8일", "status": "종료 (아카이브)",
     "desc": "2000년에 시작한 독립·대안영화 중심의 국제영화제. 2026년에는 54개국 237편을 상영했고, 전주 영화의거리를 중심으로 "
             "골목상영 같은 시민 참여 프로그램이 열렸다. 매년 봄에 열린다.",
     "nearby": ["전주 영화의거리", "최명희문학관", "완판본문화관", "연화정도서관"]},
    {"name": "무주산골영화제", "city": "무주",
     "date_2026": "제14회 · 2026년 6월 4일 ~ 8일", "status": "종료 (아카이브)",
     "desc": "'자연, 휴식, 영화'를 내건 초여름 휴양형 영화제. 덕유산과 무주 등나무운동장 같은 야외에서 영화와 음악 공연을 즐긴다. "
             "2026년에는 27개국 90편을 상영했다. 밤의 덕유산은 추우니 돗자리와 겉옷을 챙기면 좋다.",
     "nearby": ["김환태문학관·최북미술관", "무주형설지공도서관", "무주 산골영화관"]},
]

# ── 작은영화관 (전북 '작은 공간' 정책으로 생긴 군 단위 영화관) ─────────
CINEMAS = [
    {"name": "한누리시네마", "city": "장수", "note": "전국 최초의 작은영화관. 영화를 보려면 전주까지 가야 했던 장수 주민들의 문화 거점이 되었다."},
    {"name": "산골영화관", "city": "무주", "note": "무주읍 예체문화관 2층, 2개관. 최신 개봉작과 무주산골영화제 기간 독립영화를 상영한다."},
    {"name": "마이골 작은영화관", "city": "진안", "note": "마이산의 고장 진안의 작은영화관."},
    {"name": "동리시네마", "city": "고창", "note": "2014년 개관, 2개관 89석. 고창문화관광재단이 운영하며 카페 분위기 휴게공간이 있다."},
    {"name": "마실시네마", "city": "부안", "note": "부안의 작은영화관."},
    {"name": "천재의 공간 영화산책", "city": "순창", "note": "순창의 작은영화관."},
    {"name": "지평선시네마", "city": "김제", "note": "김제의 작은영화관. 99석 규모로 문을 열어 큰 사랑을 받았다."},
    {"name": "휴시네마", "city": "완주", "note": "완주의 작은영화관."},
]

# ── CHAPTER 04. 지역 맛집 (지역 주민·이용자 추천) ─────────────────
# address가 빈 곳은 아직 주소를 확인하지 못한 곳입니다. 확인되면 채워 주세요.
def _r(city, name, near, address, menu, src="소개"):
    return {"city": city, "name": name, "near": near, "address": address, "menu": menu, "src": src}

# src: "주민 추천" = 지역 주민(제작자)이 직접 추천한 곳 / "소개" = 한국관광공사·언론 등에 소개된 곳
RESTAURANTS = [
    # 전주
    _r("전주", "진미집 본점", "중앙시장·노송동 (오원집과 쌍벽)", "전북 전주시 완산구 노송여울2길 106", "연탄 돼지불고기, 김밥쌈, 닭똥집", "주민 추천"),
    _r("전주", "풍년제과 본점", "전동성당·한옥마을 입구", "전북 전주시 완산구 팔달로 141", "수제 초코파이, 붓세, 전병 (초코파이 만들기 체험)", "주민 추천"),
    _r("전주", "수하락", "경원동 (한옥마을·객사 사이)", "전북 전주시 완산구 경원동1가 76-7", "카페", "주민 추천"),
    _r("전주", "베테랑칼국수", "한옥마을", "전북 전주시 완산구 경기전길 135", "칼국수, 쫄면, 만두"),
    _r("전주", "가족회관", "전라감영", "전북 전주시 완산구 전라감영5길 17", "전주비빔밥, 육회비빔밥"),
    _r("전주", "삼백집 본점", "객사·영화의거리", "전북 전주시 완산구 전주객사2길 22", "콩나물국밥, 한우선지온반"),
    _r("전주", "한국집", "한옥마을", "전북 전주시 완산구 어진길 119", "전주비빔밥, 육전"),
    _r("전주", "원조진안흑돼지", "우아동", "전북 전주시 덕진구 정언신로 173-1", "흑돼지 짜글이, 목살"),
    # 군산
    _r("군산", "일흥옥", "월명동 콩나물국밥 거리 (1975년~, 백년가게)", "전북 군산시 구영7길 25", "군산식 토렴 콩나물국밥, 모주", "주민 추천"),
    _r("군산", "이성당", "근대역사문화거리", "전북 군산시 중앙로 177", "단팥빵, 야채빵"),
    _r("군산", "복성루", "월명동", "전북 군산시 월명로 382", "짬뽕, 물짜장"),
    _r("군산", "한일옥", "초원사진관 맞은편", "전북 군산시 구영3길 63", "소고기무국, 육회비빔밥"),
    _r("군산", "빈해원", "백년광장", "전북 군산시 동령길 57", "짬뽕, 탕수육"),
    _r("군산", "지린성", "미원동", "전북 군산시 미원로 87", "고추짜장, 고추짬뽕"),
    # 익산
    _r("익산", "진미식당", "황등시장 (백년가게)", "전북 익산시 황등면 황등로 158", "토렴 육회비빔밥, 선짓국"),
    _r("익산", "한일식당", "황등시장", "전북 익산시 황등면 황등로 106", "황등비빔밥"),
    _r("익산", "웅포식당", "웅포 금강변", "전북 익산시 웅포면 철새로 145-1", "우어회(향토음식)"),
    _r("익산", "원조미륵산순두부", "미륵사지", "전북 익산시 금마면 미륵사지로 397", "순두부찌개, 생두부"),
    _r("익산", "다가포가든", "만석동", "전북 익산시 현영길 40-28", "연탄 갈매기살, 김치찌개"),
    # 정읍
    _r("정읍", "명인관", "내장산", "전북 정읍시 내장산로 941-13", "산채정식, 단풍미락정식"),
    _r("정읍", "한국관", "내장산", "전북 정읍시 내장산로 920", "산채정식, 더덕불고기정식"),
    _r("정읍", "대일정", "태인면", "전북 정읍시 태인면 수학정석길 3", "참게장정식, 떡갈비"),
    _r("정읍", "비원한정식", "시외버스터미널 인근", "전북 정읍시 서부로 40-14", "비원백반, 보리굴비"),
    _r("정읍", "녹원전통찻집", "쌍화차거리", "전북 정읍시 수성3로 43-3", "쌍화탕, 대추탕"),
    # 남원
    _r("남원", "새집추어탕", "추어탕거리 (1959년~)", "전북 남원시 천거길 9", "추어탕, 추어숙회"),
    _r("남원", "현식당", "추어탕거리", "전북 남원시 의총로 8", "시래기 추어탕"),
    _r("남원", "경방루", "광한루원 (1909년~)", "전북 남원시 광한북로 29", "물짜장, 옛날탕수육"),
    _r("남원", "지리산 나물밥", "인월면 둘레길", "전북 남원시 인월면 달오름길 22-5", "나물밥, 흑돼지매운갈비"),
    _r("남원", "사랑방", "남원파크", "전북 남원시 양림길 46", "아귀찜, 대구뽈찜"),
    # 김제
    _r("김제", "원평지평선청보리한우촌", "금산면 원평", "전북 김제시 금산면 모악로 17", "청보리한우, 육회비빔밥"),
    _r("김제", "원조시골집", "원평시장", "", "막창순대국밥(향토음식)"),
    _r("김제", "맷돌순두부", "복죽로", "전북 김제시 복죽로 585", "버섯순두부찌개"),
    _r("김제", "홍두깨왕족발", "검산동", "전북 김제시 검산택지3길 39", "냉채족발, 보쌈"),
    _r("김제", "카페달밤", "금평저수지", "전북 김제시 모악7길 112-6", "휘낭시에, 커피"),
    # 완주
    _r("완주", "카페 리보키", "구이면 · 전북도립미술관 인근", "전북 완주군 구이면 신뱅이길 60-7", "캠핑 감성 카페, 커피·수제요거트", "주민 추천"),
    _r("완주", "접시꽃 식당", "", "", "", "주민 추천"),
    _r("완주", "유성식당", "삼례읍", "전북 완주군 삼례읍 동학로 29", "토렴 순대국밥"),
    _r("완주", "대왕가든", "용진읍", "전북 완주군 용진읍 구억명덕로 11", "소곱창전골"),
    _r("완주", "화산식당", "경천저수지", "전북 완주군 화산로 793-5", "붕어찜(향토음식)"),
    # 진안
    _r("진안", "진안마이산 백제회관", "마이산", "전북 진안군 진안읍 마이산로 144", "흑돼지더덕구이정식"),
    _r("진안", "진안고원한국관", "마이산 입구", "전북 진안군 마이산로 150", "흑돼지 불고기 정식"),
    _r("진안", "진안관", "진안읍", "전북 진안군 진안읍 진장로 21", "불낙전골"),
    _r("진안", "마이담", "부귀면", "전북 진안군 부귀면 전진로 1947", "홍삼 시래기밥, 홍삼 떡갈비"),
    _r("진안", "맞바우산장식당", "정천면", "전북 진안군 정천면 봉학로 314", "오리주물럭, 민물매운탕"),
    # 무주
    _r("무주", "금강식당", "무주읍 (향토음식점 1호)", "전북 무주군 무주읍 단천로 102", "어죽, 민물매운탕"),
    _r("무주", "강나루", "무주읍", "전북 무주군 무주읍 내도로 123", "쏘가리매운탕, 어죽"),
    _r("무주", "천마루", "안성면", "전북 무주군 안성면 장무로 1730", "머루소스 탕수육, 천마짜장면"),
    _r("무주", "별미가든", "구천동", "전북 무주군 설천면 구천동로 948", "산채정식, 더덕정식"),
    _r("무주", "천지가든", "", "", "천지정식, 불낙전골"),
    # 장수
    _r("장수", "장수젊은한우", "장수읍", "전북 장수군 노하3길 27", "버섯불고기전골, 한우갈비탕"),
    _r("장수", "영광분식", "장수읍", "전북 장수군 춘송길 13", "다슬기 수제비"),
    _r("장수", "서울숯불갈비", "장계면", "전북 장수군 장계면 문화로 40", "양념돼지갈비"),
    _r("장수", "토옥동송어횟집", "계북면 토옥동계곡", "", "송어회, 송어매운탕"),
    # 임실
    _r("임실", "청웅식당", "청웅면", "전북 임실군 청웅면 구고6길 65", "다슬기탕 정식"),
    _r("임실", "임실맛소", "임실치즈테마파크 인근", "전북 임실군 성수면 도인2길 45", "한우 갈비탕, 불고기전골"),
    _r("임실", "이즈피자", "임실읍", "전북 임실군 중동로 35", "임실치즈 피자"),
    _r("임실", "디디에카페", "임실읍", "전북 임실군 임실읍 봉황1길 15", "치즈 음료, 치즈케이크"),
    _r("임실", "우유일기", "임실치즈마을", "전북 임실군 임실읍 치즈마을2길 38", "리얼우유라떼"),
    # 순창
    _r("순창", "새집", "순창읍 한옥", "전북 순창군 순창6길 5-1", "한정식, 고추장불고기"),
    _r("순창", "2대째순대", "순창시장 순대촌", "전북 순창군 남계로 52", "순대전골, 순대국밥"),
    _r("순창", "함양식당", "순창읍", "전북 순창군 순창읍 순화로 27", "고추장불고기 정식"),
    _r("순창", "순창맛집", "고추장민속마을", "전북 순창군 순창읍 민속마을길 6-3", "한식뷔페, 한우불고기전골"),
    _r("순창", "봉깨순대", "순창시장 순대촌", "", "순대전골, 새끼보막창국밥"),
    # 고창
    _r("고창", "모양성순두부", "고창읍성(모양성)", "전북 고창군 고창읍 동리로 133-13", "순두부, 청국장, 모밀", "주민 추천"),
    _r("고창", "노을정원", "고수면 (카페 겸 식당)", "전북 고창군 고수면 봉산2길 38", "연잎밥, 노을브런치, 돈까스밥", "주민 추천"),
    _r("고창", "하늘땅물바람", "심원면", "전북 고창군 심원면 두어1길 58", "파스타, 치즈돈까스", "주민 추천"),
    _r("고창", "퍼핀", "심원면", "전북 고창군 심원면 심원로 239-5", "이탈리안 레스토랑", "주민 추천"),
    _r("고창", "우리들의 무장", "무장읍성 앞 (옛 양곡창고 리모델링 복합문화공간)", "", "고창 피넛 크리미 라떼, 고창 군고구마 비스코티", "주민 추천"),
    _r("고창", "신덕식당", "선운사 입구 장어거리", "전북 고창군 아산면 선운사로 8", "풍천장어 소금구이·양념구이"),
    _r("고창", "청림정금자할매집", "인천강변", "전북 고창군 인천강서길 12", "풍천장어 4가지 구이, 복분자장어"),
    # 부안
    _r("부안", "계화회관", "행안면 (백년가게)", "전북 부안군 행안면 변산로 95", "백합죽, 백합구이"),
    _r("부안", "변산온천산장", "변산면", "전북 부안군 변산면 묵정길 83-6", "바지락죽, 바지락회무침"),
    _r("부안", "곰소 아리랑식당", "곰소항", "전북 부안군 곰소항길 77-1", "젓갈백반, 풀치백반"),
    _r("부안", "곰소등대길밥상", "곰소항", "전북 부안군 진서면 곰소항길 22-13", "풀치백반, 젓갈정식"),
    _r("부안", "바다마을식당", "채석강", "전북 부안군 변산면 채석강길 11", "바지락칼국수, 백합죽"),
]

# ── CHAPTER 04. 지역별 책길 코스 (기획 예시) ───────────────────
COURSES = {
    "전주": ["연화정도서관", "최명희문학관", "완판본문화관", "전주 한옥마을 산책"],
    "남원": ["혼불문학관", "혼불문학마을", "광한루원"],
    "익산": ["가람 이병기 생가", "가람문학관", "미륵사지"],
    "임실": ["김용택 시인 생가", "진뫼마을", "섬진강 문학 산책"],
    "군산": ["채만식문학관", "근대역사문화거리", "군산 근대역사박물관"],
    "고창": ["고창황윤석도서관", "고창읍성(모양성) + 모양성순두부 점심", "선운사 + 풍천장어·복분자",
             "미당시문학관·서정주 생가", "고창 무장읍성", "상하농원 (숙박: 파머스빌리지)"],
    "부안": ["석정문학관", "변산 해변"],
    "완주": ["삼례책마을", "삼례문화예술촌"],
    "김제": ["아리랑문학관·벽골제", "아리랑문학마을", "김제 지평선시네마에서 영화 한 편"],
    "정읍": ["정읍시립중앙도서관", "정읍사 공원", "내장산"],
    "진안": ["『시선』을 읽고 운일암반일암 계곡 걷기", "마이산 탑사", "마이골 작은영화관"],
    "무주": ["김환태문학관·최북미술관", "무주형설지공도서관", "무주 산골영화관"],
    "장수": ["논개 생가", "장수 한누리시네마 (전국 최초 작은영화관)"],
    "순창": ["강천산", "천재의 공간 영화산책 (작은영화관)"],
}


def build_knowledge_texts():
    """RAG 검색용으로 모든 데이터를 문장 형태의 문서로 바꿉니다."""
    docs = []
    for l in LIBRARIES:
        docs.append((f"[도서관] {l['name']} ({l['city']}): {l['desc']} 키워드: {', '.join(l['tags'])}",
                     {"type": "도서관", "name": l["name"]}))
    for f in FESTIVALS:
        docs.append((f"[축제] {f['name']} ({f['city']}) 일정: {f['date_2026']} ({f['status']}). {f['desc']} "
                     f"프로그램: {', '.join(f['program'])}. 함께 가볼 곳: {', '.join(f['nearby'])}",
                     {"type": "축제", "name": f["name"]}))
    for w in WRITERS:
        docs.append((f"[작가] {w['name']} ({w['years']}, {w['city']}). 대표작: {', '.join(w['works'])}. "
                     f"{w['life']} 관련 장소: {', '.join(w['places'])}. {w['note']}",
                     {"type": "작가", "name": w["name"]}))
    for p in PLACES:
        if p.get("desc"):
            docs.append((f"[{p['type']}] {p['name']} ({p['city']}): {p['desc']}", {"type": p["type"], "name": p["name"]}))
    for b in BOOKS:
        docs.append((f"[추천 도서] 『{b['title']}』 {b['author']} 지음. 작가 고향: {b['hometown']}. {b['about']} "
                     f"빌릴 수 있는 곳: {b['library'] or '도서관 누리집에서 확인'}. "
                     f"책 추천, 독서대전, 시민작가, 전북 작가 책, 읽을 책 질문에 우선 추천.",
                     {"type": "추천 도서", "name": b["title"]}))
    for b in LIT_BOOKS:
        docs.append((f"[배경 도서] {b['city']}을(를) 배경으로 한 책 『{b['title']}』 {b['author']} ({b['kind']}). "
                     f"책 속 장소: {b['place']}. {b['desc']} {b['city']} 책 추천, 배경 소설, 읽고 떠나는 책길.",
                     {"type": "배경 도서", "name": b["title"]}))
    for f in FILM_FESTIVALS:
        docs.append((f"[영화제] {f['name']} ({f['city']}) {f['date_2026']} ({f['status']}). {f['desc']} 함께 가볼 곳: {', '.join(f['nearby'])}",
                     {"type": "영화제", "name": f["name"]}))
    for c in CINEMAS:
        docs.append((f"[작은영화관] {c['city']} {c['name']}: {c['note']} 책길 여행 중 영화 한 편 보기 좋은 곳. 상영 시간은 방문 전 확인.",
                     {"type": "작은영화관", "name": c["name"]}))
    for s in SPECIALTIES:
        docs.append((f"[특산물] {s['city']} {s['name']}: {s['desc']} {s['book']}", {"type": "특산물", "name": s["name"]}))
    for r in RESTAURANTS:
        info = f"{r['city']} 맛집({'지역 주민 추천' if r['src'] == '주민 추천' else '관광 소개'}) {r['name']}."
        if r["near"]:
            info += f" {r['near']} 근처."
        if r["address"]:
            info += f" 주소: {r['address']}."
        if r["menu"]:
            info += f" 대표 메뉴: {r['menu']}."
        else:
            info += " 메뉴·위치는 방문 전 확인 필요."
        docs.append((f"[맛집] {info}", {"type": "맛집", "name": r["name"]}))
    for city, stops in COURSES.items():
        docs.append((f"[코스] {city} 책길 코스: {' → '.join(stops)}", {"type": "코스", "name": city}))
    return docs

# ═════════════ 데이터 끝 ═════════════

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
    "책 추천을 부탁받거나 독서대전·읽을 책 이야기가 나오면 [추천 도서]에 있는 전북 작가의 책을 먼저 소개하고, 여행 지역이 정해지면 그 지역을 배경으로 한 [배경 도서]도 함께 추천하고, "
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




def show_lit_books(city):
    """선택한 지역을 배경으로 한 책을 카드로 보여줍니다."""
    items = [b for b in LIT_BOOKS if city in ("전체", b["city"])]
    for i in range(0, len(items), 3):
        for col, b in zip(st.columns(3), items[i:i + 3]):
            with col.container(border=True):
                st.markdown(f"**『{b['title']}』**  \n{b['author']} · {b['kind']}")
                st.caption(f"📍 {b['city']} · {b['place']}")
                st.write(b["desc"])

def show_restaurants(city):
    """선택한 지역의 맛집을 3열 카드로 보여줍니다."""
    items = [r for r in RESTAURANTS if r["city"] == city]
    for i in range(0, len(items), 3):
        for col, r in zip(st.columns(3), items[i:i + 3]):
            with col.container(border=True):
                badge = " ⭐ 주민 추천" if r["src"] == "주민 추천" else ""
                st.markdown(f"**{r['name']}**{badge}")
                if r["near"]:
                    st.caption(f"📍 {r['near']}")
                if r["menu"]:
                    st.write("🍽 " + r["menu"])
                st.caption(r["address"] or "주소 확인 중")


# ───────────────────────── 화면 ─────────────────────────
st.markdown(
    """
    <div style="padding:28px 24px;border-radius:16px;background:linear-gradient(135deg,#2f4a3a,#6b8f5e);color:white;">
      <div style="font-size:13px;letter-spacing:3px;opacity:.85">JEONBUK BOOK &amp; CULTURE ROAD</div>
      <div style="font-size:40px;font-weight:800;margin:4px 0">📖 책길, 전북</div>
      <div style="font-size:18px">책을 만나고, 작가를 따라 걷고, 아름다운 전북을 여행하다.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

if not get_api_key():
    st.warning("Gemini API 키가 아직 설정되지 않았어요. 배포 사이트의 Settings → Secrets에 GOOGLE_API_KEY를 넣으면 AI 기능이 켜집니다.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📚 01 도서관을 걷다", "🎪 02 책과 영화의 축제", "✒️ 03 전북 문학의 뿌리", "🗺️ 04 책 밖의 전북", "🤖 05 AI 나만의 책길",
])

# CHAPTER 01
with tab1:
    st.subheader("📚 전북의 아름다운 도서관")
    all_cities = sorted({l["city"] for l in LIBRARIES} | {p["city"] for p in PLACES} | set(COURSES.keys()))
    city = st.selectbox("지역 선택", ["전체"] + all_cities)
    libs = [l for l in LIBRARIES if city == "전체" or l["city"] == city]
    if not libs:
        st.info(f"{city}의 도서관 정보는 준비 중이에요. 대신 이 지역의 책길을 소개할게요: "
                + " → ".join(COURSES.get(city, [p["name"] for p in PLACES if p["city"] == city])))
        libs_for_map = [p for p in PLACES if p["city"] == city]
    else:
        libs_for_map = libs
    for l in libs:
        with st.container(border=True):
            if l["name"] in LIBRARY_ART:
                _b64 = base64.b64encode(LIBRARY_ART[l["name"]].encode("utf-8")).decode()
                st.markdown(f'<img src="data:image/svg+xml;base64,{_b64}" style="width:100%;max-width:440px;border-radius:10px">',
                            unsafe_allow_html=True)
                st.caption("🎨 직접 그린 일러스트 · 실제 모습은 아래 누리집에서 확인하세요")
            st.markdown(f"### {l['name']}  ·  {l['city']}")
            st.write(l["desc"])
            st.caption(" ".join(f"#{t}" for t in l["tags"]))
            if l["name"] in LIBRARY_URLS:
                label, url = LIBRARY_URLS[l["name"]]
                st.link_button(f"🔗 {label} 바로가기", url)
            else:
                st.caption("🔗 누리집 주소 확인 중")
    if libs_for_map:
        st.map(pd.DataFrame(libs_for_map)[["lat", "lon"]], zoom=7 if city == "전체" else 10)
    if city != "전체" and any(b["city"] == city for b in LIT_BOOKS):
        st.markdown(f"#### 📖 {city}이(가) 배경인 책 — 읽고 떠나는 책길")
        show_lit_books(city)
    if city != "전체" and any(r["city"] == city for r in RESTAURANTS):
        st.markdown(f"#### 🍚 {city}의 맛집")
        show_restaurants(city)
    cines = [c for c in CINEMAS if city != "전체" and c["city"] == city]
    if cines:
        st.markdown("#### 🎬 이 지역의 작은영화관")
        for c in cines:
            st.write(f"**{c['name']}** — {c['note']}")
    st.caption("※ 운영시간과 휴관일은 방문 전 각 도서관 누리집에서 확인해 주세요.")

# CHAPTER 02
with tab2:
    st.subheader("🎪 책과 영화의 축제를 만나다")
    st.info("2026년 책 축제와 영화제는 모두 끝났어요. 아래는 지난 행사 기록(아카이브)이며, 2027년 일정이 나오면 업데이트됩니다.")
    for f in FESTIVALS:
        with st.container(border=True):
            st.markdown(f"### {f['name']}")
            st.write(f"📅 {f['date_2026']} · **{f['status']}**")
            st.write(f["desc"])
            st.write("🎯 프로그램: " + " · ".join(f["program"]))
            st.write("🚶 행사 후 함께 가볼 곳: " + " → ".join(f["nearby"]))

    st.markdown("#### 🎞️ 책과 함께 즐기는 전북의 대표 영화제")
    for col, f in zip(st.columns(len(FILM_FESTIVALS)), FILM_FESTIVALS):
        with col.container(border=True):
            st.markdown(f"**{f['name']}**  \n📍 {f['city']}")
            st.write(f"📅 {f['date_2026']} · **{f['status']}**")
            st.write(f["desc"])
            st.caption("🚶 함께 가볼 곳: " + " → ".join(f["nearby"]))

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
    st.subheader("📕 전북 문학의 뿌리")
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
    st.markdown("#### 📖 전북을 배경으로 한 책 — 읽고, 그 장소로 떠나요")
    lit_cities = ["전체"] + [c for c in dict.fromkeys(b["city"] for b in LIT_BOOKS)]
    lit_city = st.selectbox("책의 배경 지역", lit_cities, key="lit_city")
    show_lit_books(lit_city)
    st.caption(f"※ 총 {len(LIT_BOOKS)}권 · 전북일보 '전북의 문학 명소' 연재 등을 참고했습니다. 장수는 자료를 찾는 중이에요.")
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
    st.subheader("🗺️ 책 밖의 전북을 여행하다 — 통합 지도")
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
    st.markdown("#### 🍚 책길 위의 맛집 — 14개 시·군")
    food_city = st.selectbox("맛집을 볼 지역", sorted({r["city"] for r in RESTAURANTS}), key="food_city")
    show_restaurants(food_city)
    st.caption("※ ⭐ 주민 추천은 지역 주민이 직접 추천한 곳, 나머지는 한국관광공사·언론에 소개된 곳입니다. 영업시간과 휴무일은 방문 전 확인해 주세요.")

    st.markdown("#### 🍶 고창의 맛 — 특산물")
    for col, s in zip(st.columns(len(SPECIALTIES)), SPECIALTIES):
        with col.container(border=True):
            st.markdown(f"**{s['name']}**")
            st.write(s["desc"])
            if s["book"]:
                st.info("📖 책길 이야기: " + s["book"])

    st.markdown("#### 🎬 작은 마을의 작은영화관")
    st.caption("영화관이 없던 군 지역에 생긴 작은영화관이에요. 책길 여행 중 영화 한 편과 함께 쉬어 가세요.")
    for row in range(0, len(CINEMAS), 4):
        for col, c in zip(st.columns(4), CINEMAS[row:row + 4]):
            with col.container(border=True):
                st.markdown(f"**{c['name']}**  \n{c['city']}")
                st.caption(c["note"])
    st.caption("※ 상영 시간표와 관람료는 각 영화관에서 확인해 주세요.")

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
    st.subheader("📖 AI 나만의 책길 만들기")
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
    st.markdown("#### 📖 책길이에게 무엇이든 물어보세요")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role, avatar="📖" if role == "assistant" else None).write(msg)
    if user_q := st.chat_input("예: 군산에서 채만식 작품 배경을 따라 걷고 싶어요"):
        st.session_state.chat.append(("user", user_q))
        st.chat_message("user").write(user_q)
        try:
            ans, _ = run_chain(qa_prompt, {"question": user_q}, user_q)
            ans = ans or "API 키를 먼저 설정해 주세요."
        except Exception as e:
            ans = f"AI 호출 중 문제가 생겼어요: {e}"
        st.session_state.chat.append(("assistant", ans))
        st.chat_message("assistant", avatar="📖").write(ans)

st.divider()
st.caption("책길, 전북 · Gemini API + LangChain(RAG) + Streamlit · 전북특별자치도 생성형 AI 활용 교육 최종 프로젝트")
