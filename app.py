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

# 축제·영화제 일러스트 (사진 저작권 보호를 위해 직접 그린 SVG. 실제 행사 모습과 다를 수 있음)
FEST_ART = {
    '전주책쾌': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><path d="M0,120 Q40,108 80,118 L80,128 L0,128Z M130,112 Q200,96 270,112 L270,124 L130,124Z M330,116 Q400,102 480,116 L480,126 L330,126Z" fill="#1F2E25" opacity=".85"/><rect y="126" width="480" height="174" fill="#E9DCC0"/><path d="M0,40 Q120,75 240,40 Q360,75 480,40" stroke="#1F2E25" stroke-width="2" fill="none"/><path d="M10.0,45 L30.0,45 L20.0,63Z" fill="#E0B062"/><path d="M50.0,53 L70.0,53 L60.0,71Z" fill="#2F4A3A"/><path d="M90.0,57 L110.0,57 L100.0,75Z" fill="#A0612A"/><path d="M130.0,57 L150.0,57 L140.0,75Z" fill="#7FA79A"/><path d="M170.0,53 L190.0,53 L180.0,71Z" fill="#E8A0A8"/><path d="M210.0,45 L230.0,45 L220.0,63Z" fill="#C8432B"/><path d="M250.0,45 L270.0,45 L260.0,63Z" fill="#E0B062"/><path d="M290.0,53 L310.0,53 L300.0,71Z" fill="#2F4A3A"/><path d="M330.0,57 L350.0,57 L340.0,75Z" fill="#A0612A"/><path d="M370.0,57 L390.0,57 L380.0,75Z" fill="#7FA79A"/><path d="M410.0,53 L430.0,53 L420.0,71Z" fill="#E8A0A8"/><path d="M450.0,45 L470.0,45 L460.0,63Z" fill="#C8432B"/><path d="M20,150 L160,150 L145,120 L35,120Z" fill="#A0612A"/><rect x="20" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="48" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="76" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="104" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="132" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="30" y="200" width="110" height="14" fill="#8A5A34"/><rect x="36" y="214" width="8" height="50" fill="#6E4B32"/><rect x="126" y="214" width="8" height="50" fill="#6E4B32"/><rect x="34" y="172" width="10" height="28" fill="#7FA79A"/><rect x="46" y="180" width="7" height="20" fill="#E8A0A8"/><rect x="55" y="178" width="10" height="22" fill="#A0612A"/><rect x="67" y="179" width="10" height="21" fill="#E8A0A8"/><rect x="79" y="176" width="8" height="24" fill="#2F4A3A"/><rect x="89" y="182" width="9" height="18" fill="#E0B062"/><rect x="100" y="172" width="11" height="28" fill="#A0612A"/><rect x="113" y="173" width="11" height="27" fill="#E8A0A8"/><rect x="126" y="180" width="8" height="20" fill="#E0B062"/><path d="M170,150 L310,150 L295,120 L185,120Z" fill="#2F4A3A"/><rect x="170" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="198" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="226" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="254" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="282" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="180" y="200" width="110" height="14" fill="#8A5A34"/><rect x="186" y="214" width="8" height="50" fill="#6E4B32"/><rect x="276" y="214" width="8" height="50" fill="#6E4B32"/><rect x="184" y="175" width="8" height="25" fill="#E0B062"/><rect x="194" y="183" width="9" height="17" fill="#7FA79A"/><rect x="205" y="177" width="10" height="23" fill="#C8432B"/><rect x="217" y="172" width="10" height="28" fill="#2F4A3A"/><rect x="229" y="177" width="7" height="23" fill="#E0B062"/><rect x="238" y="178" width="10" height="22" fill="#E8A0A8"/><rect x="250" y="173" width="7" height="27" fill="#7FA79A"/><rect x="259" y="173" width="9" height="27" fill="#2F4A3A"/><rect x="270" y="183" width="11" height="17" fill="#A0612A"/><rect x="283" y="184" width="7" height="16" fill="#E0B062"/><path d="M320,150 L460,150 L445,120 L335,120Z" fill="#C8432B"/><rect x="320" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="348" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="376" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="404" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="432" y="150" width="14" height="10" fill="#F7F3EA"/><rect x="330" y="200" width="110" height="14" fill="#8A5A34"/><rect x="336" y="214" width="8" height="50" fill="#6E4B32"/><rect x="426" y="214" width="8" height="50" fill="#6E4B32"/><rect x="334" y="183" width="7" height="17" fill="#E0B062"/><rect x="343" y="171" width="9" height="29" fill="#2F4A3A"/><rect x="354" y="172" width="12" height="28" fill="#C8432B"/><rect x="368" y="180" width="9" height="20" fill="#E8A0A8"/><rect x="379" y="175" width="8" height="25" fill="#E0B062"/><rect x="389" y="174" width="11" height="26" fill="#2F4A3A"/><rect x="402" y="174" width="10" height="26" fill="#7FA79A"/><rect x="414" y="171" width="12" height="29" fill="#E8A0A8"/><rect x="428" y="176" width="9" height="24" fill="#7FA79A"/></svg>',
    '전주독서대전 (제9회)': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#F3E9D2"/><rect y="200" width="480" height="100" fill="#9DBB8E"/><circle cx="410" cy="55" r="24" fill="#E0B062" opacity=".85"/><path d="M240,200 L240,90 Q170,70 100,95 L100,205 Q170,180 240,200Z" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><path d="M240,200 L240,90 Q310,70 380,95 L380,205 Q310,180 240,200Z" fill="#F7F3EA" stroke="#2F4A3A" stroke-width="4"/><path d="M115,112 Q170,96 225,110" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M255,110 Q310,96 365,112" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M115,128 Q170,112 225,126" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M255,126 Q310,112 365,128" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M115,144 Q170,128 225,142" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M255,142 Q310,128 365,144" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M115,160 Q170,144 225,158" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M255,158 Q310,144 365,160" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M115,176 Q170,160 225,174" stroke="#BFB49A" stroke-width="3" fill="none"/><path d="M255,174 Q310,160 365,176" stroke="#BFB49A" stroke-width="3" fill="none"/><circle cx="60" cy="238" r="9" fill="#5A3E2B"/><path d="M48,268 Q60,244 72,268Z" fill="#A0612A"/><rect x="50" y="252" width="20" height="12" fill="#E0B062"/><circle cx="150" cy="238" r="9" fill="#5A3E2B"/><path d="M138,268 Q150,244 162,268Z" fill="#7FA79A"/><rect x="140" y="252" width="20" height="12" fill="#E8A0A8"/><circle cx="330" cy="238" r="9" fill="#5A3E2B"/><path d="M318,268 Q330,244 342,268Z" fill="#C8432B"/><rect x="320" y="252" width="20" height="12" fill="#F7F3EA"/><circle cx="420" cy="238" r="9" fill="#5A3E2B"/><path d="M408,268 Q420,244 432,268Z" fill="#2F4A3A"/><rect x="410" y="252" width="20" height="12" fill="#E0B062"/><circle cx="205" cy="246" r="9" fill="#5A3E2B"/><path d="M193,276 Q205,252 217,276Z" fill="#E0B062"/><rect x="195" y="260" width="20" height="12" fill="#2F4A3A"/><rect x="30" y="130" width="4" height="75" fill="#1F2E25"/><path d="M34,132 l34,8 l-34,8z" fill="#E8A0A8"/><rect x="450" y="130" width="4" height="75" fill="#1F2E25"/><path d="M454,132 l34,8 l-34,8z" fill="#E0B062"/></svg>',
    '전주국제영화제 (JIFF)': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#1E1A22"/><path d="M120,300 L60,0 L100,0Z" fill="#E0B062" opacity=".18"/><path d="M360,300 L420,0 L380,0Z" fill="#E0B062" opacity=".18"/><circle cx="234" cy="74" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="195" cy="42" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="327" cy="14" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="19" cy="36" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="209" cy="66" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="139" cy="53" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="454" cy="9" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="180" cy="8" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="280" cy="40" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="34" cy="44" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="254" cy="109" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="124" cy="107" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="137" cy="6" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="315" cy="109" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="467" cy="17" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="46" cy="25" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="434" cy="71" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="21" cy="47" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="297" cy="25" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="114" cy="10" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="157" cy="36" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="253" cy="23" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="475" cy="73" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="227" cy="56" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="243" cy="15" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="212" cy="36" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="36" cy="39" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="38" cy="14" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="379" cy="59" r="1.6" fill="#F7F3EA" opacity=".8"/><circle cx="350" cy="4" r="1.6" fill="#F7F3EA" opacity=".8"/><rect x="110" y="110" width="260" height="150" fill="#3B2F38"/><rect x="100" y="96" width="280" height="40" fill="#C8432B"/><circle cx="112" cy="100" r="3" fill="#E0B062"/><circle cx="112" cy="132" r="3" fill="#E0B062"/><circle cx="132" cy="100" r="3" fill="#E0B062"/><circle cx="132" cy="132" r="3" fill="#E0B062"/><circle cx="151" cy="100" r="3" fill="#E0B062"/><circle cx="151" cy="132" r="3" fill="#E0B062"/><circle cx="170" cy="100" r="3" fill="#E0B062"/><circle cx="170" cy="132" r="3" fill="#E0B062"/><circle cx="190" cy="100" r="3" fill="#E0B062"/><circle cx="190" cy="132" r="3" fill="#E0B062"/><circle cx="210" cy="100" r="3" fill="#E0B062"/><circle cx="210" cy="132" r="3" fill="#E0B062"/><circle cx="229" cy="100" r="3" fill="#E0B062"/><circle cx="229" cy="132" r="3" fill="#E0B062"/><circle cx="248" cy="100" r="3" fill="#E0B062"/><circle cx="248" cy="132" r="3" fill="#E0B062"/><circle cx="268" cy="100" r="3" fill="#E0B062"/><circle cx="268" cy="132" r="3" fill="#E0B062"/><circle cx="288" cy="100" r="3" fill="#E0B062"/><circle cx="288" cy="132" r="3" fill="#E0B062"/><circle cx="307" cy="100" r="3" fill="#E0B062"/><circle cx="307" cy="132" r="3" fill="#E0B062"/><circle cx="326" cy="100" r="3" fill="#E0B062"/><circle cx="326" cy="132" r="3" fill="#E0B062"/><circle cx="346" cy="100" r="3" fill="#E0B062"/><circle cx="346" cy="132" r="3" fill="#E0B062"/><circle cx="366" cy="100" r="3" fill="#E0B062"/><circle cx="366" cy="132" r="3" fill="#E0B062"/><text x="240" y="123" font-family="sans-serif" font-size="20" font-weight="800" fill="#F7F3EA" text-anchor="middle" letter-spacing="3">CINEMA</text><rect x="210" y="200" width="60" height="60" fill="#1A1418"/><rect x="130" y="160" width="60" height="70" fill="#E0B062" opacity=".85"/><rect x="290" y="160" width="60" height="70" fill="#E0B062" opacity=".85"/><rect y="260" width="480" height="40" fill="#2A2026"/><rect y="268" width="480" height="26" fill="#1F2E25"/><rect x="6" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="6" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="30" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="30" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="54" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="54" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="78" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="78" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="102" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="102" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="126" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="126" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="150" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="150" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="174" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="174" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="198" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="198" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="222" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="222" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="246" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="246" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="270" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="270" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="294" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="294" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="318" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="318" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="342" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="342" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="366" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="366" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="390" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="390" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="414" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="414" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="438" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="438" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="462" y="272" width="12" height="5" fill="#F7F3EA"/><rect x="462" y="285" width="12" height="5" fill="#F7F3EA"/><rect x="395" y="185" width="60" height="44" fill="#1F2E25"/><path d="M393,170 L455,160 L458,176 L396,186Z" fill="#F7F3EA"/><path d="M400,184 l8,-12 l6,-1 l-8,12z" fill="#1F2E25"/><path d="M414,182 l8,-12 l6,-1 l-8,12z" fill="#1F2E25"/><path d="M428,179 l8,-12 l6,-1 l-8,12z" fill="#1F2E25"/><path d="M442,177 l8,-12 l6,-1 l-8,12z" fill="#1F2E25"/></svg>',
    '무주산골영화제': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300"><rect width="480" height="300" fill="#16241C"/><path d="M0,170 L80,90 L170,150 L260,70 L360,140 L480,80 L480,300 L0,300Z" fill="#24372C"/><rect y="215" width="480" height="85" fill="#2E4A36"/><circle cx="104" cy="11" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="42" cy="75" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="215" cy="66" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="467" cy="63" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="279" cy="23" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="389" cy="68" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="189" cy="40" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="99" cy="54" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="182" cy="73" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="206" cy="48" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="74" cy="58" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="297" cy="24" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="75" cy="86" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="365" cy="58" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="10" cy="25" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="449" cy="75" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="363" cy="61" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="126" cy="79" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="66" cy="10" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="143" cy="29" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="478" cy="49" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="423" cy="27" r="1.6" fill="#F7F3EA" opacity=".85"/><circle cx="246" cy="85" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="15" cy="83" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="123" cy="72" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="458" cy="36" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="420" cy="76" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="122" cy="23" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="364" cy="80" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="474" cy="36" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="263" cy="31" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="44" cy="27" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="261" cy="27" r="2" fill="#F7F3EA" opacity=".85"/><circle cx="26" cy="34" r="1.2" fill="#F7F3EA" opacity=".85"/><circle cx="142" cy="70" r="1.2" fill="#F7F3EA" opacity=".85"/><rect x="150" y="80" width="180" height="104" fill="#F7F3EA" stroke="#8A8A80" stroke-width="5"/><path d="M175,170 L215,120 L245,150 L270,128 L305,170Z" fill="#7FA79A"/><circle cx="290" cy="108" r="10" fill="#E0B062"/><rect x="166" y="184" width="6" height="40" fill="#8A8A80"/><rect x="308" y="184" width="6" height="40" fill="#8A8A80"/><circle cx="40" cy="242" r="9" fill="#1F2E25"/><path d="M26,270 Q40,246 54,270Z" fill="#1F2E25"/><circle cx="90" cy="242" r="9" fill="#1F2E25"/><path d="M76,270 Q90,246 104,270Z" fill="#1F2E25"/><circle cx="140" cy="242" r="9" fill="#1F2E25"/><path d="M126,270 Q140,246 154,270Z" fill="#1F2E25"/><circle cx="190" cy="242" r="9" fill="#1F2E25"/><path d="M176,270 Q190,246 204,270Z" fill="#1F2E25"/><circle cx="240" cy="242" r="9" fill="#1F2E25"/><path d="M226,270 Q240,246 254,270Z" fill="#1F2E25"/><circle cx="290" cy="242" r="9" fill="#1F2E25"/><path d="M276,270 Q290,246 304,270Z" fill="#1F2E25"/><circle cx="340" cy="242" r="9" fill="#1F2E25"/><path d="M326,270 Q340,246 354,270Z" fill="#1F2E25"/><circle cx="390" cy="242" r="9" fill="#1F2E25"/><path d="M376,270 Q390,246 404,270Z" fill="#1F2E25"/><circle cx="440" cy="242" r="9" fill="#1F2E25"/><path d="M426,270 Q440,246 454,270Z" fill="#1F2E25"/><circle cx="65" cy="268" r="9" fill="#1F2E25"/><path d="M51,296 Q65,272 79,296Z" fill="#1F2E25"/><circle cx="115" cy="268" r="9" fill="#1F2E25"/><path d="M101,296 Q115,272 129,296Z" fill="#1F2E25"/><circle cx="165" cy="268" r="9" fill="#1F2E25"/><path d="M151,296 Q165,272 179,296Z" fill="#1F2E25"/><circle cx="215" cy="268" r="9" fill="#1F2E25"/><path d="M201,296 Q215,272 229,296Z" fill="#1F2E25"/><circle cx="265" cy="268" r="9" fill="#1F2E25"/><path d="M251,296 Q265,272 279,296Z" fill="#1F2E25"/><circle cx="315" cy="268" r="9" fill="#1F2E25"/><path d="M301,296 Q315,272 329,296Z" fill="#1F2E25"/><circle cx="365" cy="268" r="9" fill="#1F2E25"/><path d="M351,296 Q365,272 379,296Z" fill="#1F2E25"/><circle cx="415" cy="268" r="9" fill="#1F2E25"/><path d="M401,296 Q415,272 429,296Z" fill="#1F2E25"/><circle cx="465" cy="268" r="9" fill="#1F2E25"/><path d="M451,296 Q465,272 479,296Z" fill="#1F2E25"/><circle cx="33" cy="146" r="6" fill="#F4E27A" opacity=".25"/><circle cx="33" cy="146" r="2.4" fill="#FFF3A0"/><circle cx="44" cy="211" r="6" fill="#F4E27A" opacity=".25"/><circle cx="44" cy="211" r="2.4" fill="#FFF3A0"/><circle cx="401" cy="169" r="6" fill="#F4E27A" opacity=".25"/><circle cx="401" cy="169" r="2.4" fill="#FFF3A0"/><circle cx="56" cy="125" r="6" fill="#F4E27A" opacity=".25"/><circle cx="56" cy="125" r="2.4" fill="#FFF3A0"/><circle cx="213" cy="230" r="6" fill="#F4E27A" opacity=".25"/><circle cx="213" cy="230" r="2.4" fill="#FFF3A0"/><circle cx="232" cy="181" r="6" fill="#F4E27A" opacity=".25"/><circle cx="232" cy="181" r="2.4" fill="#FFF3A0"/><circle cx="14" cy="130" r="6" fill="#F4E27A" opacity=".25"/><circle cx="14" cy="130" r="2.4" fill="#FFF3A0"/><circle cx="269" cy="204" r="6" fill="#F4E27A" opacity=".25"/><circle cx="269" cy="204" r="2.4" fill="#FFF3A0"/><circle cx="152" cy="187" r="6" fill="#F4E27A" opacity=".25"/><circle cx="152" cy="187" r="2.4" fill="#FFF3A0"/><circle cx="295" cy="204" r="6" fill="#F4E27A" opacity=".25"/><circle cx="295" cy="204" r="2.4" fill="#FFF3A0"/><circle cx="206" cy="120" r="6" fill="#F4E27A" opacity=".25"/><circle cx="206" cy="120" r="2.4" fill="#FFF3A0"/><circle cx="299" cy="165" r="6" fill="#F4E27A" opacity=".25"/><circle cx="299" cy="165" r="2.4" fill="#FFF3A0"/><circle cx="212" cy="197" r="6" fill="#F4E27A" opacity=".25"/><circle cx="212" cy="197" r="2.4" fill="#FFF3A0"/><circle cx="87" cy="172" r="6" fill="#F4E27A" opacity=".25"/><circle cx="87" cy="172" r="2.4" fill="#FFF3A0"/></svg>',
}

# 시민작가 책 표지 (제작자가 직접 제공한 이미지, base64 JPEG)
BOOK_COVERS = {
    '나의 민원 일지': "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBAUEBAYFBQUGBgYHCQ4JCQgICRINDQoOFRIWFhUSFBQXGiEcFxgfGRQUHScdHyIjJSUlFhwpLCgkKyEkJST/2wBDAQYGBgkICREJCREkGBQYJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCT/wAARCAGuASYDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD6pooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiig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",
    '시선': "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",
    '새벽 네시, 나는 아스널을 기록한다': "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",
}
BOOK_SHOP = "교보문고(온라인)"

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
                     f"빌릴 수 있는 곳: {b['library'] or '도서관 누리집에서 확인'}. 구입: 교보문고(온라인)에서 살 수 있음. "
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
    "책 추천을 부탁받거나 독서대전·읽을 책 이야기가 나오면 [추천 도서]에 있는 전북 작가의 책을 먼저 소개하고, 꽃심 도서관 대여와 교보문고(온라인) 구입 방법도 알려주고, 여행 지역이 정해지면 그 지역을 배경으로 한 [배경 도서]도 함께 추천하고, "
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





def show_art(svg_text, max_width=440, caption="🎨 직접 그린 일러스트"):
    """직접 그린 SVG 일러스트를 화면에 보여줍니다."""
    _b64 = base64.b64encode(svg_text.encode("utf-8")).decode()
    st.markdown(f'<img src="data:image/svg+xml;base64,{_b64}" style="width:100%;max-width:{max_width}px;border-radius:10px">',
                unsafe_allow_html=True)
    st.caption(caption)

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
            if f["name"] in FEST_ART:
                show_art(FEST_ART[f["name"]], caption="🎨 직접 그린 일러스트 · 실제 행사 모습과 다를 수 있어요")
            st.markdown(f"### {f['name']}")
            st.write(f"📅 {f['date_2026']} · **{f['status']}**")
            st.write(f["desc"])
            st.write("🎯 프로그램: " + " · ".join(f["program"]))
            st.write("🚶 행사 후 함께 가볼 곳: " + " → ".join(f["nearby"]))

    st.markdown("#### 🎞️ 책과 함께 즐기는 전북의 대표 영화제")
    for col, f in zip(st.columns(len(FILM_FESTIVALS)), FILM_FESTIVALS):
        with col.container(border=True):
            if f["name"] in FEST_ART:
                show_art(FEST_ART[f["name"]], caption="🎨 직접 그린 일러스트")
            st.markdown(f"**{f['name']}**  \n📍 {f['city']}")
            st.write(f"📅 {f['date_2026']} · **{f['status']}**")
            st.write(f["desc"])
            st.caption("🚶 함께 가볼 곳: " + " → ".join(f["nearby"]))

    st.markdown("#### 📖 전주독서대전 시민작가의 책")
    st.caption("전주 출신 시민작가들이 쓴 책이에요. 축제에서 만난 작가의 책을 도서관에서 빌려 읽어 보세요.")
    for col, b in zip(st.columns(len(BOOKS)), BOOKS):
        with col.container(border=True):
            if b["title"] in BOOK_COVERS:
                st.markdown(f'<img src="data:image/jpeg;base64,{BOOK_COVERS[b["title"]]}" '
                            f'style="width:100%;max-width:220px;display:block;margin:0 auto 8px;box-shadow:0 4px 12px rgba(0,0,0,.18)">',
                            unsafe_allow_html=True)
            st.markdown(f"**『{b['title']}』**  \n{b['author']} · {b['hometown']} 출신")
            st.write(b["about"].replace(" 전주독서대전 시민작가의 작품.", ""))
            if b["library"]:
                st.caption(f"📚 {b['library']}에서 대여 (대출 가능 여부는 도서관 누리집에서 확인)")
            else:
                st.caption("📚 소장 도서관은 도서관 누리집에서 확인해 주세요")
            st.caption(f"🛒 {BOOK_SHOP}에서 구입할 수 있어요")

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
