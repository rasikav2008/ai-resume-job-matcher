import csv
import io
import re
from pathlib import Path

import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Resume Job Matcher",
    page_icon="💼",
    layout="centered",
)

CSV_PATH = Path(__file__).parent / "jobs.csv"


def extract_resume_text(pdf_bytes: bytes) -> str:
    pages_text = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text)


@st.cache_data
def load_jobs(path: Path) -> list[dict]:
    with path.open(mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


DEGREE_COMMUNICATION_PATTERN = re.compile(
    r"\belectronics\s+(?:and|&)\s+communication(?:\s+engineering|\s+engg\.?)?\b"
    r"|\bcommunication\s+engineering\b",
    flags=re.IGNORECASE,
)


def split_skills(skills_text: str, resume_text: str) -> tuple[list[str], list[str]]:
    skills = [skill.strip() for skill in skills_text.split(",") if skill.strip()]
    resume_without_degree_comm = DEGREE_COMMUNICATION_PATTERN.sub(" ", resume_text)
    matched: list[str] = []
    missing: list[str] = []

    for skill in skills:
        search_text = (
            resume_without_degree_comm
            if skill.lower() == "communication"
            else resume_text
        )
        pattern = rf"(?<!\w){re.escape(skill)}(?!\w)"
        if re.search(pattern, search_text, flags=re.IGNORECASE):
            matched.append(skill)
        else:
            missing.append(skill)

    return matched, missing


def format_skill_badges(skills: list[str], color: str) -> str:
    return " ".join(f":{color}-badge[{skill}]" for skill in skills)


def match_jobs(resume_text: str, jobs: list[dict], top_n: int = 5) -> list[tuple[dict, float]]:
    job_texts = [
        f"{job['title']} {job['skills']} {job['description']}"
        for job in jobs
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_text, *job_texts])

    resume_vector = tfidf_matrix[0:1]
    job_vectors = tfidf_matrix[1:]
    scores = cosine_similarity(resume_vector, job_vectors)[0]

    ranked = sorted(
        zip(jobs, scores),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_n]


def main() -> None:
    st.title("💼 AI Resume Job Matcher")
    st.write("Upload your Resume PDF to find the **Top 5 matching internship jobs** from `jobs.csv`.")

    if not CSV_PATH.exists():
        st.error(f"`{CSV_PATH.name}` file indha folder-la illai.")
        return

    jobs = load_jobs(CSV_PATH)
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

    if uploaded_file is None:
        st.info("Resume PDF upload pannunga — top 5 matching jobs score-oda kaatrom.")
        return

    resume_text = extract_resume_text(uploaded_file.read())

    if not resume_text.strip():
        st.warning("Indha PDF-la text extract panna mudiyala. Text-based PDF upload pannunga.")
        return

    top_matches = match_jobs(resume_text, jobs, top_n=5)

    st.subheader("Top 5 Matching Internship Jobs")
    for rank, (job, score) in enumerate(top_matches, start=1):
        match_percent = float(score) * 100
        with st.container(border=True):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"### {rank}. {job['title']}")
                st.caption(f"{job['company']} • {job['location']}")
            with col2:
                st.metric("Match Score", f"{match_percent:.2f}%")

            st.progress(min(max(float(score), 0.0), 1.0))

            matched_skills, missing_skills = split_skills(job["skills"], resume_text)
            if matched_skills:
                st.markdown(f"**Matched Skills ({len(matched_skills)}):** {format_skill_badges(matched_skills, 'green')}")
            else:
                st.markdown("**Matched Skills (0):** :gray[None]")

            if missing_skills:
                st.markdown(f"**Missing Skills ({len(missing_skills)}):** {format_skill_badges(missing_skills, 'red')}")
            else:
                st.markdown("**Missing Skills (0):** :green[All skills matched!]")

            st.write(job["description"])

    with st.expander("View Extracted Resume Text"):
        st.text(resume_text)


if __name__ == "__main__":
    main()
