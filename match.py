import csv
import sys
from pathlib import Path

import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base_dir = Path(__file__).parent
pdf_path = base_dir / "resume.pdf"
csv_path = base_dir / "jobs.csv"


def extract_resume_text(path: Path) -> str:
    pages_text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text)


def load_jobs(path: Path) -> list[dict]:
    with path.open(mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    resume_text = extract_resume_text(pdf_path)
    jobs = load_jobs(csv_path)

    job_texts = [
        f"{job['title']} {job['skills']} {job['description']}"
        for job in jobs
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_text, *job_texts])

    resume_vector = tfidf_matrix[0:1]
    job_vectors = tfidf_matrix[1:]
    scores = cosine_similarity(resume_vector, job_vectors)[0]

    ranked_jobs = sorted(
        zip(jobs, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    print("Top 5 Matching Internship Jobs for resume.pdf:\n")
    for rank, (job, score) in enumerate(ranked_jobs[:5], start=1):
        match_percent = score * 100
        print(f"{rank}. {job['title']} — {job['company']} ({job['location']})")
        print(f"   Match Score: {match_percent:.2f}% (cosine: {score:.4f})")
        print(f"   Skills: {job['skills']}\n")


if __name__ == "__main__":
    main()
