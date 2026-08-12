import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

# -------------------- Setup --------------------
load_dotenv()

st.set_page_config(
    page_title="Movie Info Extractor",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506")


model = get_model()


# -------------------- Schema --------------------
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


class MovieList(BaseModel):
    movies: List[Movie]


parser = PydanticOutputParser(pydantic_object=MovieList)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Extract movie information from the paragraph. The paragraph may describe
ONE or MULTIPLE movies. Return every movie mentioned as a separate entry
in the "movies" list, even if only one movie is mentioned.
{format_instructions}
""",
        ),
        ("human", "{paragraph}"),
    ]
)

# -------------------- Custom Styling --------------------
st.markdown(
    """
    <style>
    .main {
        padding-top: 2rem;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #9CA3AF;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }
    .movie-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border: 1px solid #2d3748;
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-top: 1rem;
        margin-bottom: 1.2rem;
    }
    .movie-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F9FAFB;
        margin-bottom: 0.1rem;
    }
    .movie-meta {
        color: #9CA3AF;
        font-size: 0.95rem;
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        background: #374151;
        color: #E5E7EB;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .rating-badge {
        display: inline-block;
        background: #FBBF24;
        color: #111827;
        font-weight: 700;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
    }
    .section-label {
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 0.75rem;
        color: #6B7280;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.3rem;
    }
    .summary-text {
        color: #D1D5DB;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Header --------------------
st.markdown('<div class="hero-title">🎬 Movie Information Extractor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Paste a movie description below and let AI turn it into clean, structured data.</div>',
    unsafe_allow_html=True,
)

# -------------------- Input --------------------
paragraph = st.text_area(
    "Movie description",
    height=180,
    placeholder="e.g. Released in 2022, The Batman is a rain-soaked neo-noir detective thriller directed by Matt Reeves, starring Robert Pattinson as Bruce Wayne...",
    label_visibility="collapsed",
)

col1, col2 = st.columns([1, 4])
with col1:
    extract_clicked = st.button("✨ Extract", use_container_width=True, type="primary")
with col2:
    show_raw = st.toggle("Show raw model output", value=False)

# -------------------- Extraction --------------------
if extract_clicked:
    if not paragraph.strip():
        st.warning("Please enter a paragraph first.")
    else:
        with st.spinner("Analyzing movie..."):
            try:
                final_prompt = prompt.invoke(
                    {
                        "paragraph": paragraph,
                        "format_instructions": parser.get_format_instructions(),
                    }
                )
                response = model.invoke(final_prompt)
                parsed = parser.parse(response.content)
                movies = parsed.movies

                # -------- Structured Card(s) --------
                count_label = "movie" if len(movies) == 1 else "movies"
                st.markdown(
                    f'<div class="section-label">Found {len(movies)} {count_label}</div>',
                    unsafe_allow_html=True,
                )

                for movie_data in movies:
                    genre_badges = "".join(f'<span class="badge">{g}</span>' for g in movie_data.genre)
                    cast_badges = (
                        "".join(f'<span class="badge">{c}</span>' for c in movie_data.cast)
                        if movie_data.cast
                        else '<span style="color:#6B7280;">No cast listed</span>'
                    )
                    year_text = movie_data.release_year if movie_data.release_year else "Unknown year"
                    director_text = movie_data.director if movie_data.director else "Unknown director"
                    rating_html = (
                        f'<span class="rating-badge">⭐ {movie_data.rating}</span>'
                        if movie_data.rating is not None
                        else '<span style="color:#6B7280;">No rating available</span>'
                    )

                    st.markdown(
                        f"""
                        <div class="movie-card">
                            <div class="movie-title">{movie_data.title}</div>
                            <div class="movie-meta">{year_text} · Directed by {director_text}</div>
                            <div>{genre_badges}</div>
                            <div class="section-label">Rating</div>
                            <div>{rating_html}</div>
                            <div class="section-label">Cast</div>
                            <div>{cast_badges}</div>
                            <div class="section-label">Summary</div>
                            <div class="summary-text">{movie_data.summary}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.success("Extraction completed successfully!")

                # -------- Optional Raw / JSON views --------
                if show_raw:
                    with st.expander("Raw model output", expanded=True):
                        st.code(response.content, language="json")

                with st.expander("Structured JSON"):
                    st.json(parsed.dict())

            except Exception as e:
                st.error("Failed to parse response. Model did not follow the expected schema.")
                with st.expander("Error details"):
                    st.exception(e)