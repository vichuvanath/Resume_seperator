"""Configurable skill dictionary and section filter normalization helpers."""

DEFAULT_SKILL_DICTIONARY: dict[str, list[str]] = {
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    "go": ["golang", "go"],
    "rust": ["rust"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "spring_boot": ["spring boot", "springboot"],
    "node_js": ["node.js", "nodejs", "node js"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vue.js", "vuejs"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "chromadb": ["chromadb", "chroma"],
    "sqlalchemy": ["sqlalchemy"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "machine_learning": ["machine learning", "ml"],
    "deep_learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"],
    "scikit_learn": ["scikit-learn", "sklearn"],
    "sentence_transformers": ["sentence-transformers", "sentence transformers"],
    "pymupdf": ["pymupdf", "fitz"],
    "rest_api": ["rest api", "rest apis", "restful"],
    "graphql": ["graphql"],
    "git": ["git"],
    "ci_cd": ["ci/cd", "cicd"],
    "linux": ["linux"],
}

# Maps user-friendly section filter terms to canonical Stage 2 section names.
SECTION_FILTER_ALIASES: dict[str, set[str]] = {
    "summary": {"Professional Summary", "Objective"},
    "professional summary": {"Professional Summary"},
    "objective": {"Objective"},
    "skills": {"Skills", "Technical Skills"},
    "technical skills": {"Technical Skills"},
    "experience": {"Work Experience", "Professional Experience", "Internships"},
    "work experience": {"Work Experience"},
    "professional experience": {"Professional Experience"},
    "internships": {"Internships"},
    "education": {"Education"},
    "projects": {"Projects"},
    "certifications": {"Certifications"},
    "achievements": {"Achievements"},
    "publications": {"Publications"},
    "other": {"Other"},
}


def resolve_section_filters(requested_sections: list[str] | None) -> set[str] | None:
    """Resolve user-supplied section names/aliases into canonical section names."""
    if not requested_sections:
        return None

    resolved: set[str] = set()
    for raw in requested_sections:
        key = raw.strip().lower()
        if not key:
            continue
        if key in SECTION_FILTER_ALIASES:
            resolved.update(SECTION_FILTER_ALIASES[key])
        else:
            resolved.add(raw.strip())
    return resolved or None
