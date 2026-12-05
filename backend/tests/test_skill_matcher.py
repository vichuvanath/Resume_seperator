"""Unit tests for rule-based skill matching and BM25 tokenization."""

from app.services.skill_matcher import SkillMatcher
from app.utils.tokenizer import tokenize_for_bm25


def test_skill_matcher_exact_alias_and_boundary_protection():
    matcher = SkillMatcher()

    # 'javascript' must NOT match 'java'
    js_only = matcher.extract_skills("Experienced in JavaScript and React.js")
    assert "javascript" in js_only
    assert "react" in js_only
    assert "java" not in js_only

    # Aliases: postgres -> postgresql, ml -> machine_learning
    result = matcher.match_query_to_text(
        query="Python developer with PostgreSQL, React, and Machine Learning",
        candidate_text="Skills: Python, Postgres, React.js, ML",
    )
    assert set(result.matched_skills) == {"python", "postgresql", "react", "machine_learning"}
    assert result.missing_skills == []
    assert result.match_score > 0.9


def test_skill_matcher_identifies_missing_skills_and_never_invents():
    matcher = SkillMatcher()
    result = matcher.match_query_to_text(
        query="Python developer with FastAPI and PostgreSQL",
        candidate_text="Skills: Java, Spring Boot, MySQL",
    )
    assert result.matched_skills == []
    assert set(result.missing_skills) == {"python", "fastapi", "postgresql"}
    assert result.match_score == 0.0


def test_tokenizer_preserves_technical_tokens_and_bigrams():
    tokens = tokenize_for_bm25("C++ C# Node.js Machine Learning Python Python")
    assert "c++" in tokens
    assert "c#" in tokens
    assert "node.js" in tokens
    assert "machine_learning" in tokens
    # Repeated keywords are preserved for BM25 TF
    assert tokens.count("python") == 2
