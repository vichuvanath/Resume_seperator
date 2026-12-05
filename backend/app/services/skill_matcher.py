"""Rule-based skill matching with exact and alias matching and boundary protection."""

import re
from dataclasses import dataclass
from typing import Optional

from app.config import settings
from app.utils.skill_dictionary import DEFAULT_SKILL_DICTIONARY


@dataclass(frozen=True)
class SkillMatchResult:
    """Result of matching query skills against candidate resume text."""

    requested_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    match_score: float


def _build_pattern(term: str) -> re.Pattern[str]:
    """Build a case-insensitive boundary-aware regex for a skill term.

    Uses negative lookbehind/lookahead on alphanumeric/underscore/+/./# characters
    so 'java' never matches 'javascript' and 'c' never matches 'c++'.
    """
    escaped = re.escape(term.strip().lower())
    return re.compile(rf"(?<![a-z0-9_+#.]){escaped}(?![a-z0-9_+#.])", re.IGNORECASE)


class SkillMatcher:
    """Matches skills in queries and resumes using a configurable dictionary."""

    def __init__(
        self,
        skill_dictionary: Optional[dict[str, list[str]]] = None,
        exact_weight: Optional[float] = None,
        alias_weight: Optional[float] = None,
    ) -> None:
        self.skill_dictionary = skill_dictionary or DEFAULT_SKILL_DICTIONARY
        self.exact_weight = (
            exact_weight if exact_weight is not None else settings.skill_exact_match_weight
        )
        self.alias_weight = (
            alias_weight if alias_weight is not None else settings.skill_alias_match_weight
        )

        # Pre-compile patterns: canonical_name -> (exact_patterns, alias_patterns)
        self._compiled: dict[str, tuple[list[re.Pattern[str]], list[re.Pattern[str]]]] = {}
        for canonical, variants in self.skill_dictionary.items():
            exact_pats: list[re.Pattern[str]] = []
            alias_pats: list[re.Pattern[str]] = []
            canonical_norm = canonical.lower().replace("_", " ")
            for variant in variants:
                pat = _build_pattern(variant)
                if variant.lower() == canonical.lower() or variant.lower() == canonical_norm:
                    exact_pats.append(pat)
                else:
                    alias_pats.append(pat)
            if not exact_pats:
                exact_pats.append(_build_pattern(canonical_norm))
            self._compiled[canonical] = (exact_pats, alias_pats)

    def extract_skills(self, text: str) -> dict[str, str]:
        """Extract skills present in text, returning {canonical_skill: 'exact' | 'alias'}."""
        if not text:
            return {}

        found: dict[str, str] = {}
        for canonical, (exact_pats, alias_pats) in self._compiled.items():
            if any(pat.search(text) for pat in exact_pats):
                found[canonical] = "exact"
            elif any(pat.search(text) for pat in alias_pats):
                found[canonical] = "alias"
        return found

    def match_query_to_text(self, query: str, candidate_text: str) -> SkillMatchResult:
        """Compare skills requested in ``query`` against ``candidate_text``."""
        requested_map = self.extract_skills(query)
        requested_skills = list(requested_map.keys())
        if not requested_skills:
            return SkillMatchResult(
                requested_skills=[],
                matched_skills=[],
                missing_skills=[],
                match_score=0.0,
            )

        candidate_skills = self.extract_skills(candidate_text)
        matched: list[str] = []
        missing: list[str] = []
        weighted_sum = 0.0

        for skill in requested_skills:
            match_kind = candidate_skills.get(skill)
            if match_kind == "exact":
                matched.append(skill)
                weighted_sum += self.exact_weight
            elif match_kind == "alias":
                matched.append(skill)
                weighted_sum += self.alias_weight
            else:
                missing.append(skill)

        max_possible = len(requested_skills) * self.exact_weight
        score = min(1.0, weighted_sum / max_possible) if max_possible > 0 else 0.0

        return SkillMatchResult(
            requested_skills=requested_skills,
            matched_skills=matched,
            missing_skills=missing,
            match_score=score,
        )
