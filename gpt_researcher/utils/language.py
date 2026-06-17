"""Helpers for report language configuration."""

AUTO_LANGUAGE_VALUES = {
    "auto",
    "automatic",
    "detect",
    "detected",
    "same",
    "same_as_query",
    "same-as-query",
    "match_query",
    "match-query",
    "query",
}

def _same_as_query_language_instruction(query: str | None = None) -> str:
    query_context = ""
    if query and query.strip():
        query_context = f' The original user research query is: "{query.strip()}".'

    return (
        "the same language as the user's original research query."
        f"{query_context} Detect the dominant language from that original query "
        "text and write the entire output exclusively in that language, including "
        "section titles, table headers, recommendations, conclusions, and "
        "reference labels. Keep source titles and direct quotes in their original "
        "language only when necessary."
    )


SAME_AS_QUERY_LANGUAGE_INSTRUCTION = _same_as_query_language_instruction()

VIETNAMESE_DIACRITICS = set(
    "ăâđêôơư"
    "áàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệ"
    "íìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
)


def appears_vietnamese(text: str | None) -> bool:
    """Return True when text contains clear Vietnamese orthography."""
    normalized = (text or "").lower()
    return any(char in VIETNAMESE_DIACRITICS for char in normalized)


def appears_english(text: str | None) -> bool:
    """Return True when text looks like an English/ASCII Latin query."""
    normalized = (text or "").strip().lower()
    if not normalized or appears_vietnamese(normalized):
        return False

    letters = [char for char in normalized if "a" <= char <= "z"]
    if not letters:
        return False

    latin_chars = sum(1 for char in normalized if ("a" <= char <= "z") or char.isspace())
    return latin_chars / max(len(normalized), 1) > 0.6


def detect_query_language(query: str | None) -> str | None:
    """Best-effort concrete language detection for common app queries."""
    if appears_vietnamese(query):
        return "Vietnamese"
    if appears_english(query):
        return "English"
    return None


def language_matched_fallback(latest_user_message: str | None) -> str:
    """Return an empty-response fallback in the user's apparent language."""
    if appears_vietnamese(latest_user_message):
        return "Xin lỗi, tôi không thể tạo câu trả lời phù hợp. Vui lòng thử hỏi lại."
    return "I apologize, but I couldn't generate a proper response. Please try asking your question again."


def resolve_report_language(configured_language: str | None, query: str | None = None) -> str:
    """Return the concrete language instruction used by report prompts."""
    language = (configured_language or "auto").strip()
    if language.lower() in AUTO_LANGUAGE_VALUES:
        detected_language = detect_query_language(query)
        if detected_language:
            return detected_language
        return _same_as_query_language_instruction(query)
    return language
