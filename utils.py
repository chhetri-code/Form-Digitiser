import base64
import re
import urllib.request


def encode_image_to_base64(uploaded_file) -> str:
    """Convert a Streamlit UploadedFile to base64 string."""
    return base64.b64encode(uploaded_file.read()).decode("utf-8")


def get_image_media_type(uploaded_file) -> str:
    """Infer media type from uploaded file name."""
    name = uploaded_file.name.lower()
    if name.endswith(".png"):
        return "image/png"
    elif name.endswith(".jpg") or name.endswith(".jpeg"):
        return "image/jpeg"
    elif name.endswith(".webp"):
        return "image/webp"
    elif name.endswith(".gif"):
        return "image/gif"
    return "image/png"


# ─── Tool Implementations ────────────────────────────────────────────────────

def validate_email_real(email: str) -> bool:
    """
    Basic email format validation.
    For production: integrate with an email verification API
    like Hunter.io, ZeroBounce, or NeverBounce.
    """
    pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def search_web_mock(query: str) -> str:
    """
    Mock web search. Replace with a real search API in production.
    e.g., SerpAPI, Bing Search API, or Google Custom Search.
    """
    if "855 Brannan" in query:
        return "855 Brannan St, San Francisco, CA 94103, San Francisco County"
    return "No results found."


def build_tool_handlers(use_mock_email: bool = True) -> dict:
    """Return tool handler functions."""
    if use_mock_email:
        def email_handler(email: str) -> bool:
            # Demo: jsmithl@gmail.com resolves as valid
            if email == "jsmithl@gmail.com":
                return True
            return False
    else:
        email_handler = validate_email_real

    return {
        "validate_email": email_handler,
        "search_web": search_web_mock,
    }


TOOLS = [
    {
        "type": "function",
        "name": "validate_email",
        "description": "Check if an email address is valid and exists.",
        "parameters": {
            "type": "object",
            "properties": {
                "email": {
                    "type": "string",
                    "description": "The email address to validate.",
                }
            },
            "required": ["email"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "search_web",
        "description": "Perform a web search to look up addresses, zip codes, or other missing data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]
