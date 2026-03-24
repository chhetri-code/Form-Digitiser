import json
from openai import OpenAI
from models import InsuranceFormData
from utils import TOOLS, build_tool_handlers


OCR_PROMPT = """You are a helpful assistant who excels at processing insurance forms.

You will be given an image of a hand-filled insurance form. Your job is to OCR the data into the given structured format.
Fill out the fields as exactly as possible. If a written character could possibly be ambiguous (i.e. l or 1, o or 0), 
include all possibilities in the field separated by "OR", especially for email addresses.
"""

REFINEMENT_PROMPT = """You are a helpful assistant who excels at processing insurance forms.

You will be given a JSON representation of an OCR'd document. Consider which fields are ambiguous and reason about 
how to fill them in. Fill any missing fields that are possible to infer from existing data, or search the web. 
If you cannot fill a field, reason about why.

Use the tools provided if necessary to clarify the results. If the OCR system has provided two possibilities, 
do your best to definitively pick which option is correct.
"""


def run_stage1_ocr(client: OpenAI, image_base64: str, media_type: str) -> tuple[dict, str]:
    """
    Stage 1: Use GPT-4.1 vision to extract structured data from the form image.
    Returns (parsed_dict, raw_json_string)
    """
    messages = [
        {"role": "system", "content": OCR_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Here is a photo of the form filled out by the user:"},
                {
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{image_base64}",
                    "detail": "auto",
                },
            ],
        },
    ]

    response = client.responses.parse(
        model="gpt-4.1-2025-04-14",
        input=messages,
        text_format=InsuranceFormData,
        temperature=0,
    )

    parsed = response.output_parsed
    raw_json = json.dumps(json.loads(parsed.model_dump_json()), indent=2)
    return json.loads(raw_json), raw_json


def run_stage2_reasoning(
    client: OpenAI,
    s1_json: str,
    use_mock_email: bool = True,
    log_callback=None,
) -> tuple[dict, list[str]]:
    """
    Stage 2: Use o4-mini with tool calling to refine and validate the OCR output.
    Returns (parsed_dict, reasoning_summaries)
    
    log_callback: optional function(str) to stream progress messages to UI
    """
    tool_handlers = build_tool_handlers(use_mock_email=use_mock_email)

    messages = [
        {"role": "system", "content": REFINEMENT_PROMPT},
        {"role": "user", "content": s1_json},
    ]

    summaries = []
    reasoning_texts = []

    while True:
        if log_callback:
            log_callback(f"🔄 Requesting completion (turn {len(summaries) + 1})...")

        response = client.responses.parse(
            model="o4-mini-2025-04-16",
            input=messages,
            tools=TOOLS,
            text_format=InsuranceFormData,
            reasoning={"summary": "auto"},
        )

        # Collect reasoning summaries
        if response.output and hasattr(response.output[0], "summary"):
            summary = response.output[0].summary
            summaries.append(summary)
            for item in summary:
                reasoning_texts.append(item.text)

        # If no tool call needed, we're done
        if response.output_parsed is not None:
            if log_callback:
                log_callback("✅ Final result received.")
            result = json.loads(response.output_parsed.model_dump_json())
            return result, reasoning_texts

        # Handle tool calls
        reasoning_msg, tool_call = response.output
        messages.append(reasoning_msg)
        messages.append({
            "id": tool_call.id,
            "call_id": tool_call.call_id,
            "type": tool_call.type,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
        })

        try:
            args = json.loads(tool_call.arguments)
        except Exception:
            args = {}

        if tool_call.name in tool_handlers:
            result = tool_handlers[tool_call.name](**args)
            if log_callback:
                log_callback(f"🔧 Tool `{tool_call.name}({args})` → `{result}`")
            messages.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": str(result),
            })
        else:
            if log_callback:
                log_callback(f"⚠️ Unknown tool: {tool_call.name}")
