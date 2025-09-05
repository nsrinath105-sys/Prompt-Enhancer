# app.py — Streamlit Prompt Builder using OpenAI Responses API
# Docs used: OpenAI Python SDK README (Responses API is primary) — https://github.com/openai/openai-python
# This app collects Role, Context, Task and returns an improved prompt only (not the answer),
# rendered in 3 formats: plain text, XML, and JSON. It always appends a mandatory
# clarification instruction so that GPT asks to confirm assumptions before answering.

import os
import json
import textwrap
import streamlit as st
from openai import OpenAI, APIError

# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(
    page_title="Prompt Builder — OpenAI Responses API",
    page_icon="🧱",
)

st.title("Prompt Builder 🧱")
st.caption(
    "Generate an improved prompt from Role, Context, and Task using the latest OpenAI Responses API."
)

# -----------------------------
# Sidebar: About and small guide
# -----------------------------
with st.sidebar:
    st.subheader("About")
    st.write(
        "This tool creates a single improved prompt. It does not execute the prompt.\n"
        "Your API key is used only for this session and is never saved."
    )
    st.markdown("—")
    st.write("Models: `gpt-4o` for best quality, `gpt-4o-mini` for speed and cost.")

# -----------------------------
# Secure API key input (masked)
# -----------------------------
api_key = st.text_input(
    "Enter your OpenAI API key",
    type="password",
    placeholder="sk-...",
    help="Create/manage keys at https://platform.openai.com/api-keys",
)

# Optional model switcher
model = st.selectbox(
    "Choose model",
    options=["gpt-4o-mini", "gpt-4o"],
    index=0,
    help="Use gpt-4o for highest quality or gpt-4o-mini for lower cost.",
)

temp = st.slider("Creativity (temperature)", 0.0, 1.2, 0.3, 0.1)

# -----------------------------
# Inputs: Role, Context, Task
# -----------------------------
role = st.text_area(
    "Role",
    placeholder="e.g., You are a management consultant specialised in education policy in India",
)
context = st.text_area(
    "Context",
    placeholder=(
        "e.g., The audience is senior government officials. They prefer concise bullet points,"
        " examples from Indian states, and references to NEP 2020."
    ),
)
task = st.text_area(
    "Task",
    placeholder="e.g., Draft a one-page brief on how to scale foundational literacy in rural districts",
    height=120,
)

# -----------------------------
# Helper to build the system instructions for the Responses API
# -----------------------------
SYSTEM_INSTRUCTIONS = textwrap.dedent(
    """
    You are an expert prompt engineer. Given Role, Context, and Task, produce a single, refined prompt
    that another AI assistant will use to complete the Task. Do not answer the Task. Do not include XML or JSON.
    Requirements for the refined prompt:
    • Be clear about the persona implied by the Role.
    • Embed only the essential context and constraints that meaningfully guide the assistant.
    • Specify the expected format of the final answer (for example, bullets, sections, word limits) if helpful.
    • Include any domain-specific guardrails that avoid hallucinations and ask for citations where suitable.
    • Keep it concise but unambiguous.

    Output only the refined prompt as plain text. Do not add commentary. Do not wrap it in code fences.
    """
)

# This clause is appended locally to guarantee the clarification step appears in every output
MANDATORY_CLARIFICATION = (
    "\n\nMANDATORY STEP BEFORE ANSWERING: List the key assumptions you are making and ask 2–5 clarifying questions to confirm them. "
    "Do not proceed with a full solution until the user responds."
)

# -----------------------------
# Action: Generate
# -----------------------------
if st.button("Generate Enhanced Prompt", type="primary"):
    if not api_key:
        st.error("Please enter your OpenAI API key.")
        st.stop()
    if not role or not task:
        st.error("Please provide at least Role and Task. Context is optional but recommended.")
        st.stop()

    try:
        client = OpenAI(api_key=api_key)

        user_payload = textwrap.dedent(
            f"""
            Role: {role.strip()}
            Context: {context.strip() if context else '(none)'}
            Task: {task.strip()}
            """
        ).strip()

        response = client.responses.create(
            model=model,
            instructions=SYSTEM_INSTRUCTIONS,
            input=user_payload,
            temperature=float(temp),
            # Keep the prompt short. Increase if you want longer scaffolding.
            max_output_tokens=500,
        )

        refined = (response.output_text or "").strip()
        if not refined:
            raise APIError("Empty response from model")

        # Enforce the mandatory clarification instruction
        final_prompt = refined + MANDATORY_CLARIFICATION

        # Formats
        xml_prompt = (
            "<enhancedPrompt>\n"\
            f"  <![CDATA[{final_prompt}]]>\n"\
            "</enhancedPrompt>"
        )
        json_prompt = {"prompt": final_prompt}

        # Display results
        st.subheader("Improved Prompt — Plain Text")
        st.code(final_prompt)

        st.subheader("Improved Prompt — XML")
        st.code(xml_prompt, language="xml")

        st.subheader("Improved Prompt — JSON")
        st.code(json.dumps(json_prompt, indent=2), language="json")

    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

# -----------------------------
# Footer notes
# -----------------------------
st.info(
    "Tip: You can copy any of the three outputs above and paste into your next ChatGPT or API call.\n"
    "This app never executes the prompt, it only helps you craft it."
)

