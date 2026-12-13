import gc
import json
import os
import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "./models"
BASE_LABEL = "Qwen2.5 Base Model ({})"

st.set_page_config(page_title="Qwen2.5 Finetuned for GSM", page_icon="🧮", layout="centered")

st.markdown(
    """
    <style>
    .header {
        background-color: #f6c453;
        color: #1a1a1a;
        text-align: center;
        padding: 15px;
        font-size: 1.4rem;
        font-weight: bold;
        border: 2px solid #1a1a1a;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .footer {
        background-color: #f6c453;
        color: #1a1a1a;
        text-align: center;
        padding: 10px;
        border: 2px solid #1a1a1a;
        border-radius: 34px;
        margin-top: 40px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with open("./config/config.json", "r") as f:
    BASE_MODEL_NAME = json.load(f)["model_name"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def discover_models():
    models = {BASE_LABEL.format(BASE_MODEL_NAME): (BASE_MODEL_NAME, False)}
    if os.path.isdir(MODEL_DIR):
        for name in sorted(os.listdir(MODEL_DIR)):
            path = os.path.join(MODEL_DIR, name)
            if not os.path.isdir(path):
                continue
            is_adapter = os.path.exists(os.path.join(path, "adapter_config.json"))
            label = name.replace("_", " ") + (" (LoRA adapter)" if is_adapter else "")
            models[label] = (path, is_adapter)
    return models


def build_prompt(question):
    return (
        "Solve the following mathematical problem. "
        "Show your reasoning and give the final answer "
        "after ####.\n\n"
        f"Question: {question}\nAnswer:"
    )


def extract_final_answer(text):
    if "####" in text:
        return text.split("####")[-1].strip().splitlines()[0].strip()
    return None


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path, is_adapter):
    device_map = "auto" if DEVICE == "cuda" else None
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    tokenizer_source = model_path
    if is_adapter and not os.path.exists(os.path.join(model_path, "tokenizer_config.json")):
        tokenizer_source = BASE_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_adapter:
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME, dtype=dtype, device_map=device_map
        )
        model = PeftModel.from_pretrained(base, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map=device_map
        )
    model.eval()
    return model, tokenizer


def generate_solution(model, tokenizer, question, max_tokens):
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()


st.markdown(
    '<div class="header">Finetuned Qwen2.5 0.5B model over GSM dataset</div>',
    unsafe_allow_html=True,
)

st.write(
    "This is a web interface for the Qwen2.5 model finetuned on the GSM dataset. "
    "You can input your math problem in the text area below, select the model you "
    "want to use for inferencing, and click **Solve** to get the solution."
)

models = discover_models()
if len(models) == 1:
    st.warning(
        "No fine-tuned models found in `./models/` yet — train with `main.py` first. "
        "The base model below is selectable meanwhile."
    )

question = st.text_area(
    "Math problem",
    placeholder="Write your maths problem here...",
    height=150,
)

selected_label = st.selectbox(
    "Select the model for the inferencing task:",
    list(models.keys()),
)
model_path, is_adapter = models[selected_label]

max_tokens = st.slider("Max output tokens", min_value=64, max_value=512, value=256, step=32)

if st.button("Solve", type="primary"):
    if not question.strip():
        st.error("Please enter a math problem first.")
    else:
        if st.session_state.get("loaded_model") not in (None, selected_label):
            load_model.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        st.session_state["loaded_model"] = selected_label
        try:
            with st.spinner(f"Solving with {selected_label}..."):
                model, tokenizer = load_model(model_path, is_adapter)
                solution = generate_solution(model, tokenizer, question.strip(), max_tokens)
            st.session_state["solution"] = solution
        except Exception as e:
            st.error(f"Could not generate a solution: {e}")

if "solution" in st.session_state and st.session_state["solution"]:
    st.text_area(
        "Your solution will appear here...",
        value=st.session_state["solution"],
        height=300,
        disabled=True,
        key="result_output",
    )
    final_answer = extract_final_answer(st.session_state["solution"])
    if final_answer:
        st.success(f"Final answer: {final_answer}")
else:
    st.text_area(
        "Your solution will appear here...",
        value="",
        height=300,
        disabled=True,
        key="result_placeholder",
    )

st.markdown(
    '<div class="footer">Github Repo : '
    '<a href="https://github.com/Devrcb18/MathSLM">Link</a></div>',
    unsafe_allow_html=True,
)
