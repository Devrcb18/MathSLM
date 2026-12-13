import mlflow
import mlflow.pytorch as torch
import mlflow.transformers
import dagshub 
from datasets import load_dataset
device = "cuda" if torch.cuda.is_available() else "cpu"
import huggingface_hub as hf
from huggingface_hub import login
import os
from dotenv import load_dotenv
load_dotenv()
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging 
import json 
from .config import cofig 
#-----------------------------Params and logging---------------------------------
with open("./config.json", "r") as f:
    params = json.load(f)
model_name = params["model_name"]
device = "cuda" if torch.cuda.is_available() else "cpu"

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger('Finetunning_SLM')
logger.setLevel('DEBUG')
console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')
log_file_path = os.path.join(log_dir, 'Finetunning_SLM.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)

hf_token = os.getenv("hf_token")
try:
    if hf_token:
        login(hf_token)
        print(f" {hf.whoami().get('name')} logged in ")
    logger.debug("running on device:", device)
except Exception as e:
    logger.error(f"Error during login or device setup: {e}")
    raise e


#----------------------------Load tokenizer and model---------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "cuda" else torch.float32,  
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    logger.info(f"Loaded model: {model_name}")
except Exception as e:
    logger.error(f"Error loading model: {e}")

#----------------------------Load dataset---------------------------------
train = load_dataset("openai/gsm8k", "main",split='train')
test = load_dataset("openai/gsm8k", "main",split='test')
logger.info(f"Training samples: {len(train)}")
logger.info(f"Testing samples: {len(test)}")
#----------------------------Training Args---------------------------------

TRAINING_CONFIGS = {
    "LoRA args": {
        "r": 16,
        "alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_dropout": 0.05,
        "learning_rate": 2e-4
    },

    "QLoRA args": {
        "r": 16,
        "alpha": 32,
        "learning_rate": 2e-4,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_dropout": 0.05,
        "load_in_4bit": True
    },

    "32 rank args": {
        "r": 32,
        "alpha": 64,
        "learning_rate": 1e-4
    }
}





#----------------------------Dagshub and MLFlow Experiments---------------------------------
try:
        dagshub.init(repo_owner="Devrcb18",repo_name="MathSLM",mlflow=True)
        logger.info("dagshub initialized successfully")
        print("MLflow Tracking URI:", mlflow.get_tracking_uri())
        mlflow.set_experiment("clickbait-classification")
        mlflow.autolog(disable=True)
    except Exception as E:
        logger.warning(f"dagshub initialization failed: {E}")
        MLFLOW_ENABLED = False







#----------------------------Saving models ---------------------------------










