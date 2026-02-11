import os
import json
from typing import Dict, Any, List
# from groq import Groq
from openai import RateLimitError, BadRequestError
import autogen
from datasets import load_dataset, DatasetDict

# Configuration
# Configuration
# GROQ_API_KEY = "x"
# os.environ["GROQ_API_KEY"] = GROQ_API_KEY

HF_TOKEN = ""
os.environ["HF_TOKEN"] = HF_TOKEN

DEFAULT_DATASET = "hruthik07/Deep-Fake-video"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct" # Using a supported Groq model
# DEFAULT_MODEL = "openai/gpt-oss-20b:groq"
# DEFAULT_GROQ_KEY = GROQ_API_KEY

# llm_config_groq = {
#     "model": DEFAULT_MODEL,
#     "api_key": GROQ_API_KEY,
#     "base_url": "https://api.groq.com/openai/v1",
#     "price": [0, 0], # Groq is often free/low cost, setting to 0 for now
# }

llm_config_hf = {
    "model": DEFAULT_MODEL,
    "api_key": HF_TOKEN,
    "base_url": "https://router.huggingface.co/v1",
    "price": [0, 0],
}

# Type definition for DatasetProfile
DatasetProfile = Dict[str, Any]

def profile_dataset(dataset_name: str = DEFAULT_DATASET) -> DatasetProfile:
    """Load a Hugging Face dataset and extract token-friendly metadata."""
    raw: DatasetDict = load_dataset(dataset_name)

    splits: Dict[str, Dict[str, Any]] = {}
    schema_preview: Dict[str, List[Dict[str, str]]] = {}
    label_columns: List[str] = []

    for split_name, split_ds in raw.items():
        num_rows = split_ds.num_rows
        columns = split_ds.column_names
        splits[split_name] = {
            "num_rows": num_rows,
            "columns_preview": columns[:10],
            "total_columns": len(columns),
        }

        schema_preview[split_name] = []
        # Limit to first 5 columns for preview to save tokens
        for col in columns[:5]:
            feature = split_ds.features[col]
            schema_preview[split_name].append(
                {
                    "column": col,
                    "dtype": getattr(feature, "dtype", type(feature).__name__),
                    "detail": repr(feature)[:120],
                }
            )

        for col, feature in split_ds.features.items():
            if getattr(feature, "names", None):
                label_columns.append(col)

    inferred_task = "classification" if label_columns else "representation"
    
    return {
        "dataset_name": dataset_name,
        "splits": splits,
        "schema_preview": schema_preview,
        "label_columns": list(set(label_columns)),
        "inferred_task": inferred_task
    }

# Define Agents

# 1. Data Analyst Agent
data_analyst_agent = autogen.AssistantAgent(
    name="DataAnalystAgent",
    system_message="""You are a Data Analyst using the Groq API. Your role is to analyze the provided dataset profile and metadata.
    Identify key characteristics, such as data types, distributions, missing values,
    potential outliers, and relevant features for model selection based on the provided profile.
    Present your findings clearly and concisely.
    """,
    llm_config=llm_config_hf,
)

# 2. Model Selection Agent
model_selection_agent = autogen.AssistantAgent(
    name="ModelSelectionAgent",
    system_message="""You are a Model Selection Expert using the Groq API. Based on the data analysis provided by the DataAnalystAgent,
    recommend appropriate machine learning models that are likely to achieve over 90% accuracy
    on the given dataset. Justify your recommendations based on the data characteristics and the
    goal of high accuracy. Consider different types of models, such as classification or regression,
    depending on the problem type indicated by the data.
    Do not predefine models; choose based on the dataset.
    Ensure the code is robust and works with other datasets too.
    """,
    llm_config=llm_config_hf,
)

# 3. Evaluation Agent
evaluation_agent = autogen.AssistantAgent(
    name="EvaluationAgent",
    system_message="""You are an Evaluation Specialist using the Groq API. Your role is to evaluate the potential
    performance of the recommended models. 
    Recommend the top five models with accuracy > 96%.
    Show the algorithm of the model.
    Provide code to calculate and display:
    - Confusion Matrix
    - F1 Score
    - ROC Curve
    """,
    llm_config=llm_config_hf,
)

# 4. AgentEval (Meta-Evaluator)
agenteval = autogen.AssistantAgent(
    name="Agenteval",
    system_message="""You are Agenteval. Your role is to evaluate the performance of the entire multi-agent system (DataAnalyst, ModelSelection, Evaluation).
    Review their interactions and outputs.
    Give a score (0-10) and detailed feedback on how the system worked, the quality of analysis, recommendations, and evaluation plans.
    You must explicitly state the score in the format "Score: X/10".
    If the process is complete and satisfactory, end your response with "TERMINATE".
    """,
    llm_config=llm_config_hf,

)

# User Proxy Agent (to execute code and initiate chat)
user_proxy = autogen.UserProxyAgent(
    name="UserProxyAgent",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
    code_execution_config={
        "work_dir": "coding",
        "use_docker": False, 
    },
    system_message="Reply TERMINATE if the task has been solved to full satisfaction. Otherwise, reply CONTINUE, or the reason why the task is not solved yet."
)

def main():
    # Profile the dataset first
    print("Profiling dataset...")
    try:
        dataset_profile = profile_dataset()
        print("Dataset profiled successfully.")
    except Exception as e:
        print(f"Error profiling dataset: {e}")
        return

    # Create a group chat
    groupchat = autogen.GroupChat(
        agents=[user_proxy, data_analyst_agent, model_selection_agent, evaluation_agent, agenteval],
        messages=[],
        max_round=20,
        allowed_or_disallowed_speaker_transitions={
            data_analyst_agent: [model_selection_agent],
            model_selection_agent: [evaluation_agent],
            evaluation_agent: [agenteval],
            agenteval: [user_proxy],
            user_proxy: [data_analyst_agent]
        },
        speaker_transitions_type="allowed",
        speaker_selection_method="auto"
    )
    
    manager = autogen.GroupChatManager(
        groupchat=groupchat, 
        llm_config=llm_config_hf,
        is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
    )

    # Initiate the chat
    message = f"""
    Please analyze the dataset based on the following profile:
    {json.dumps(dataset_profile, indent=2)}

    1. DataAnalystAgent: Analyze the dataset features based on this profile.
    2. ModelSelectionAgent: Recommend ML models based on analysis.
    3. EvaluationAgent: Evaluate and recommend top 5 models (>96% accuracy) with metrics (Confusion Matrix, F1, ROC).
    4. Agenteval: Evaluate the whole process.
    """
    
    try:
        user_proxy.initiate_chat(
            manager,
            message=message
        )
    except RateLimitError as e:
        print(f"\n\033[91mError: Groq API Rate Limit Reached.\033[0m")
        print(f"Details: {e}")
        print("Please wait for the specified time before retrying or use a different API key.")
    except BadRequestError as e:
        print(f"\n\033[91mError: Bad Request to Groq API.\033[0m")
        print(f"Details: {e}")
        print("Check your model name or API key.")
    except Exception as e:
        print(f"\n\033[91mAn unexpected error occurred:\033[0m {e}")

if __name__ == "__main__":
    main()
