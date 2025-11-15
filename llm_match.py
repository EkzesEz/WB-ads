import json
import pandas as pd
from llama_cpp import Llama

system_prompt = """

You are a relevance judge.
Your task is to determine whether the product could reasonably satisfy the user's search intent.

If the product is even a little relevant to the search query, even if not a perfect match, respond YES.

Respond NO only if the product clearly, completely does not fit the meaning or intent of the query.

Be generous when deciding relevance.
Assume the user may accept similar models, variations, colors, sizes, or brands.

Output only one word: YES or NO.
Do not provide explanations, comments, or additional text.

Input format:
Product Title: <product_name>
Search Query: <query>

Output format:
YES or NO

"""

MODEL_PATH = "model/Llama-3.2-3B-Instruct-Q4_K_M.gguf"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=1024,
    n_gpu_layers=20,
    n_threads=4,
    n_batch=128,
    verbose=False
)

def get_matches(file_path):
    
    df = __get_dataframe(file_path)
    queries = __get_queries(df)

    output_dict = {}

    for i, query in enumerate(queries):
        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": query})
        
        response = llm.create_chat_completion(
            messages=messages,
            temperature=0,
            max_tokens=32
        )

        answer = response['choices'][0]['message']['content'].strip().upper()
        match = 1 if "YES" in answer else 0
        inquery = query.split('\n')[1].split('Search Query: ')[1]

        output_dict.update({inquery: match})
        print(f"Answer: {answer}, query: {inquery}")
        
    return output_dict

def __get_dataframe(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for kw in data["keywords"]["words"]["keywords"]:
        rows.append({
            "campaign_id": data["campaign_id"],
            "campaign_name": data["campaign_name"],
            "keyword": kw["keyword"],
            "count": kw["count"]
        })

    df = pd.DataFrame(rows)
    return df

def __get_queries(df):
    queries = []

    for i, row in df.iterrows():
        # print(row['campaign_name'], row['keyword'])
        query = f"Product Title: {row['campaign_name']}\nSearch Query: {row['keyword']}"
        queries.append(query)
    return queries