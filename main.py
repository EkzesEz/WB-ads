import time
from llama_cpp import Llama

MODEL_PATH = "model/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=1024,  # Уменьшили контекст для экономии VRAM
    n_gpu_layers=20,  # Максимум для 6 ГБ
    n_threads=4,  # Оптимально для 4-ядерного CPU
    n_batch=128,  # Уменьшаем размер батча
    verbose=False
)

queries = [
    "Who are you?",
    "Explain quantum computing in simple terms.",
    "Write a Python function for Fibonacci sequence.",
    "How does a neural network learn?",
    "Tell me a joke about AI."
]

messages = [{"role": "system", "content": "You are a concise assistant."}]

for i, query in enumerate(queries):
    messages.append({"role": "user", "content": query})
    
    start = time.time()
    response = llm.create_chat_completion(
        messages=messages,
        temperature=0.7,
        max_tokens=150  # Ограничили длину ответа
    )
    gen_time = time.time() - start
    tokens = len(response['choices'][0]['message']['content'].split())
    
    print(f"🔹 Запрос {i+1}: {gen_time:.2f} сек | Токенов: {tokens}")
    messages.append(response["choices"][0]["message"])  # Сохраняем контекст