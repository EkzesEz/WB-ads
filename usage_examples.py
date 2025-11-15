from llm_match import get_matches
import json


if __name__ == "__main__":
    file_path = "files/1.json"

    result_dict = get_matches(file_path)

    with open("matches.json", 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)