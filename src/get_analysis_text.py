import json 

def main():
    # load the decreased_confidence_6_grammatical_errors.jsonl
    with open("/home/ubuntu/ray/confidinterp/data/decreased_confidence_6_grammatical_errors.jsonl", "r") as f:
        for line in f:
            data = json.loads(line)
            print(data["analysis_text"])
            print("--------------------------------")

    

if __name__ == "__main__":
    main()
