import download_data
import extract_mentions
import rules
import ml_model
import llm
import evaluate


def main():
    print("Step 1: downloading papers and GEO dates")
    download_data.main()
    print("Step 2: finding the sentences that mention each dataset")
    extract_mentions.main()
    print("Step 3: rules")
    rules.main()
    print("Step 4: machine learning model")
    ml_model.main()
    print("Step 5: LLM")
    llm.main()
    print("Step 6: evaluation and final predictions")
    evaluate.main()


if __name__ == "__main__":
    main()
