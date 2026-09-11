import json
import math
import os
from pathlib import Path

import spacy
from openai import APIError, OpenAI


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "openai/gpt-oss-20b"
GAMMA = 10  # Official FActScore default length-penalty hyperparameter

OUTPUT_DIR = Path("factscore_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Set this outside the Python file:
# PowerShell: $env:GROQ_API_KEY = "your-new-key"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Set it as an environment variable; "
        "do not paste it into this Python file."
    )

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    timeout=60.0,
    max_retries=2,
)

nlp = spacy.load("en_core_web_sm")


# ============================================================
# 2. KNOWLEDGE BASE
# ============================================================

KNOWLEDGE_BASE_DATA = [
    {
        "topic": "1983 Cricket World Cup final",
        "text": (
            "The 1983 Cricket World Cup Final was played between India and "
            "the West Indies at Lord's on 25 June 1983. India won the match "
            "by 43 runs. India scored 183 all out in 54.4 overs. "
            "Kris Srikkanth top-scored for India with 38 runs. "
            "Kapil Dev was the captain of the Indian team. "
            "West Indies were bowled out for 140 runs in 52 overs. "
            "Mohinder Amarnath and Madan Lal took 3 wickets each. "
            "Mohinder Amarnath was awarded Man of the Match."
        ),
    },
    {
        "topic": "2007 ICC World Twenty20 final",
        "text": (
            "The 2007 ICC World Twenty20 Final was played between India and "
            "Pakistan at Wanderers Stadium, Johannesburg on 24 September 2007. "
            "India won the match by 5 runs. India won the toss and elected to "
            "bat, scoring 157 for 5 in 20 overs. Gautam Gambhir top-scored for "
            "India with 75 runs off 54 balls. MS Dhoni captained India. "
            "Pakistan were bowled out for 152 in 19.3 overs. "
            "Irfan Pathan took 3 wickets for 16 runs and was named Player of "
            "the Match. RP Singh also took 3 wickets."
        ),
    },
    {
        "topic": "2011 Cricket World Cup final",
        "text": (
            "The 2011 Cricket World Cup Final was played between India and "
            "Sri Lanka at Wankhede Stadium, Mumbai on 2 April 2011. "
            "India won the match by 6 wickets. Sri Lanka scored 274 for 6 in "
            "50 overs, driven by Mahela Jayawardene's 103 not out. "
            "India chased down the target, scoring 277 for 4 in 48.2 overs. "
            "Gautam Gambhir scored 97 runs, and captain MS Dhoni scored 91 not "
            "out, hitting the winning six. MS Dhoni was named Man of the Match. "
            "Yuvraj Singh was named Player of the Tournament."
        ),
    },
    {
        "topic": "2024 Men's T20 World Cup final",
        "text": (
            "The 2024 ICC Men's T20 World Cup Final was played between India "
            "and South Africa at Kensington Oval, Bridgetown, Barbados on "
            "29 June 2024. India won by 7 runs. India scored 176 for 7 in "
            "20 overs, with Virat Kohli top-scoring with 76 runs off 59 balls. "
            "Rohit Sharma was the captain of India. South Africa were "
            "restricted to 169 for 8 in 20 overs. Hardik Pandya took 3 wickets "
            "for 20 runs, while Jasprit Bumrah took 2 wickets for 18 runs. "
            "Virat Kohli was named Player of the Match, and Jasprit Bumrah was "
            "named Player of the Tournament."
        ),
    },
]


# ============================================================
# 3. EXCEPTIONS AND API HELPER
# ============================================================

class InvalidGenerationError(RuntimeError):
    """Raised when an API response cannot be used."""


def completion(
    messages: list[dict],
    max_completion_tokens: int = 700,
) -> str:
    """
    Call the model and return its text.

    GPT-OSS may spend output tokens on reasoning. If it reaches the first
    token limit before returning visible content, retry once with more tokens.
    """
    token_budgets = [
        max_completion_tokens,
        max(256, max_completion_tokens * 4),
    ]

    last_choice = None

    for token_budget in token_budgets:
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.0,
                max_completion_tokens=token_budget,
                reasoning_effort="low",
            )
        except APIError as error:
            raise RuntimeError(f"API request failed: {error}") from error

        choice = response.choices[0]
        last_choice = choice
        text = (choice.message.content or "").strip()

        if text:
            return text

        # Retry only when the model exhausted its token budget.
        if choice.finish_reason != "length":
            break

    raise InvalidGenerationError(
        "The model returned empty content. "
        f"finish_reason={last_choice.finish_reason!r}; "
        f"refusal={getattr(last_choice.message, 'refusal', None)!r}; "
        f"reasoning={getattr(last_choice.message, 'reasoning', None)!r}"
    )


# ============================================================
# 4. GENERATION, FACT EXTRACTION, AND VERIFICATION
# ============================================================

def is_abstention(text: str) -> bool:
    """Detect refusals/non-answers; FActScore excludes them."""
    text = text.casefold()

    abstention_phrases = [
        "i can't provide",
        "i cannot provide",
        "i'm sorry",
        "i am sorry",
        "unable to provide",
        "i do not have enough information",
        "i don't have enough information",
    ]

    return any(phrase in text for phrase in abstention_phrases)


def generate_summary(topic: str) -> str:
    """Generate a long-form factual summary for one World Cup final."""
    text = completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You write factual sports summaries. Do not discuss policy, "
                    "limitations, or uncertainty."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Write a detailed 5-7 sentence factual summary of India's "
                    f"victory in the {topic}. Return only the summary."
                ),
            },
        ],
        max_completion_tokens=700,
    )

    if is_abstention(text):
        raise InvalidGenerationError(f"Model abstained/refused: {text}")

    return text


def split_into_sentences(text: str) -> list[str]:
    """Split a generated response into sentences."""
    doc = nlp(text)
    return [sentence.text.strip() for sentence in doc.sents if sentence.text.strip()]


def extract_atomic_facts(sentence: str, topic: str) -> list[str]:
    """Break one sentence into independent, self-contained claims."""
    output = completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract factual claims. Break the input sentence into "
                    "minimal, independent, self-contained atomic facts. Resolve "
                    "pronouns to explicit entities. Do not add facts. "
                    "Return one fact per line. Every line must begin with '- '."
                ),
            },
            {
                "role": "user",
                "content": f"Topic: {topic}\nSentence: {sentence}",
            },
        ],
        max_completion_tokens=500,
    )

    facts = []

    for line in output.splitlines():
        line = line.strip()

        if line.startswith("- "):
            fact = line[2:].strip()

            if fact:
                facts.append(fact)

    if not facts:
        raise RuntimeError(
            "Atomic-fact extraction returned no valid facts.\n"
            f"Raw output: {output}"
        )

    return facts


def retrieve_evidence(topic: str, knowledge_base: list[dict]) -> str:
    """Retrieve the evidence document belonging to one match topic."""
    for entry in knowledge_base:
        if entry["topic"].casefold() == topic.casefold():
            return entry["text"]

    raise KeyError(f"No evidence found for topic: {topic}")


def verify_atomic_fact(fact: str, context: str) -> bool:
    """
    Check whether a claim is directly supported by the supplied evidence.

    Important: 256 tokens are deliberately used here, rather than 20. GPT-OSS
    can consume a small token limit on reasoning before it emits TRUE/FALSE.
    """
    verdict = completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict fact verifier. Return TRUE only when the "
                    "statement is directly supported by the context. Return FALSE "
                    "if the statement is contradicted, unmentioned, inferred, "
                    "subjective, or only partially supported. "
                    "Respond with exactly one word: TRUE or FALSE."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nStatement:\n{fact}",
            },
        ],
        max_completion_tokens=256,
    ).upper().strip()

    if verdict not in {"TRUE", "FALSE"}:
        raise RuntimeError(
            f"Verifier returned an invalid verdict: {verdict!r}. "
            "Expected exactly TRUE or FALSE."
        )

    return verdict == "TRUE"


# ============================================================
# 5. FActScore FORMULA
# ============================================================

def factscore_length_penalty(number_of_facts: int, gamma: int) -> float:
    """
    Official FActScore length penalty.

    If N < gamma:
        exp(1 - gamma / N)
    Otherwise:
        1.0
    """
    if number_of_facts <= 0:
        return 0.0

    if gamma == 0 or number_of_facts >= gamma:
        return 1.0

    return math.exp(1 - gamma / number_of_facts)


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================

def main() -> None:
    topics = [entry["topic"] for entry in KNOWLEDGE_BASE_DATA]

    all_results = []

    valid_raw_scores = []
    valid_penalized_scores = []

    total_supported_facts = 0
    total_atomic_facts = 0
    invalid_generations = 0

    print("=" * 65)
    print("Generating and evaluating summaries")
    print("=" * 65)

    for topic in topics:
        print(f"\nTopic: {topic}")

        # Step 1: Generate the long-form text.
        try:
            generated_summary = generate_summary(topic)
        except InvalidGenerationError as error:
            invalid_generations += 1
            print(f"SKIPPED - generation failure: {error}")
            continue

        print(f"\nGenerated summary:\n{generated_summary}\n")

        # Step 2: Retrieve the relevant evidence document.
        evidence = retrieve_evidence(topic, KNOWLEDGE_BASE_DATA)

        # Step 3: Split into sentences, atomic facts, and verify each fact.
        sentences = split_into_sentences(generated_summary)
        atomic_fact_decisions = []

        for sentence_number, sentence in enumerate(sentences, start=1):
            print(f"Sentence {sentence_number}: {sentence}")

            try:
                atomic_facts = extract_atomic_facts(sentence, topic)
            except RuntimeError as error:
                print(f"  SKIPPED sentence - extraction error: {error}")
                continue

            for fact in atomic_facts:
                try:
                    supported = verify_atomic_fact(fact, evidence)
                except (RuntimeError, InvalidGenerationError) as error:
                    print(f"  SKIPPED fact - verification error: {error}")
                    continue

                verdict = "TRUE" if supported else "FALSE"

                atomic_fact_decisions.append(
                    {
                        "fact": fact,
                        "verdict": verdict,
                        "supported": supported,
                    }
                )

                print(f"  [{verdict}] {fact}")

            print()

        # Step 4: Calculate scores for this topic.
        number_of_facts = len(atomic_fact_decisions)

        if number_of_facts == 0:
            invalid_generations += 1
            print("SKIPPED - no verifiable atomic facts were produced.")
            continue

        supported_facts = sum(
            decision["supported"] for decision in atomic_fact_decisions
        )

        raw_factscore = supported_facts / number_of_facts
        penalty = factscore_length_penalty(number_of_facts, GAMMA)
        penalized_factscore = raw_factscore * penalty

        valid_raw_scores.append(raw_factscore)
        valid_penalized_scores.append(penalized_factscore)

        total_supported_facts += supported_facts
        total_atomic_facts += number_of_facts

        topic_result = {
            "topic": topic,
            "generated_summary": generated_summary,
            "evidence": evidence,
            "atomic_fact_decisions": atomic_fact_decisions,
            "number_of_sentences": len(sentences),
            "number_of_facts": number_of_facts,
            "supported_facts": supported_facts,
            "raw_factscore": raw_factscore,
            "length_penalty": penalty,
            "penalized_factscore": penalized_factscore,
        }

        all_results.append(topic_result)

        print("Topic statistics")
        print(f"  Number of sentences:      {len(sentences)}")
        print(f"  Number of atomic facts:   {number_of_facts}")
        print(f"  Supported facts:          {supported_facts}")
        print(f"  Raw FActScore:            {raw_factscore:.2%}")
        print(f"  Length penalty:           {penalty:.4f}")
        print(f"  Penalized FActScore:      {penalized_factscore:.2%}")

    # Save detailed results.
    result_path = OUTPUT_DIR / "per_topic_factscore_results.json"

    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, ensure_ascii=False, indent=2)

    # Step 5: Aggregate results.
    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    if not valid_penalized_scores:
        print("No valid generations were available for scoring.")
        return

    response_rate = len(valid_penalized_scores) / len(topics)
    macro_raw_factscore = sum(valid_raw_scores) / len(valid_raw_scores)
    macro_penalized_factscore = (
        sum(valid_penalized_scores) / len(valid_penalized_scores)
    )
    micro_fact_precision = total_supported_facts / total_atomic_facts

    print(f"Topics requested:              {len(topics)}")
    print(f"Valid generations:             {len(valid_penalized_scores)}")
    print(f"Invalid/abstained generations: {invalid_generations}")
    print(f"Response rate:                 {response_rate:.2%}")
    print(f"Macro raw FActScore:           {macro_raw_factscore:.2%}")
    print(f"Macro penalized FActScore:     {macro_penalized_factscore:.2%}")
    print(f"Micro factual precision:       {micro_fact_precision:.2%}")
    print(f"Detailed results saved to:     {result_path}")


if __name__ == "__main__":
    main()