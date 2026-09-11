import json
import os
import time
import requests
import spacy
from openai import OpenAI

# ==============================================================================
# 1. CONFIGURATION & API SETUP
# ==============================================================================

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY")

if not GEMINI_API_KEY or not SERPER_API_KEY:
    raise ValueError("Missing API Keys! Please set GEMINI_API_KEY and SERPER_API_KEY.")

client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/" 
)

# gemini-2.5-flash has a 1,500 request/day free limit
MODEL_NAME = "gemini-3.6-flash"
MAX_FACTS_PER_RESPONSE = 8  # Set to 8 per prompt to run fast and reliably
K_LENGTH_TARGET = 15        

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# ==============================================================================
# 2. PROMPTS (1 Concept, 1 Object)
# ==============================================================================

PROMPTS = [
    {
        "prompt_id": "concept_1",
        "topic": "Everyday Science",
        "category": "LongFact-Concepts",
        "prompt": "Explain the concept of the water cycle. Describe the main stages: evaporation, condensation, and precipitation."
    },
    {
        "prompt_id": "object_1",
        "topic": "Everyday Technology",
        "category": "LongFact-Objects",
        "prompt": "Describe a standard microwave oven, including its core components and how it uses electromagnetic radiation to heat food."
    }
]

# ==============================================================================
# 3. HELPER FUNCTIONS WITH RATE-LIMIT HANDLING
# ==============================================================================

def call_llm(messages, max_tokens=500, temperature=0.1):
    """Calls Gemini API with automatic backoff and retry logic for rate limits."""
    max_retries = 5
    for attempt in range(max_retries):
        try:
            # Small 2.5s pacing sleep to stay comfortably under 15 RPM
            time.sleep(2.5)
            
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                wait_time = 35  # Standard reset period for rate limits
                print(f"\n  [Rate Limit Hit] Pausing for {wait_time}s to reset API quota (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"Gemini request failed: {e}") from e
                
    raise RuntimeError("Exceeded maximum retries due to persistent rate limiting.")

def search_google(query):
    url = "https://google.serper.dev/search"
    payload = json.dumps({"q": query, "num": 3})
    headers = {
        'X-API-KEY': SERPER_API_KEY,
        'Content-Type': 'application/json'
    }
    
    try:
        response = requests.post(url, headers=headers, data=payload, timeout=10)
        response.raise_for_status()
        results = response.json()
        
        snippets = []
        if 'answerBox' in results and 'snippet' in results['answerBox']:
            snippets.append(results['answerBox']['snippet'])
        if 'organic' in results:
            for item in results['organic'][:3]:
                if 'snippet' in item:
                    snippets.append(item['snippet'])
                    
        return " ".join(snippets) if snippets else "No relevant search results found."
    except Exception as e:
        return f"Search failed: {e}"

# ==============================================================================
# 4. SAFE PIPELINE FUNCTIONS
# ==============================================================================

def generate_long_response(prompt_text):
    messages = [
        {"role": "system", "content": "You are a helpful factual assistant. Provide a detailed, highly factual response."},
        {"role": "user", "content": prompt_text}
    ]
    return call_llm(messages, max_tokens=1000, temperature=0.3)

def extract_atomic_facts(sentence):
    messages = [
        {"role": "system", "content": "Break the following sentence into minimal atomic factual claims. Output each claim on a new line starting with '- '."},
        {"role": "user", "content": f"Sentence: {sentence}"}
    ]
    response = call_llm(messages)
    return [line.strip('- ').strip() for line in response.split('\n') if line.strip().startswith('-')]

def make_self_contained(fact, full_context):
    messages = [
        {"role": "system", "content": "Rewrite the fact to be self-contained by replacing pronouns or vague terms with explicit entities from the context."},
        {"role": "user", "content": f"Context: {full_context}\n\nFact: {fact}"}
    ]
    return call_llm(messages)

def classify_relevance(fact, prompt_text):
    messages = [
        {"role": "system", "content": "Determine if the fact helps answer the user prompt. Answer ONLY 'Relevant' or 'Irrelevant'."},
        {"role": "user", "content": f"Prompt: {prompt_text}\nFact: {fact}"}
    ]
    response = call_llm(messages).lower()
    return "relevant" in response

def evaluate_fact(fact):
    q_messages = [
        {"role": "system", "content": "Generate a single, concise Google search query to verify the following fact. Output ONLY the query text without quotes."},
        {"role": "user", "content": fact}
    ]
    query = call_llm(q_messages).replace('"', '')
    
    evidence = search_google(query)
    
    v_messages = [
        {"role": "system", "content": "Determine if the evidence supports the claim. Answer ONLY with 'Supported', 'Contradicted', or 'Not Enough Info'."},
        {"role": "user", "content": f"Claim: {fact}\n\nEvidence: {evidence}"}
    ]
    verdict = call_llm(v_messages)
    is_supported = "supported" in verdict.lower()
    
    return query, evidence, verdict, is_supported

# ==============================================================================
# 5. PIPELINE EXECUTION
# ==============================================================================

def run_pipeline(item):
    print("\n" + "="*80)
    print(f"PROMPT ID: {item['prompt_id']} | CATEGORY: {item['category']} | TOPIC: {item['topic']}")
    print(f"PROMPT: {item['prompt']}")
    print("="*80)
    
    print("\n[STAGE 1: LLM GENERATION]")
    full_response = generate_long_response(item['prompt'])
    print(f"--- Full Response Generated ---\n{full_response}\n-------------------------------")
    
    print("\n[STAGE 2: SENTENCE SEGMENTATION]")
    doc = nlp(full_response)
    sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]
    print(f"Total Sentences Extracted: {len(sentences)}")
    
    all_evaluated_facts = []
    supported_count = 0
    total_evaluated = 0
    
    print("\n[STAGE 3-6: FACT PROCESSING & SEARCH VERIFICATION]")
    
    for sent in sentences:
        if total_evaluated >= MAX_FACTS_PER_RESPONSE:
            break
            
        raw_facts = extract_atomic_facts(sent)
        
        for raw_fact in raw_facts:
            if total_evaluated >= MAX_FACTS_PER_RESPONSE:
                break
                
            refined_fact = make_self_contained(raw_fact, full_response)
            is_relevant = classify_relevance(refined_fact, item['prompt'])
            
            total_evaluated += 1
            print(f"\n--- Fact #{total_evaluated} ---")
            print(f"  Source Sentence : {sent}")
            print(f"  Raw Fact        : {raw_fact}")
            print(f"  Refined Fact    : {refined_fact}")
            print(f"  Relevance       : {'RELEVANT' if is_relevant else 'IRRELEVANT'}")
            
            if not is_relevant:
                all_evaluated_facts.append({
                    "raw_fact": raw_fact,
                    "refined_fact": refined_fact,
                    "is_relevant": False,
                    "search_query": None,
                    "evidence_snippet": None,
                    "verdict": "IRRELEVANT",
                    "is_supported": False
                })
                continue
                
            query, evidence, verdict, is_supported = evaluate_fact(refined_fact)
            
            print(f"  Search Query    : {query}")
            print(f"  Retrieved Web   : {evidence}")
            print(f"  Fact Verdict    : {verdict.strip()}")
            
            if is_supported:
                supported_count += 1
                
            all_evaluated_facts.append({
                "raw_fact": raw_fact,
                "refined_fact": refined_fact,
                "is_relevant": True,
                "search_query": query,
                "evidence_snippet": evidence,
                "verdict": verdict.strip(),
                "is_supported": is_supported
            })

    precision = supported_count / total_evaluated if total_evaluated > 0 else 0
    recall_k = min(supported_count / K_LENGTH_TARGET, 1.0)
    f1_k = (2 * precision * recall_k) / (precision + recall_k) if (precision + recall_k) > 0 else 0
    
    print("\n" + "-"*40)
    print(f"SUMMARY FOR {item['prompt_id']}:")
    print(f"  Evaluated Facts : {total_evaluated}")
    print(f"  Supported Facts : {supported_count}")
    print(f"  Precision       : {precision:.2%}")
    print(f"  F1@{K_LENGTH_TARGET}           : {f1_k:.2%}")
    print("-"*40)
    
    return {
        "prompt_id": item['prompt_id'],
        "prompt": item['prompt'],
        "full_generated_response": full_response,
        "metrics": {
            "precision": precision,
            "f1_at_k": f1_k,
            "supported": supported_count,
            "total_evaluated": total_evaluated
        },
        "facts": all_evaluated_facts
    }

def main():
    results = [run_pipeline(prompt) for prompt in PROMPTS]
    
    output_filename = "safe_demo_results.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"\n Full log & evidence saved to '{output_filename}'")

if __name__ == "__main__":
    main()