# SHL Assessment Recommender Approach

## Design

The service is a stateless FastAPI application with two endpoints: `GET /health` and `POST /chat`. Each chat request includes the full conversation history, so the server does not store per-user state. The agent first applies deterministic rules to classify the turn as `CLARIFY`, `RECOMMEND`, `REFINE`, or `COMPARE`, then uses catalog retrieval and language generation to produce the response.

The response schema is fixed to `reply`, `recommendations`, and `end_of_conversation`. Recommendations are empty while clarifying or refusing, and contain 1-10 catalog-backed items once the agent commits to a shortlist.

## Catalog And Retrieval

The SHL product catalog is scraped offline with `httpx` and `BeautifulSoup4`, respecting `robots.txt` and using a one-second delay between requests. The scraper is restricted to Individual Test Solutions and writes static data to `data/catalog.json`; it is never called during API requests.

The index build step embeds each assessment using `sentence-transformers/all-MiniLM-L6-v2`. Documents combine the assessment name, description, test type, job levels, and duration. Vectors are normalized and stored in a FAISS `IndexFlatIP`, giving cosine-similarity retrieval. Runtime catalog access is handled by `CatalogStore`, which supports semantic search, exact/fuzzy name lookup for comparisons, and full catalog access.

## Agent Behavior

Before any language model call, the agent extracts role signals from the conversation: role title, seniority, domain, test type preferences, excluded types, duration, language, and remote-only preference. Vague requests are clarified instead of recommended on immediately. Specific requests trigger retrieval, filtering, reranking, and a shortlist. Refinement requests reuse the full conversation history and update constraints. Comparison requests look up named assessments and compare only fields from catalog entries.

Scope guardrails block prompt injection and off-topic topics such as salary, legal issues, lawsuits, discrimination, firing, and termination. The agent also forces a recommendation by turn 4 of user interaction to honor the 8-turn cap.

## Prompting And Grounding

The system prompt tells the model to act only as an SHL assessment advisor, never mention competitors, never invent URLs, and never recommend outside the provided catalog context. Each generation call receives the mode, extracted signals, recent conversation history, and retrieved catalog items with descriptions truncated for safety. Claude is used only for natural language generation; product selection is performed deterministically by retrieval and filters.

## Evaluation

The test suite covers schema compliance, `/health`, vague-query clarification, specific-query recommendations, prompt-injection refusal, turn-cap enforcement, mode classification, signal extraction, refinement detection, comparison detection, and scope blocking. Local smoke tests confirmed that `/health` returns `{"status":"ok"}`, vague first turns return no recommendations, and specific Java developer requests return real SHL catalog URLs.

## AI Tool Use

AI assistance was used to implement and review the code structure, tests, and documentation. The final behavior was verified locally with automated tests and endpoint smoke tests.
