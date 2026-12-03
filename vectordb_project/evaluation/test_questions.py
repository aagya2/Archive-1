import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from query_vector_db import (initialize_database, load_embedding_model,
                             generate_query_embedding)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--llm', action='store_true', help='Also generate answers with existing Ollama pipeline')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    questions = json.loads((HERE / 'questions.json').read_text(encoding='utf-8'))
    collection = initialize_database()
    model = load_embedding_model()
    if args.llm:
        from query_vector_with_LLM import build_context, ask_llm
    output = HERE / ('llm_results.json' if args.llm else 'retrieval_results.json')
    records = []
    for i, item in enumerate(questions, 1):
        q = item['question']
        print(f'\n[{i}/{len(questions)}] {item["id"]}: {q}', flush=True)
        record = {'id': item['id'], 'question': q}
        try:
            result = collection.query(query_embeddings=[generate_query_embedding(model, q)],
                                      n_results=min(args.top_k, collection.count()),
                                      include=['documents', 'metadatas', 'distances'])
            record['retrieved_chunks'] = []
            for rank, (cid, meta, dist) in enumerate(zip(result['ids'][0], result['metadatas'][0], result['distances'][0]), 1):
                hit = {'rank': rank, 'chunk_id': cid, 'source': meta.get('source_document'), 'title': meta.get('title'), 'similarity': float(1-dist)}
                record['retrieved_chunks'].append(hit)
                print(f"  {rank}. {cid} | {hit['source']} | {hit['similarity']:.4f}")
            if args.llm:
                record['answer'] = ask_llm(q, build_context(result))
                print(record['answer'])
        except Exception as exc:
            record['error'] = str(exc)
            print('ERROR:', exc)
        records.append(record)
        output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved {len(records)} results to {output}')

if __name__ == '__main__':
    main()
