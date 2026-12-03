import argparse
import re
from datetime import date

import psycopg
import yaml
from openai import OpenAIError

from rag import PROJECT_DIR, ServiceError, embed, openai_client, openai_failure, settings


def read_articles(folder):
    articles = []
    seen_ids = set()
    for path in sorted(folder.glob("*.md")):
        opening, _, rest = path.read_text(encoding="utf-8-sig").partition("\n")
        front, closing, body = rest.partition("\n---\n")
        if opening != "---" or not closing or not body.strip():
            raise ValueError(f"Missing metadata or article text in {path.name}.")
        metadata = yaml.safe_load(front)
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid metadata in {path.name}.")

        doc_id = metadata.get("doc_id")
        title = metadata.get("title")
        status = metadata.get("status")
        if not isinstance(doc_id, str) or not re.fullmatch(r"KB-\d{3}", doc_id):
            raise ValueError(f"Invalid document ID in {path.name}.")
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate document ID {doc_id}.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Missing title for {doc_id}.")
        if status not in ("current", "deprecated", "unverified"):
            raise ValueError(f"Unknown status for {doc_id}.")
        effective_date = date.fromisoformat(str(metadata.get("effective_date", "")))
        articles.append((doc_id, title.strip(), status, effective_date, body.strip()))
        seen_ids.add(doc_id)
    return articles


def write_articles(database, articles, vectors):
    rows = [(*article, str(vector)) for article, vector in zip(articles, vectors, strict=True)]
    with psycopg.connect(database, connect_timeout=5) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_articles (
                doc_id text PRIMARY KEY,
                title text NOT NULL,
                status text NOT NULL CHECK (status = 'current'),
                effective_date date NOT NULL,
                body text NOT NULL,
                embedding vector(1536) NOT NULL
            )
            """
        )
        # Refresh the full snapshot atomically, including articles that were removed or retired.
        connection.execute("LOCK TABLE kb_articles IN SHARE ROW EXCLUSIVE MODE")
        connection.execute("DELETE FROM kb_articles")
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO kb_articles (doc_id, title, status, effective_date, body, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                """,
                rows,
            )


def main():
    parser = argparse.ArgumentParser(description="Load the supplied Markdown articles into pgvector.")
    parser.parse_args()

    try:
        articles = read_articles(PROJECT_DIR / "kb")
        current = [article for article in articles if article[2] == "current"]
        if not current:
            raise ValueError("No current Markdown articles were found in kb/.")

        database, _ = settings()
        client = openai_client()
        vectors = embed(client, [article[4] for article in current])
        write_articles(database, current, vectors)
    except (OSError, ValueError, yaml.YAMLError, ServiceError) as error:
        parser.exit(1, f"Ingest failed. {error}\n")
    except psycopg.Error:
        parser.exit(1, "Ingest failed. Check that the local Postgres service is running and has pgvector.\n")
    except OpenAIError as error:
        parser.exit(1, f"Ingest failed. {openai_failure(error)}\n")

    print(f"Indexed {len(current)} current articles, one embedding per article.")
    for doc_id, title, status, _, _ in articles:
        if status == "current":
            print(f"  {doc_id}  {title}")
        else:
            print(f"  Skipped {doc_id} ({status})")


if __name__ == "__main__":
    main()

