"""One-off: clone all documents + chunks from a source project to a target project.

Usage:
    .venv/bin/python clone_project.py <source_id> <target_name>

Re-uses existing embeddings — no LLM/embedding cost, no network. Each chunk is
just an INSERT … SELECT under a new document_id.
"""
import sys
from app.db import db


def clone(source_project_id: int, target_name: str) -> dict:
    with db() as conn:
        # 1) ensure target project exists
        row = conn.execute(
            "SELECT id FROM projects WHERE name = %s", (target_name,)
        ).fetchone()
        if row:
            target_id = row[0]
            created_target = False
        else:
            target_id = conn.execute(
                "INSERT INTO projects (name, description) VALUES (%s, %s) RETURNING id",
                (target_name, f"Clone of project {source_project_id}"),
            ).fetchone()[0]
            created_target = True

        # 2) clone every document, mapping old_id -> new_id
        src_docs = conn.execute(
            """
            SELECT id, filename, title, source_type, source_url
            FROM documents WHERE project_id = %s ORDER BY id
            """,
            (source_project_id,),
        ).fetchall()

        if not src_docs:
            return {
                "target_project_id": target_id,
                "created_target": created_target,
                "docs_copied": 0,
                "chunks_copied": 0,
            }

        chunks_copied = 0
        for old_id, filename, title, source_type, source_url in src_docs:
            new_id = conn.execute(
                """
                INSERT INTO documents (filename, title, source_type, source_url, project_id)
                VALUES (%s, %s, %s, %s, %s) RETURNING id
                """,
                (filename, title, source_type, source_url, target_id),
            ).fetchone()[0]

            cur = conn.execute(
                """
                INSERT INTO chunks (document_id, chunk_index, content, embedding, metadata)
                SELECT %s, chunk_index, content, embedding, metadata
                FROM chunks WHERE document_id = %s
                """,
                (new_id, old_id),
            )
            chunks_copied += cur.rowcount

        return {
            "target_project_id": target_id,
            "created_target": created_target,
            "docs_copied": len(src_docs),
            "chunks_copied": chunks_copied,
        }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    source = int(sys.argv[1])
    target_name = sys.argv[2]
    result = clone(source, target_name)
    print(result)
