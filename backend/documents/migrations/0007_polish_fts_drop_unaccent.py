from django.db import migrations

REINDEX_POLISH_CHUNKS = """
UPDATE documents_documentchunk AS chunk
   SET search_vector = to_tsvector('polish', chunk.content)
  FROM documents_document AS document
 WHERE document.id = chunk.document_id
   AND document.language = 'polish';
"""


def set_polish_mapping(*dictionaries: str) -> str:
    return f"""
ALTER TEXT SEARCH CONFIGURATION polish
    ALTER MAPPING FOR word, asciiword, hword, hword_part, asciihword
    WITH {", ".join(dictionaries)};
"""


class Migration(migrations.Migration):
    dependencies = [
        ("documents", "0006_polish_fts_dictionary_order"),
    ]

    operations = [
        migrations.RunSQL(
            sql=set_polish_mapping("polish_hunspell", "simple") + REINDEX_POLISH_CHUNKS,
            reverse_sql=set_polish_mapping("polish_hunspell", "unaccent", "simple")
            + REINDEX_POLISH_CHUNKS,
        )
    ]
