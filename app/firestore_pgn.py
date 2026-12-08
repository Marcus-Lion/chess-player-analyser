"""Optional durable storage for Chess.com PGN caches."""

import hashlib
import os
import uuid
import zlib


CHUNK_SIZE = 700_000


def get_store():
    if os.getenv("CHESSCOM_FIRESTORE_ENABLED", "").lower() not in ("1", "true", "yes"):
        return None
    from google.cloud import firestore

    project = os.getenv("GOOGLE_CLOUD_PROJECT") or None
    database = os.getenv("CHESSCOM_FIRESTORE_DATABASE") or None
    options = {"project": project}
    if database:
        options["database"] = database
    return FirestorePgnStore(firestore.Client(**options))


class FirestorePgnStore:
    def __init__(self, client):
        self.client = client

    def _document(self, username):
        key = hashlib.sha256(username.strip().lower().encode("utf-8")).hexdigest()
        return self.client.collection("chesscom_pgn").document(key)

    def get(self, username):
        document = self._document(username)
        snapshot = document.get()
        if not snapshot.exists:
            return None
        metadata = snapshot.to_dict()
        chunks = []
        for index in range(metadata["chunks"]):
            snapshot = document.collection("chunks").document(f'{metadata["generation"]}-{index}').get()
            if not snapshot.exists:
                raise ValueError("Incomplete Firestore PGN cache")
            chunks.append(snapshot.to_dict()["data"])
        data = zlib.decompress(b"".join(chunks))
        if hashlib.sha256(data).hexdigest() != metadata["sha256"]:
            raise ValueError("Corrupt Firestore PGN cache")
        return data.decode("utf-8")

    def put(self, username, pgn_text):
        document = self._document(username)
        data = pgn_text.encode("utf-8")
        compressed = zlib.compress(data)
        generation = uuid.uuid4().hex
        chunks = [compressed[i:i + CHUNK_SIZE] for i in range(0, len(compressed), CHUNK_SIZE)]
        for index, chunk in enumerate(chunks):
            document.collection("chunks").document(f"{generation}-{index}").set({"data": chunk})
        document.set({"generation": generation, "chunks": len(chunks), "sha256": hashlib.sha256(data).hexdigest()})