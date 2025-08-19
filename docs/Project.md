# MVP Project Description: Face Detection → Registration (w/ Name) → “Is This You?” Online Check

## 0) Scope (MVP only)

Build a **minimal**, local tool (CLI or barebones script) that:

1. **Detects** a face from the webcam.
2. **Registers** a new user by full name + face embedding (if unknown).
3. **Fetches an online picture** of that person by name and asks “**Is this you?**”

No fancy UI, no look-alikes, no liveness, no multi-user dashboards—just the core loop.

---

## 1) Minimal User Flow

1. **Run**: `python app.py`
2. Webcam opens → detect face → compute embedding.
3. **Recognize or register**

   * If closest stored embedding ≥ threshold ⇒ print “Welcome, <name>.”
   * Else prompt: “I don’t recognize you. Enter full name to register:”

     * Capture 3–5 frames, average into one template, store `(name, embedding)`.
4. **Online check (“Is this you?”)**

   * Use the entered **full name** (or the recognized name) to query an **image search API** (e.g., Bing Image Search).
   * Download the first N images (e.g., 5). For each:

     * Detect a face, compute embedding, compare to the local template.
     * If similarity ≥ verify threshold ⇒ show the image’s URL and ask:
       “**Is this you? \[y/N]**”

       * If **y**: mark as verified (store URL + similarity); done.
       * If **n**: continue to next candidate.

---

## 2) Methods & Components (practical choices)

### 2.1 Face detection & embeddings

* **Library**: [InsightFace](https://github.com/deepinsight/insightface) (provides both detector and ArcFace embeddings).
* **Detector**: RetinaFace (via `insightface.app.FaceAnalysis`).
* **Embedding**: ArcFace (512-D, L2-normalized).
* **Similarity**: cosine similarity.

**Why:** single dependency gives detection + robust embeddings, easy ONNXRuntime/GPU fallback.

### 2.2 Storage (keep it simple)

* **SQLite** (single file `faces.db`) with two tables:

  * `users(id INTEGER PRIMARY KEY, full_name TEXT UNIQUE NOT NULL)`
  * `face_templates(user_id INTEGER, embedding BLOB NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(user_id) REFERENCES users(id))`
* **Embedding format**: store a single mean template (float32\[512]) per user as a BLOB (pickled NumPy array or raw bytes).

  > MVP note: for a few users, a linear scan over stored templates is fast enough; FAISS/pgvector not required yet.

### 2.3 Online image retrieval

* **Provider**: Bing Image Search API (official, TOS-compliant).
* **Queries**:

  * `"<Full Name>" headshot`
  * `"<Full Name>" portrait`
  * Optionally restrict with `site:linkedin.com` or `site:newsdomain.com` if useful.
* **Limit**: top 5–10 results to keep it deterministic and fast.
* **Download** thumbnails or full-size URLs transiently; **do not store** the images—store only the **URL** and the decision.

### 2.4 Thresholds (start values, tune later)

* **Recognition** (local DB): cosine similarity ≥ **0.65** ⇒ recognized.
* **Verification** (web image “Is this you?”): cosine similarity ≥ **0.60** ⇒ ask user.

  > Keep the verify threshold a bit looser than recognition so you don’t miss real matches; you still ask the human.

---

## 3) Minimal Commands (CLI)

* `python app.py register`
  Opens webcam, captures 3–5 frames, averages to a template, prompts for **full name**, saves to DB.

* `python app.py recognize`
  Captures one frame, matches against DB, prints recognized name or asks to run `register`.

* `python app.py check-online --name "Full Name"`
  Queries image API, iterates candidates, for each high-similarity result asks “Is this you? \[y/N]”; stores the URLs with the user record.

> A single `python app.py` can chain: detect → (recognize or register) → check-online.

---

## 4) Pseudocode (concise)

```python
# setup: insightface, sqlite3, requests, opencv, numpy
def get_embedding_from_webcam(n_frames=3):
    frames = capture_frames(n_frames)            # OpenCV VideoCapture
    faces = [detect_best_face(f) for f in frames]
    embs  = [encode(face) for face in faces if face is not None]
    return np.mean(np.stack(embs), axis=0) / np.linalg.norm(np.mean(np.stack(embs), axis=0))

def recognize_local(emb, db):
    best_name, best_sim = None, -1
    for (name, tmpl) in db.load_all_templates():
        sim = cosine(emb, tmpl)
        if sim > best_sim: best_name, best_sim = name, sim
    return best_name, best_sim

def register_user(full_name, db):
    emb = get_embedding_from_webcam(n_frames=5)
    db.insert_user_and_template(full_name, emb)

def check_online(full_name, user_emb, db):
    urls = bing_image_search(full_name, k=8)
    for url in urls:
        img = fetch_image(url)
        face = detect_best_face(img)
        if face is None: continue
        sim = cosine(encode(face), user_emb)
        if sim >= 0.60:
            print(f"Candidate: {url}")
            ans = input("Is this you? [y/N] ")
            db.record_candidate(full_name, url, float(sim), ans.lower().startswith("y"))
            if ans.lower().startswith("y"): break

def main():
    emb = get_embedding_from_webcam(n_frames=1)
    name, sim = recognize_local(emb, db)
    if sim >= 0.65:
        print(f"Welcome, {name}")
        check_online(name, db.get_template(name), db)
    else:
        full_name = input("Unrecognized. Enter full name to register: ").strip()
        register_user(full_name, db)
        check_online(full_name, db.get_template(full_name), db)
```

---

## 5) Error Handling & Edge Cases (MVP)

* **No face detected**: re-prompt capture (up to N retries); exit with a clear message.
* **Multiple faces in frame**: pick the **largest face** by bounding-box area.
* **No API key or network error**: skip online check; print “Online check unavailable.”
* **Image has no face**: skip the candidate.
* **Ambiguous names**: let the user add qualifiers: `--name "Alex Green (Seattle)"`.
* **Duplicate registration**: if name exists, ask to **overwrite** or **cancel**.

---

## 6) Data Kept (and not kept)

* **Kept**: `full_name`, one 512-D embedding (float32) as a BLOB, and for each online candidate: URL, similarity, user answer (yes/no).
* **Not kept by default**: raw webcam photos, downloaded web images (transient only).
* **Deletion** (simple): `python app.py delete --name "Full Name"` removes row(s).

---

## 7) Security / Privacy (right-sized for MVP)

* **Consent**: print a one-line notice before registration:
  “This stores a face embedding (not a photo) locally in `faces.db`. Proceed? \[y/N]”
* **Local-only**: DB stays on disk; no server required.
* **TOS compliance**: use **official image search APIs**; respect their terms; don’t scrape disallowed sites.
* **Off switch**: provide `delete` command; removing the DB file nukes all data.

---

## 8) Dependencies & Setup

* Python 3.10+
* `insightface`, `onnxruntime` (or `onnxruntime-gpu`), `opencv-python`, `numpy`, `requests`, `python-dotenv`, `sqlite3` (stdlib)
* `.env` file:

  ```
  BING_IMAGE_SEARCH_KEY=...    # required for online check
  BING_IMAGE_SEARCH_ENDPOINT=https://api.bing.microsoft.com/v7.0/images/search
  ```
* Run:

  ```
  pip install insightface onnxruntime opencv-python numpy requests python-dotenv
  python app.py
  ```

---

## 9) Out-of-Scope (explicitly)

* Fancy UI, liveness/anti-spoof, multi-factor auth, vector DB at scale, look-alikes, bulk crawling, cloud deployment, analytics.

If you want, I can turn this into a **single-file** starter (`app.py`) with SQLite schema creation + a minimal Bing Image Search client so you can run it locally right away.
