import pytest, jwt, numpy as np
from main import (
    hash_password, verify_password,
    create_access_token, verify_token,
    _transcribe_file, _get_duration, load_wav_file,
    generate_summary, generate_quiz_with_claude,
    answer_question_from_context,
    extract_key_facts, generate_mcq_question,
    generate_true_false_question,
    generate_fill_blank_question,
    SECRET_KEY, ALGORITHM
)

def test_hash_password_returns_string():          # UT-01
    r = hash_password("secret")
    assert isinstance(r, str) and len(r) > 0

def test_verify_password_correct():               # UT-02
    h = hash_password("mypassword123")
    assert verify_password("mypassword123", h)

def test_verify_password_wrong():                 # UT-03
    h = hash_password("correctpass")
    assert not verify_password("wrongpass", h)

def test_create_access_token():                   # UT-04
    token = create_access_token({"sub":"testuser"})
    p = jwt.decode(token, SECRET_KEY,
                   algorithms=[ALGORITHM])
    assert p["sub"] == "testuser"

def test_verify_token_valid():                    # UT-05
    token = create_access_token({"sub":"admin"})
    assert verify_token(token) == "admin"

def test_verify_token_invalid():                  # UT-06
    assert verify_token("bad.token.here") is None

def test_transcribe_file_returns_text(tmp_wav):   # UT-07
    r = _transcribe_file(tmp_wav)
    assert "text" in r and isinstance(r["text"],str)

def test_get_duration_positive(tmp_wav):          # UT-08
    d = _get_duration(tmp_wav)
    assert isinstance(d, int) and d >= 0

def test_generate_summary_nonempty():             # UT-09
    text = ("Photosynthesis converts sunlight into "
            "glucose using carbon dioxide and water.")
    r = generate_summary(text)
    assert isinstance(r, str) and len(r) > 0

def test_quiz_question_fields():                  # UT-10
    q = generate_quiz_with_claude("Lecture. "*30, 3)
    keys = {"question","options","correct_answer",
            "type","explanation"}
    for item in q["questions"]:
        assert keys.issubset(item.keys())

def test_chat_returns_answer():                   # UT-11
    tx = "Mitochondria is the powerhouse of cell."
    r = answer_question_from_context(
        "What is mitochondria?", tx, "", [])
    assert isinstance(r, str) and len(r) > 0

def test_fill_blank_has_blank_and_options():      # UT-12
    f = extract_key_facts(
        "Photosynthesis produces glucose in plants.")
    q = generate_fill_blank_question(f[0], "hard")
    if q:
        assert "_____" in q["question"]
        assert len(q["options"])==4

def test_load_wav_file_returns_float32(tmp_wav):  # UT-13
    a = load_wav_file(tmp_wav, target_sr=16000)
    assert a.dtype==np.float32 and len(a)>0

def test_register_duplicate_username(client,db):  # UT-14
    client.post("/api/register",data={
        "username":"dup","email":"a@b.com",
        "password":"pass123"})
    r = client.post("/api/register",data={
        "username":"dup","email":"c@d.com",
        "password":"pass123"})
    assert r.status_code==400
    assert "already exists" in r.json()["detail"]

def test_login_valid_credentials(client):         # UT-15
    client.post("/api/register",data={
        "username":"usr19","email":"u@u.com",
        "password":"securepass"})
    r = client.post("/api/login",data={
        "username":"usr19","password":"securepass"})
    assert r.status_code==200
    assert "access_token" in r.cookies

def test_transcribe_rejects_non_wav(auth_client): # UT-16
    f = {"file":("t.txt",b"not audio","text/plain")}
    r = auth_client.post("/transcribe",files=f)
    assert r.status_code==400
    assert "WAV" in r.json()["detail"]