import pytest, os, wave, struct, tempfile, numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from main import app, Base, get_db, hash_password, User

TEST_DB_URL = "sqlite:///./test_audio2quiz.db"
engine = create_engine(TEST_DB_URL,
    connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(scope="session", autouse=True)
def create_tables():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

@pytest.fixture(scope="function")
def db():
    db = TestingSessionLocal()
    yield db
    db.close()

@pytest.fixture(scope="function")
def client():
    return TestClient(app)

@pytest.fixture(scope="function")
def auth_client(client, db):
    db.query(User).filter(
        User.username == "testuser").delete()
    db.commit()
    u = User(username="testuser",
             email="test@test.com",
             hashed_password=hash_password("testpass"),
             is_active=True)
    db.add(u)
    db.commit()
    client.post("/api/login",
        data={"username":"testuser","password":"testpass"})
    return client

@pytest.fixture
def tmp_wav(tmp_path):
    path = str(tmp_path / "test.wav")
    samples = [int(32767 * __import__('math').sin(
        2 * 3.14159 * 440 * t / 16000))
        for t in range(16000)]
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(
            struct.pack(f"<{len(samples)}h", *samples))
    return path

@pytest.fixture
def sample_wav(tmp_wav):
    return tmp_wav