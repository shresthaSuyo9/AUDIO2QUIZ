from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Boolean, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

from config import DATABASE_URL, DATABASE_CONFIG

engine       = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base         = declarative_base()


#  Models 

class User(Base):
    """User model for authentication"""
    __tablename__ = "users"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username        = Column(String(50),  unique=True, index=True, nullable=False)
    email           = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active       = Column(Boolean,  default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)
    updated_at      = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class Transcription(Base):
    """Transcription model for storing audio transcriptions"""
    __tablename__ = "transcriptions"

    id                 = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id            = Column(Integer, index=True, nullable=False)
    username           = Column(String(50), index=True, nullable=False)
    filename           = Column(String(255), nullable=False)
    transcription_text = Column(Text, nullable=False)
    summary            = Column(Text, nullable=True)
    quiz_json          = Column(Text, nullable=True)
    language           = Column(String(20), nullable=True)
    duration           = Column(Integer, nullable=True)
    created_at         = Column(DateTime, default=datetime.utcnow)


#  Migrations 

def _run_migrations():
    """Run any pending DB column migrations safely."""
    with engine.connect() as conn:
        for col, col_type in [("quiz_json", "TEXT"), ("summary", "TEXT")]:
            try:
                conn.execute(text(f"ALTER TABLE transcriptions ADD COLUMN {col} {col_type};"))
                conn.commit()
                print(f"✓ Column '{col}' added successfully!")
            except Exception as e:
                if "already exists" in str(e):
                    print(f"✓ Column '{col}' already exists")
                else:
                    print(f"Migration note ({col}): {e}")


#  DB Session Dependency 

def get_db():
    """Database session dependency"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


#  Init 

print("Creating database tables...")
Base.metadata.create_all(bind=engine)
_run_migrations()
print("✓ Database tables ready!")