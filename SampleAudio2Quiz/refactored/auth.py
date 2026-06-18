import hashlib
from datetime import datetime, timedelta

import bcrypt
import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPBearer
from jwt.exceptions import PyJWTError, ExpiredSignatureError
from sqlalchemy.orm import Session

from config import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES
from database import User, get_db


security = HTTPBearer(auto_error=False)


#  Password Helpers 

def hash_password(password: str) -> str:
    """Hash password using SHA256 + bcrypt"""
    sha256_hash = hashlib.sha256(password.encode('utf-8')).hexdigest()
    salt        = bcrypt.gensalt()
    hashed      = bcrypt.hashpw(sha256_hash.encode('utf-8'), salt)
    return hashed.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password using SHA256 + bcrypt"""
    sha256_hash = hashlib.sha256(plain_password.encode('utf-8')).hexdigest()
    return bcrypt.checkpw(sha256_hash.encode('utf-8'), hashed_password.encode('utf-8'))


#  JWT Helpers 

def create_access_token(data: dict) -> str:
    """Create JWT access token"""
    to_encode = data.copy()
    expire    = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str):
    """Verify JWT token and return username"""
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        return username
    except (ExpiredSignatureError, PyJWTError):
        return None


#  Current User Dependency 

async def get_current_user(request: Request, db: Session = Depends(get_db)):
    """Get current authenticated user from cookie"""
    token = request.cookies.get("access_token")
    if not token:
        return None
    username = verify_token(token)
    if not username:
        return None
    return db.query(User).filter(User.username == username, User.is_active == True).first()