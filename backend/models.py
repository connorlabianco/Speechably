from datetime import datetime

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """A Google-authenticated user, or an anonymous per-browser guest (AUTH_MODE=guest)."""
    id = db.Column(db.Integer, primary_key=True)
    google_id = db.Column(db.String(255), unique=True, nullable=True)
    auth_provider = db.Column(db.String(20), default="google")
    email = db.Column(db.String(255), unique=True, nullable=True)
    name = db.Column(db.String(255))
    picture = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime, default=datetime.utcnow)

    analyses = db.relationship('Analysis', backref='user', lazy=True, cascade='all, delete-orphan')

    def __repr__(self):
        return f'<User {self.id} {self.auth_provider}>'


class Analysis(db.Model):
    """Analysis model to store speech analysis results"""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

    filename = db.Column(db.String(500))
    duration = db.Column(db.Float)

    emotion_segments = db.Column(db.JSON)
    transcription_data = db.Column(db.JSON)
    gemini_analysis = db.Column(db.JSON)

    dominant_emotion = db.Column(db.String(50))
    avg_wps = db.Column(db.Float)
    clarity_score = db.Column(db.Float)
    total_words = db.Column(db.Integer)

    emotion_metrics = db.Column(db.JSON)
    speech_clarity = db.Column(db.JSON)
    wps_data = db.Column(db.JSON)
    # Voice / words / perceived breakdown, conflicts and method notes.
    affect = db.Column(db.JSON)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Analysis {self.id} - {self.filename}>'


class PracticeSession(db.Model):
    """Practice conversation session with AI analysis"""
    __tablename__ = 'practice_session'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    duration = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    transcript = db.Column(db.JSON)
    summary = db.Column(db.Text)
    filler_word_count = db.Column(db.Integer)
    filler_words_breakdown = db.Column(db.JSON)
    key_strengths = db.Column(db.JSON)
    improvement_areas = db.Column(db.JSON)
    conversational_flow_score = db.Column(db.Float)
    topic_coherence = db.Column(db.String(50))
    engagement_level = db.Column(db.String(50))
    avg_response_length_words = db.Column(db.Integer)

    user = db.relationship('User', backref=db.backref('practice_sessions', lazy=True))

    def __repr__(self):
        return f'<PracticeSession {self.id} - User {self.user_id}>'

    def to_dict(self):
        return {
            'id': self.id,
            'duration': self.duration,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'summary': self.summary,
            'filler_word_count': self.filler_word_count,
            'filler_words_breakdown': self.filler_words_breakdown,
            'key_strengths': self.key_strengths,
            'improvement_areas': self.improvement_areas,
            'conversational_flow_score': self.conversational_flow_score,
            'topic_coherence': self.topic_coherence,
            'engagement_level': self.engagement_level,
            'avg_response_length_words': self.avg_response_length_words
        }


def migrate_sqlite():
    """Add columns introduced after the original schema (SQLite only, idempotent)."""
    engine = db.engine
    if engine.dialect.name != "sqlite":
        return
    insp = inspect(engine)
    with engine.begin() as conn:
        cols = {c["name"] for c in insp.get_columns("analysis")}
        if "affect" not in cols:
            conn.execute(text("ALTER TABLE analysis ADD COLUMN affect JSON"))
        ucols = {c["name"] for c in insp.get_columns("user")}
        if "auth_provider" not in ucols:
            conn.execute(text("ALTER TABLE user ADD COLUMN auth_provider VARCHAR(20) DEFAULT 'google'"))
