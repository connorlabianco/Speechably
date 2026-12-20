import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime
from functools import wraps

from flask import Blueprint, current_app, jsonify, redirect, request, send_file, url_for
from flask_login import current_user, login_required, login_user, logout_user
from werkzeug.utils import secure_filename

from models import Analysis, PracticeSession, User, db
from services import jobs
from services.gemini_service import DEFAULT_MODELS, GeminiError, GeminiService, key_from_request
from utils.pdf_generator import SpeechAnalysisPDF

api_bp = Blueprint('api', __name__)

ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'webm', 'mkv', 'm4a', 'mp3', 'wav', 'ogg'}
MAX_SECONDS = float(os.environ.get("MAX_AUDIO_SECONDS", "900"))


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ------------------------------------------------------------ rate limiting
_hits = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limit(name: str, limit_env: str, default: int, window: int):
    """Small in-memory sliding-window limiter, per user (single-process deploys)."""
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            limit = int(os.environ.get(limit_env, default))
            uid = current_user.get_id() if current_user.is_authenticated else request.remote_addr
            key = (name, uid)
            now = time.time()
            with _hits_lock:
                q = _hits[key]
                while q and now - q[0] > window:
                    q.popleft()
                if len(q) >= limit:
                    return jsonify({'error': 'Too many requests. Try again in a few minutes.'}), 429
                q.append(now)
            return fn(*args, **kwargs)
        return wrapper
    return deco


def keyless_enabled() -> bool:
    """Keyless mode: analysis runs on local open models when the user has no Gemini key."""
    return os.environ.get("KEYLESS_MODE", "1").strip().lower() not in ("0", "false", "no", "off", "")


def require_chat_key(req) -> str:
    """Chat and practice conversation always need a Gemini key (there is no local chat model)."""
    key = key_from_request(req)
    if not key:
        raise GeminiError("The coach chat and practice conversation need a Gemini API key. "
                          "Add your own key (free from Google AI Studio) to use them; "
                          "the analysis itself works without one.", 400, "missing_key")
    return key


def gemini_errors(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except GeminiError as e:
            return jsonify({'error': str(e), 'code': e.code}), e.status
    return wrapper


# ------------------------------------------------------------------- auth
@api_bp.route('/auth-config')
def auth_config():
    return jsonify({
        'mode': current_app.config['AUTH_MODE'],
        'google_enabled': bool(current_app.config.get('GOOGLE_OAUTH')),
        'byok': True,
        'server_key': bool(os.environ.get("SERVER_GEMINI_API_KEY")),
    })


@api_bp.route('/capabilities')
def capabilities():
    """What the frontend can offer without a key. Never loads a model."""
    from services import text_affect, transcribe_local
    tm = text_affect.get_text_affect_model()
    return jsonify({
        'keyless': keyless_enabled(),
        'text_model': tm.model_id if tm.configured else None,
        'whisper_model': os.environ.get('WHISPER_MODEL', transcribe_local.DEFAULT_MODEL),
        'gemini_models': list(DEFAULT_MODELS),
    }), 200


@api_bp.get('/models')
def model_status():
    from services.acoustic_model import get_acoustic_model
    from services.text_affect import get_text_affect_model
    from services.transcribe_local import get_local_transcriber

    def status(model):
        if getattr(model, 'loaded', getattr(model, '_loaded', False)):
            return 'ready'
        return 'failed' if model.error else 'cold'

    text = get_text_affect_model()
    states = dict(voice=status(get_acoustic_model()), whisper=status(get_local_transcriber()),
                  text=status(text) if text.configured else 'unconfigured')
    return jsonify(**states, ready=all(v == 'ready' for v in states.values()))


@api_bp.delete('/account')
@login_required
def delete_account():
    if request.headers.get('X-Speechably-Action') != 'delete':
        return '', 403
    user = current_user._get_current_object()
    if jobs.active_count(user.id):
        return jsonify(error='Please wait for analysis to finish.'), 409
    PracticeSession.query.filter_by(user_id=user.id).delete()
    db.session.delete(user)
    db.session.commit()
    logout_user()
    return '', 204


@api_bp.delete('/analysis/<int:analysis_id>')
@login_required
def delete_recording(analysis_id):
    if request.headers.get('X-Speechably-Action') != 'delete':
        return '', 403
    entry = Analysis.query.filter_by(user_id=current_user.id, id=analysis_id).first_or_404()
    db.session.delete(entry)
    db.session.commit()
    return '', 204


@api_bp.route('/guest-login', methods=['POST'])
def guest_login():
    if current_app.config['AUTH_MODE'] not in ('guest', 'both'):
        return jsonify({'error': 'Guest mode is disabled'}), 403
    if current_user.is_authenticated:
        return jsonify({'success': True}), 200
    user = User(auth_provider='guest', name='Guest')
    db.session.add(user)
    db.session.commit()
    login_user(user, remember=True)
    return jsonify({'success': True}), 200


@api_bp.route('/login')
def login():
    google = current_app.config.get('GOOGLE_OAUTH')
    if not google:
        return jsonify({'error': 'Google login is not configured'}), 404
    redirect_uri = current_app.config.get('OAUTH_REDIRECT_URI') or url_for('api.authorize', _external=True)
    return google.authorize_redirect(redirect_uri)


@api_bp.route('/authorize')
def authorize():
    google = current_app.config.get('GOOGLE_OAUTH')
    frontend_url = current_app.config['FRONTEND_URL']
    if not google:
        return jsonify({'error': 'Google login is not configured'}), 404
    if request.args.get('error'):
        return redirect(f'{frontend_url}/login?error=oauth')
    try:
        token = google.authorize_access_token()
        info = (token or {}).get('userinfo')
        if not info:
            return redirect(f'{frontend_url}/login?error=oauth')
        user = User.query.filter_by(google_id=info['sub']).first()
        if not user:
            user = User(google_id=info['sub'], auth_provider='google', email=info.get('email'),
                        name=info.get('name'), picture=info.get('picture'))
            db.session.add(user)
        else:
            user.email = info.get('email', user.email)
            user.name = info.get('name', user.name)
            user.picture = info.get('picture', user.picture)
            user.last_login = datetime.utcnow()
        db.session.commit()
        login_user(user, remember=True)
        return redirect(f'{frontend_url}/login?success=true')
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return redirect(f'{frontend_url}/login?error=oauth')


@api_bp.route('/logout', methods=['POST'])
@login_required
def logout():
    logout_user()
    return jsonify({'success': True}), 200


@api_bp.route('/user', methods=['GET'])
@login_required
def get_current_user():
    return jsonify({
        'id': current_user.id,
        'email': current_user.email,
        'name': current_user.name,
        'picture': current_user.picture,
        'auth_provider': current_user.auth_provider,
    }), 200


@api_bp.route('/key/check', methods=['POST'])
@login_required
@rate_limit('keycheck', 'KEYCHECK_PER_MINUTE', 5, 60)
@gemini_errors
def check_key():
    GeminiService(key_from_request(request)).check_key()
    return jsonify({'ok': True}), 200


# ----------------------------------------------------------------- upload
def _save_analysis(app, user_id, filename, result):
    with app.app_context():
        clarity = result['speech_clarity']
        analysis = Analysis(
            user_id=user_id,
            filename=filename,
            duration=result['duration'],
            emotion_segments=result['emotion_segments'],
            transcription_data=result['transcription_data'],
            gemini_analysis=result['gemini_analysis'],
            dominant_emotion=result['emotion_metrics'].get('main_emotion', 'unknown'),
            avg_wps=clarity.get('avg_wps', 0),
            clarity_score=clarity.get('clarity_score', 0),
            total_words=clarity.get('total_words', 0),
            emotion_metrics=result['emotion_metrics'],
            speech_clarity=clarity,
            wps_data=result['wps_data'],
            affect=result['affect'],
        )
        db.session.add(analysis)
        db.session.commit()
        return analysis.id


@api_bp.route('/upload', methods=['POST'])
@login_required
@rate_limit('upload', 'UPLOADS_PER_HOUR', 10, 3600)
@gemini_errors
def upload_video():
    """Start an analysis job. Poll /api/jobs/<job_id> for progress and the result."""
    api_key = key_from_request(request)
    if api_key:
        GeminiService(api_key)  # fails fast with 401 if the key is malformed
    elif not keyless_enabled():
        raise GeminiError("Add your Gemini API key (free from Google AI Studio) to continue.",
                          401, "missing_key")
    api_key = api_key or None

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'No selected file'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    if jobs.active_count(current_user.id) >= 1:
        return jsonify({'error': 'You already have an analysis running. Wait for it to finish.'}), 429

    work_dir = tempfile.mkdtemp(prefix="speechably_")
    upload_path = os.path.join(work_dir, f"{uuid.uuid4().hex}_{secure_filename(file.filename)}")
    file.save(upload_path)

    app = current_app._get_current_object()
    user_id = current_user.id
    filename = file.filename
    fusion_cfg = app.config.get('FUSION_CONFIG')

    def run(progress):
        from services.pipeline import analyze_upload
        try:
            result = analyze_upload(upload_path, work_dir, api_key, progress,
                                    max_seconds=MAX_SECONDS, fusion_cfg=fusion_cfg)
            analysis_id = _save_analysis(app, user_id, filename, result)
            result.update({'success': True, 'analysis_id': analysis_id,
                           'redirect_url': f'/analysis/{analysis_id}'})
            return result
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    job_id = jobs.submit(user_id, run)
    return jsonify({'job_id': job_id}), 202


@api_bp.route('/jobs/<job_id>', methods=['GET'])
@login_required
def job_status(job_id):
    job = jobs.get(job_id, current_user.id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(job), 200


# ------------------------------------------------------------ coach / chat
def _analysis_context(data: dict) -> str:
    """Compact text context about an analysis for the coach."""
    if not data:
        return ""
    parts = []
    fb = data.get('gemini_analysis') or {}
    if fb.get('summary'):
        parts.append(f"Feedback summary: {fb['summary']}")
    clarity = data.get('speech_clarity') or {}
    if clarity:
        parts.append(f"Pace: avg {clarity.get('avg_wps')} words/s, fillers {clarity.get('filler_count')}, "
                     f"long pauses {clarity.get('long_pauses')}")
    affect = data.get('affect') or {}
    summ = affect.get('summary') or {}
    if summ:
        parts.append(f"Voice mean {summ.get('voice_mean')}, words mean {summ.get('words_mean')}, "
                     f"share of time with tone/words mismatch {summ.get('incongruent_share')}")
        for c in summ.get('top_conflicts', []):
            parts.append(f"Mismatch {c['start']:.0f}-{c['end']:.0f}s ({c['type']}): \"{c['text']}\"")
    for u in (affect.get('utterances') or data.get('transcription_data') or [])[:80]:
        parts.append(f"{u.get('start', 0):.0f}-{u.get('end', 0):.0f}s [{u.get('label', u.get('emotion', ''))}"
                     f"{', ' + u['status'] if u.get('status') else ''}] {u.get('text', '')}")
    return "\n".join(parts)


@api_bp.route('/chat', methods=['POST'])
@login_required
@rate_limit('chat', 'CHAT_PER_MINUTE', 20, 60)
@gemini_errors
def chat_with_coach():
    """Body: {messages:[{role,content}], analysis_id?, mode:'coach'|'practice'}.
    Legacy {message, emotion_segments} is also accepted."""
    data = request.json or {}
    mode = data.get('mode', 'coach')
    messages = data.get('messages')
    if not messages and data.get('message'):
        messages = [{'role': 'user', 'content': data['message']}]
    context = ""
    if mode == 'coach' and data.get('analysis_id'):
        a = db.session.get(Analysis, int(data['analysis_id']))
        if a and a.user_id == current_user.id:
            context = _analysis_context({
                'gemini_analysis': a.gemini_analysis, 'speech_clarity': a.speech_clarity,
                'affect': a.affect, 'transcription_data': a.transcription_data})
    elif mode == 'coach' and data.get('emotion_segments'):
        context = "\n".join(f"{s.get('time_range', '')}: {s.get('emotion', '')}"
                            for s in data['emotion_segments'])
    reply = GeminiService(require_chat_key(request)).chat(messages or [], context, mode)
    return jsonify({'response': reply}), 200


# ---------------------------------------------------------- history views
@api_bp.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    analyses = Analysis.query.filter_by(user_id=current_user.id).order_by(Analysis.created_at.desc()).all()
    return jsonify({'success': True, 'total': len(analyses), 'analyses': [{
        'id': a.id, 'filename': a.filename, 'duration': a.duration,
        'dominant_emotion': a.dominant_emotion, 'avg_wps': a.avg_wps,
        'clarity_score': a.clarity_score, 'total_words': a.total_words,
        'incongruent_share': ((a.affect or {}).get('summary') or {}).get('incongruent_share'),
        'created_at': a.created_at.isoformat() if a.created_at else None,
    } for a in analyses]}), 200


@api_bp.route('/analysis/<int:analysis_id>', methods=['GET'])
@login_required
def get_analysis(analysis_id):
    a = db.get_or_404(Analysis, analysis_id)
    if a.user_id != current_user.id:
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({'success': True, 'analysis': {
        'id': a.id, 'filename': a.filename, 'duration': a.duration,
        'emotion_segments': a.emotion_segments, 'transcription_data': a.transcription_data,
        'gemini_analysis': a.gemini_analysis, 'dominant_emotion': a.dominant_emotion,
        'avg_wps': a.avg_wps, 'clarity_score': a.clarity_score, 'total_words': a.total_words,
        'emotion_metrics': a.emotion_metrics, 'speech_clarity': a.speech_clarity,
        'wps_data': a.wps_data, 'affect': a.affect,
        'created_at': a.created_at.isoformat() if a.created_at else None,
    }}), 200


@api_bp.route('/analysis/<int:analysis_id>/export-pdf', methods=['GET'])
@login_required
def export_pdf(analysis_id):
    a = db.get_or_404(Analysis, analysis_id)
    if a.user_id != current_user.id:
        return jsonify({'error': 'Unauthorized'}), 403
    try:
        buf = SpeechAnalysisPDF().generate_pdf(a, current_user)
        name = f"speech_analysis_{a.id}_{a.filename or 'report'}.pdf"
        name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_', '.')).rstrip()
        return send_file(buf, mimetype='application/pdf', as_attachment=True, download_name=name)
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': 'Failed to generate PDF'}), 500


# --------------------------------------------------------------- practice
@api_bp.route('/analyze-conversation', methods=['POST'])
@login_required
@rate_limit('convo', 'CONVO_PER_HOUR', 20, 3600)
@gemini_errors
def analyze_conversation():
    data = request.json or {}
    transcript = data.get('conversation_transcript', [])
    if len([m for m in transcript if m.get('role') == 'user']) < 1 or len(transcript) < 2:
        return jsonify({'success': False, 'error': 'Conversation too short to analyze'}), 400
    analysis = GeminiService(require_chat_key(request)).analyze_conversation(transcript)
    return jsonify({'success': True, 'analysis': analysis}), 200


@api_bp.route('/save-practice-history', methods=['POST'])
@login_required
def save_practice_history():
    data = request.json or {}
    analysis = data.get('analysis') or {}
    if isinstance(analysis, str):
        analysis = json.loads(analysis)
    if not analysis:
        return jsonify({'success': False, 'error': 'No analysis data provided'}), 400
    try:
        s = PracticeSession(
            user_id=current_user.id,
            duration=float(data.get('duration_seconds', 0) or 0),
            transcript=data.get('conversation_transcript', []),
            summary=analysis.get('summary', ''),
            filler_word_count=analysis.get('filler_word_count', 0),
            filler_words_breakdown=analysis.get('filler_words_breakdown', {}),
            key_strengths=analysis.get('key_strengths', []),
            improvement_areas=analysis.get('improvement_areas', []),
            conversational_flow_score=analysis.get('conversational_flow_score', 0),
            topic_coherence=analysis.get('topic_coherence', 'medium'),
            engagement_level=analysis.get('engagement_level', 'medium'),
            avg_response_length_words=analysis.get('avg_response_length_words', 0),
        )
        db.session.add(s)
        db.session.commit()
        return jsonify({'success': True, 'session_id': s.id,
                        'created_at': s.created_at.isoformat() if s.created_at else None}), 200
    except Exception:
        db.session.rollback()
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({'success': False, 'error': 'Failed to save practice session'}), 500


@api_bp.route('/practice-history', methods=['GET'])
@login_required
def get_practice_history():
    sessions = PracticeSession.query.filter_by(user_id=current_user.id)\
        .order_by(PracticeSession.created_at.desc()).all()
    return jsonify({'success': True, 'sessions': [s.to_dict() for s in sessions],
                    'total': len(sessions)}), 200


@api_bp.route('/practice-session/<int:session_id>', methods=['GET'])
@login_required
def get_practice_session(session_id):
    s = db.get_or_404(PracticeSession, session_id)
    if s.user_id != current_user.id:
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({'success': True, 'session': s.to_dict()}), 200


@api_bp.route('/healthcheck', methods=['GET'])
def healthcheck():
    """Cheap health check: never calls Gemini (keys are per-user)."""
    from services.acoustic_model import get_acoustic_model
    m = get_acoustic_model()
    return jsonify({'status': 'ok', 'acoustic_model': {
        'id': m.model_id, 'loaded': m._loaded, 'error': m.error}}), 200
