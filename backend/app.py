import os
import secrets
import sys
import threading

from dotenv import load_dotenv
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from flask_login import LoginManager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

from api.routes import api_bp  # noqa: E402
from models import User, db, migrate_sqlite  # noqa: E402

ON_SPACES = bool(os.environ.get("SPACE_ID"))   # set automatically on Hugging Face Spaces


def _default_db_uri():
    # Spaces with persistent storage mount /data. Otherwise the DB is wiped on restart.
    if os.path.isdir("/data") and os.access("/data", os.W_OK):
        return "sqlite:////data/speechably.db"
    return f"sqlite:///{os.path.join(BASE_DIR, 'speech_analysis.db')}"


def create_app():
    static_dir = os.path.abspath(os.environ.get("FRONTEND_BUILD", os.path.join(BASE_DIR, '..', 'frontend', 'build')))
    # static_folder=None: catch_all below serves files and falls back to index.html, so
    # client-side routes like /analysis/3 still work after a page refresh.
    app = Flask(__name__, static_folder=None)
    app.config['FRONTEND_DIR'] = static_dir
    if ON_SPACES or os.environ.get("TRUST_PROXY") == "1":
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    secret = os.environ.get('SECRET_KEY')
    if not secret:
        secret = secrets.token_hex(32)
        print("WARNING: SECRET_KEY not set; using a random key (logins reset on restart).", file=sys.stderr)
    https = ON_SPACES or os.environ.get("HTTPS", "").lower() in ("1", "true")
    app.config.update(
        SECRET_KEY=secret,
        SQLALCHEMY_DATABASE_URI=os.environ.get('DATABASE_URL') or _default_db_uri(),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        MAX_CONTENT_LENGTH=int(os.environ.get('MAX_UPLOAD_MB', '200')) * 1024 * 1024,
        AUTH_MODE=os.environ.get('AUTH_MODE', 'guest'),          # guest | google | both
        FRONTEND_URL=os.environ.get('FRONTEND_URL', ''),
        OAUTH_REDIRECT_URI=os.environ.get('OAUTH_REDIRECT_URI') or None,
        # Spaces embed the app in an iframe on huggingface.co, so cookies must be
        # SameSite=None; Secure to survive. Opening the *.hf.space URL directly also works.
        SESSION_COOKIE_SAMESITE='None' if https else 'Lax',
        SESSION_COOKIE_SECURE=https,
        SESSION_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_SAMESITE='None' if https else 'Lax',
        REMEMBER_COOKIE_SECURE=https,
        REMEMBER_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_DURATION=60 * 60 * 24 * 30,
    )

    # Fusion calibration: FUSION_CONFIG_PATH, else backend/fusion_config.json if it exists.
    # from_dict ignores unknown keys, so a config written by newer training code still loads.
    fusion_path = os.environ.get('FUSION_CONFIG_PATH') or os.path.join(BASE_DIR, 'fusion_config.json')
    if os.path.exists(fusion_path):
        from services.fusion import FusionConfig
        import json
        with open(fusion_path) as f:
            app.config['FUSION_CONFIG'] = FusionConfig.from_dict(json.load(f))
        print(f"Loaded fusion calibration from {fusion_path}", file=sys.stderr)

    db.init_app(app)
    login_manager = LoginManager()
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    @login_manager.unauthorized_handler
    def unauthorized():
        return jsonify({'error': 'Not signed in'}), 401

    app.config['GOOGLE_OAUTH'] = None
    if app.config['AUTH_MODE'] in ('google', 'both') and all(
            os.environ.get(k) for k in ('GOOGLE_CLIENT_ID', 'GOOGLE_CLIENT_SECRET', 'SECRET_KEY')):
        from authlib.integrations.flask_client import OAuth
        oauth = OAuth(app)
        app.config['GOOGLE_OAUTH'] = oauth.register(
            name='google',
            client_id=os.environ['GOOGLE_CLIENT_ID'],
            client_secret=os.environ.get('GOOGLE_CLIENT_SECRET', ''),
            server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
            client_kwargs={'scope': 'openid email profile'},
        )

    with app.app_context():
        db.create_all()
        migrate_sqlite()

    # Only needed when the frontend is served from a different origin (local dev).
    origins = [o.strip() for o in os.environ.get('CORS_ORIGINS', 'http://localhost:3000').split(',') if o.strip()]
    CORS(app, resources={r"/api/*": {"origins": origins}}, supports_credentials=True,
         allow_headers=["Content-Type", "X-Gemini-Key"])

    app.register_blueprint(api_bp, url_prefix='/api')

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault('Referrer-Policy', 'no-referrer')
        resp.headers.setdefault('X-Content-Type-Options', 'nosniff')
        # The page must be framable by huggingface.co when running on Spaces.
        if not ON_SPACES:
            resp.headers.setdefault('X-Frame-Options', 'SAMEORIGIN')
        return resp

    @app.route('/')
    def index():
        return send_from_directory(static_dir, 'index.html')

    @app.route('/<path:path>')
    def catch_all(path):
        if path.startswith('api/'):
            return jsonify({'error': 'Not found'}), 404
        full = os.path.abspath(os.path.join(static_dir, path))
        if full.startswith(static_dir + os.sep) and os.path.isfile(full):
            return send_from_directory(static_dir, path)
        return send_from_directory(static_dir, 'index.html')

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({'error': f"File is too large. Max size is {os.environ.get('MAX_UPLOAD_MB', '200')} MB."}), 413

    # Warm the acoustic model in the background so the first upload is fast.
    if os.environ.get("PRELOAD_MODEL", "1") == "1":
        def _warm():
            from services.acoustic_model import get_acoustic_model
            from services.transcribe_local import get_local_transcriber
            from services.text_affect import get_text_affect_model
            text = get_text_affect_model()
            for model in [get_acoustic_model(), get_local_transcriber(), *([text] if text.configured else [])]:
                try:
                    model.load()
                except Exception as exc:
                    model.error = type(exc).__name__
                    app.logger.warning("Unavailable model: %s", type(model).__name__)
        threading.Thread(target=_warm, daemon=True).start()

    return app


app = create_app() if os.environ.get("SPEECHABLY_EAGER_APP", "1") == "1" else None

if __name__ == '__main__':
    (app or create_app()).run(debug=os.environ.get("FLASK_DEBUG") == "1", host='0.0.0.0',
                              port=int(os.environ.get("PORT", 5000)))
