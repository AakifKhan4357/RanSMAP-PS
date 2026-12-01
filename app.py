"""
app.py
RanSMAP Ransomware Classification App
Takes 6 CSV files (or a ZIP archive of RanSMAP memory & storage telemetry),
applies notebook preprocessing, and makes predictions using the
Temporal-Aware Transformer Model (96.5% F1).

Usage:
  1. Web App mode:
     python app.py [--port 5000] [--host 0.0.0.0]
     Then open http://localhost:5000

  2. CLI mode:
     python app.py file1.csv file2.csv file3.csv file4.csv file5.csv file6.csv
     python app.py --dir samples/benign/
     python app.py --sample ransomware
"""

import os
import sys
import argparse
import base64
import io
import json
import secrets
import warnings
import zipfile
import zlib

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings('ignore', category=InconsistentVersionWarning)
except ImportError:
    pass
warnings.filterwarnings('ignore', category=UserWarning)

import pandas as pd
from flask import Flask, render_template, request, jsonify, Response, session, make_response
from classifier_pipeline import RanSMAPPipeline, FEATURE_COLUMNS, TYPE_MAPPING, AVAILABLE_MODELS
from app_store import (
    init_db,
    create_user,
    authenticate_user,
    get_user_by_id,
    update_user_profile,
    get_settings,
    save_settings,
    reset_settings,
    build_check_log_entry,
    add_user_check_log,
    get_user_check_logs,
    clear_user_check_logs,
    add_labeled_sample,
    get_labeled_samples,
    get_owner_embedding_arrays,
    delete_labeled_sample,
    clear_labeled_samples,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, 'instance')


def _load_or_create_secret_key() -> str:
    env_key = os.environ.get('RANSMAP_SECRET_KEY') or os.environ.get('FLASK_SECRET_KEY')
    if env_key:
        return env_key
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    key_path = os.path.join(INSTANCE_DIR, '.secret_key')
    if os.path.exists(key_path):
        with open(key_path, 'r', encoding='utf-8') as f:
            stored = f.read().strip()
            if stored:
                return stored
    generated = secrets.token_hex(32)
    with open(key_path, 'w', encoding='utf-8') as f:
        f.write(generated)
    return generated


app = Flask(__name__)
app.secret_key = _load_or_create_secret_key()
app.config['DATABASE_PATH'] = os.path.join(INSTANCE_DIR, 'ransmap.db')
init_db(app.config['DATABASE_PATH'])

pipeline = RanSMAPPipeline()

# In-memory storage for the latest prediction results for CSV download
LATEST_PREDICTIONS_DF = None


def _get_db_path() -> str:
    db_path = app.config['DATABASE_PATH']
    init_db(db_path)
    return db_path


def _current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    user = get_user_by_id(_get_db_path(), user_id)
    if user is None:
        session.pop('user_id', None)
    return user


def _settings_owner_key() -> str:
    user = _current_user()
    if user:
        return f"user:{user['id']}"
    return 'guest'


GUEST_LOGS_COOKIE = 'ransmap_guest_logs'
MAX_GUEST_COOKIE_BYTES = 3500


def _decode_guest_logs(raw_cookie: str):
    if not raw_cookie:
        return []
    try:
        compressed = base64.urlsafe_b64decode(raw_cookie.encode('ascii'))
        payload = zlib.decompress(compressed).decode('utf-8')
        parsed = json.loads(payload)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _encode_guest_logs(entries) -> str:
    trimmed = list(entries[:20])
    while trimmed:
        raw_json = json.dumps(trimmed, separators=(',', ':')).encode('utf-8')
        encoded = base64.urlsafe_b64encode(zlib.compress(raw_json, level=9)).decode('ascii')
        if len(encoded) <= MAX_GUEST_COOKIE_BYTES:
            return encoded
        trimmed.pop()
    return ''


def _read_guest_logs_cookie():
    return _decode_guest_logs(request.cookies.get(GUEST_LOGS_COOKIE, ''))


def _build_logged_response(result, source_type: str, filenames):
    entry = build_check_log_entry(result, source_type, filenames)
    user = _current_user()
    if user is not None:
        saved = add_user_check_log(_get_db_path(), user['id'], entry)
        result['log_entry'] = saved
        result['log_storage'] = 'account'
        return jsonify(result)

    guest_logs = _read_guest_logs_cookie()
    guest_logs.insert(0, entry)
    encoded = _encode_guest_logs(guest_logs)
    result['log_entry'] = entry
    result['log_storage'] = 'cookie'
    resp = make_response(jsonify(result))
    if encoded:
        resp.set_cookie(GUEST_LOGS_COOKIE, encoded, max_age=30 * 24 * 3600, samesite='Lax', httponly=True)
    return resp


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/models', methods=['GET'])
def get_models_endpoint():
    return jsonify({
        'status': 'success',
        'models': pipeline.get_available_models()
    })


@app.route('/api/auth/me', methods=['GET'])
def auth_me_endpoint():
    user = _current_user()
    return jsonify({
        'status': 'success',
        'authenticated': user is not None,
        'user': user,
        'settings': get_settings(_get_db_path(), _settings_owner_key())
    })


@app.route('/api/auth/register', methods=['POST'])
def auth_register_endpoint():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        user = create_user(
            _get_db_path(),
            username=payload.get('username', ''),
            email=payload.get('email', ''),
            password=payload.get('password', ''),
            display_name=payload.get('display_name', ''),
            role=payload.get('role', 'Security Analyst'),
        )
        session['user_id'] = user['id']
        return jsonify({
            'status': 'success',
            'message': 'Account created and signed in.',
            'user': user,
            'settings': get_settings(_get_db_path(), f"user:{user['id']}")
        }), 201
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/auth/login', methods=['POST'])
def auth_login_endpoint():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        identifier = payload.get('identifier') or payload.get('username') or payload.get('email') or ''
        password = payload.get('password') or ''
        user = authenticate_user(_get_db_path(), identifier, password)
        if user is None:
            return jsonify({'status': 'error', 'message': 'Invalid username/email or password.'}), 401
        session['user_id'] = user['id']
        return jsonify({
            'status': 'success',
            'message': 'Signed in successfully.',
            'user': user,
            'settings': get_settings(_get_db_path(), f"user:{user['id']}")
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/auth/logout', methods=['POST'])
def auth_logout_endpoint():
    session.pop('user_id', None)
    return jsonify({
        'status': 'success',
        'message': 'Signed out.',
        'authenticated': False,
        'settings': get_settings(_get_db_path(), 'guest')
    })


@app.route('/api/auth/profile', methods=['POST', 'PUT'])
def auth_profile_endpoint():
    user = _current_user()
    if user is None:
        return jsonify({'status': 'error', 'message': 'Authentication required.'}), 401
    try:
        payload = request.get_json(silent=True) or {}
        updated = update_user_profile(
            _get_db_path(),
            user['id'],
            display_name=payload.get('display_name'),
            email=payload.get('email'),
            role=payload.get('role'),
            new_password=payload.get('new_password') or None,
        )
        return jsonify({
            'status': 'success',
            'message': 'Profile updated.',
            'user': updated
        })
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/settings', methods=['GET', 'POST'])
def settings_endpoint():
    db_path = _get_db_path()
    owner_key = _settings_owner_key()
    if request.method == 'GET':
        return jsonify({
            'status': 'success',
            'settings': get_settings(db_path, owner_key)
        })

    try:
        payload = request.get_json(silent=True) or {}
        if payload.get('action') == 'reset':
            updated = reset_settings(db_path, owner_key)
            return jsonify({
                'status': 'success',
                'message': 'Settings reset to defaults.',
                'settings': updated
            })
        updated = save_settings(db_path, owner_key, payload)
        return jsonify({
            'status': 'success',
            'message': 'Settings saved.',
            'settings': updated
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/logs', methods=['GET', 'DELETE'])
def logs_endpoint():
    user = _current_user()
    if request.method == 'DELETE':
        if user is not None:
            clear_user_check_logs(_get_db_path(), user['id'])
            return jsonify({
                'status': 'success',
                'storage': 'account',
                'message': 'Account logs cleared.',
                'logs': []
            })
        resp = make_response(jsonify({
            'status': 'success',
            'storage': 'cookie',
            'message': 'Guest cookie logs cleared.',
            'logs': []
        }))
        resp.delete_cookie(GUEST_LOGS_COOKIE)
        return resp

    if user is not None:
        return jsonify({
            'status': 'success',
            'storage': 'account',
            'username': user['username'],
            'logs': get_user_check_logs(_get_db_path(), user['id'])
        })

    return jsonify({
        'status': 'success',
        'storage': 'cookie',
        'logs': _read_guest_logs_cookie()
    })


MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


def _extract_csvs_from_zip(raw_bytes: bytes):
    """Safely extract CSV telemetry files from an uploaded ZIP archive in memory."""
    extracted = []
    total_bytes = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                normalized = info.filename.replace('\\', '/')
                if '__MACOSX/' in normalized:
                    continue
                basename = os.path.basename(normalized)
                if not basename or basename.startswith('.') or not basename.lower().endswith('.csv'):
                    continue
                total_bytes += info.file_size
                if total_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError('ZIP archive uncompressed CSV content exceeds 200 MB limit.')
                csv_bytes = zf.read(info)
                extracted.append((basename, io.BytesIO(csv_bytes)))
    except zipfile.BadZipFile:
        raise ValueError('Invalid or corrupted ZIP archive.')

    if not extracted:
        raise ValueError('No CSV files found inside the uploaded ZIP archive.')
    return extracted


def _extract_uploaded_files_from_request():
    """Extract CSVs (either direct CSV slots/list or a ZIP archive) from the current Flask request."""
    uploaded_files = []
    source_type = 'upload'

    zip_upload = request.files.get('zip_file')
    if zip_upload and zip_upload.filename:
        uploaded_files = _extract_csvs_from_zip(zip_upload.read())
        return uploaded_files, 'upload:zip'

    for i in range(6):
        key = f'file_{i}'
        if key in request.files:
            f = request.files[key]
            if f and f.filename:
                raw = f.read()
                if f.filename.lower().endswith('.zip'):
                    uploaded_files.extend(_extract_csvs_from_zip(raw))
                    source_type = 'upload:zip'
                else:
                    uploaded_files.append((f.filename, io.BytesIO(raw)))

    if not uploaded_files and 'files' in request.files:
        for f in request.files.getlist('files'):
            if f and f.filename:
                raw = f.read()
                if f.filename.lower().endswith('.zip'):
                    uploaded_files.extend(_extract_csvs_from_zip(raw))
                    source_type = 'upload:zip'
                else:
                    uploaded_files.append((f.filename, io.BytesIO(raw)))

    if not uploaded_files:
        raise ValueError('No CSV or ZIP files uploaded. Please provide 6 CSV files or a ZIP archive.')
    return uploaded_files, source_type


@app.route('/api/samples', methods=['GET', 'POST', 'DELETE'])
@app.route('/api/learn', methods=['POST'])
def labeled_samples_endpoint():
    db_path = _get_db_path()
    owner_key = _settings_owner_key()

    if request.method == 'GET':
        base_size = int(len(pipeline.base_ref_embs)) if pipeline.base_ref_embs is not None else 0
        return jsonify({
            'status': 'success',
            'base_bank_size': base_size,
            'samples': get_labeled_samples(db_path, owner_key),
        })

    if request.method == 'DELETE':
        clear_labeled_samples(db_path, owner_key)
        return jsonify({
            'status': 'success',
            'message': 'Cleared custom reference samples.',
            'samples': [],
        })

    try:
        uploaded_files, _ = _extract_uploaded_files_from_request()
        raw_label = str(request.form.get('label', '1')).strip().lower()
        if raw_label in ('1', 'ransomware', 'malicious', 'true'):
            label_val = 1
        elif raw_label in ('0', 'benign', 'safe', 'false'):
            label_val = 0
        else:
            return jsonify({'status': 'error', 'message': 'Invalid label. Choose ransomware (1) or benign (0).'}), 400

        sample_name = request.form.get('sample_name', '').strip()
        if not sample_name and uploaded_files:
            sample_name = uploaded_files[0][0]

        embs, total_ops = pipeline.extract_sample_embeddings(uploaded_files, max_vectors=500)
        saved = add_labeled_sample(db_path, owner_key, sample_name, label_val, embs, total_ops)
        return jsonify({
            'status': 'success',
            'message': f"Added {saved['vector_count']} frozen Transformer signature vectors for '{saved['sample_name']}' ({saved['label_text']}).",
            'sample': saved,
            'samples': get_labeled_samples(db_path, owner_key),
        }), 201
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/samples/<int:sample_id>', methods=['DELETE'])
def delete_labeled_sample_endpoint(sample_id: int):
    db_path = _get_db_path()
    owner_key = _settings_owner_key()
    deleted = delete_labeled_sample(db_path, owner_key, sample_id)
    if not deleted:
        return jsonify({'status': 'error', 'message': 'Sample not found.'}), 404
    return jsonify({
        'status': 'success',
        'message': 'Reference sample removed.',
        'samples': get_labeled_samples(db_path, owner_key),
    })


@app.route('/api/predict', methods=['POST'])
def predict_endpoint():
    global LATEST_PREDICTIONS_DF
    try:
        db_path = _get_db_path()
        owner_key = _settings_owner_key()
        current_settings = get_settings(db_path, owner_key)
        model_name = request.form.get('model') or request.args.get('model') or current_settings.get('default_model', 'temporal_transformer')
        threshold = float(current_settings.get('verdict_threshold', 50)) / 100.0
        preview_limit = int(current_settings.get('preview_limit', 100))

        try:
            uploaded_files, source_type = _extract_uploaded_files_from_request()
        except ValueError as e:
            return jsonify({'status': 'error', 'message': str(e)}), 400

        extra_embs, extra_labels = get_owner_embedding_arrays(db_path, owner_key)
        result = pipeline.process_six_files(
            uploaded_files,
            model_name=model_name,
            verdict_threshold=threshold,
            preview_limit=preview_limit,
            extra_embs=extra_embs,
            extra_labels=extra_labels,
        )
        if result['status'] == 'success':
            LATEST_PREDICTIONS_DF = result['_full_dataframe']
            del result['_full_dataframe']
            filenames = [name for name, _ in uploaded_files]
            return _build_logged_response(result, source_type, filenames)
        return jsonify(result)

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/demo', methods=['GET'])
def demo_endpoint():
    global LATEST_PREDICTIONS_DF
    try:
        db_path = _get_db_path()
        owner_key = _settings_owner_key()
        current_settings = get_settings(db_path, owner_key)
        sample_type = request.args.get('type', 'benign').lower()
        model_name = request.args.get('model') or current_settings.get('default_model', 'temporal_transformer')
        threshold = float(current_settings.get('verdict_threshold', 50)) / 100.0
        preview_limit = int(current_settings.get('preview_limit', 100))

        folder = os.path.join('samples', 'benign' if sample_type == 'benign' else 'ransomware')
        if not os.path.exists(folder):
            return jsonify({'status': 'error', 'message': f'Sample folder not found: {folder}. Run generate_test_samples.py first.'}), 404

        files = []
        for fname in ['mem_read.csv', 'mem_write.csv', 'mem_exec.csv', 'mem_readwrite.csv', 'ata_read.csv', 'ata_write.csv']:
            fpath = os.path.join(folder, fname)
            if os.path.exists(fpath):
                files.append((fname, fpath))

        extra_embs, extra_labels = get_owner_embedding_arrays(db_path, owner_key)
        result = pipeline.process_six_files(
            files,
            model_name=model_name,
            verdict_threshold=threshold,
            preview_limit=preview_limit,
            extra_embs=extra_embs,
            extra_labels=extra_labels,
        )
        if result['status'] == 'success':
            LATEST_PREDICTIONS_DF = result['_full_dataframe']
            del result['_full_dataframe']
            filenames = [name for name, _ in files]
            return _build_logged_response(result, f'demo:{sample_type}', filenames)
        return jsonify(result)

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/download/predictions')
def download_predictions():
    global LATEST_PREDICTIONS_DF
    if LATEST_PREDICTIONS_DF is None or len(LATEST_PREDICTIONS_DF) == 0:
        return "No prediction data available to download.", 404

    csv_data = LATEST_PREDICTIONS_DF.to_csv(index=False)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=ransmap_predictions.csv"}
    )


def run_cli(file_paths, model_name: str = 'temporal_transformer'):
    """CLI runner for processing files and printing results."""
    print("=" * 70)
    print(" RanSMAP Ransomware Classifier - CLI Mode")
    print("=" * 70)
    print(f"Loading {len(file_paths)} input files with model '{model_name}'...")

    file_inputs = []
    for p in file_paths:
        if not os.path.exists(p):
            print(f"Error: File not found -> {p}")
            sys.exit(1)
        if p.lower().endswith('.zip'):
            with open(p, 'rb') as zf:
                file_inputs.extend(_extract_csvs_from_zip(zf.read()))
        else:
            fname = os.path.basename(p)
            file_inputs.append((fname, p))

    result = pipeline.process_six_files(file_inputs, model_name=model_name)
    if result['status'] == 'error':
        print(f"\n[ERROR] {result['message']}")
        sys.exit(1)

    s = result['summary']
    print("\n" + "=" * 70)
    print(f" OVERALL VERDICT:  >>> {s['overall_verdict']} <<<  ({s['risk_level']} RISK)")
    print("=" * 70)
    print(f"  Model Used:                  {s['model_name']} (Accuracy: {s['model_accuracy']}, F1: {s['model_f1_score']})")
    print(f"  Total Files Analyzed:        {s['total_files_analyzed']} ({s['memory_files_count']} memory, {s['storage_files_count']} storage)")
    print(f"  Total Memory Operations:     {s['total_memory_operations']:,}")
    print(f"  Predicted Ransomware Ops:    {s['ransomware_operations_count']:,} ({s['ransomware_ratio_pct']}%)")
    print(f"  Predicted Benign Ops:        {s['benign_operations_count']:,} ({s['benign_ratio_pct']}%)")
    print(f"  Average Model Confidence:    {s['avg_confidence_pct']}%")
    print(f"  Average Ransomware Prob:     {s['avg_ransomware_probability']:.3f}")

    print("\n" + "-" * 70)
    print(f"{'Filename':<22} {'Role':<15} {'Total Ops':<10} {'Malicious':<10} {'Ratio':<8} {'Verdict'}")
    print("-" * 70)
    for f in result['file_metrics']:
        ops_str = f"{f['operations']:,}" if isinstance(f['operations'], int) else str(f['operations'])
        mal_str = f"{f['predicted_ransomware']:,}" if isinstance(f['predicted_ransomware'], int) else str(f['predicted_ransomware'])
        rat_str = f"{f['ransomware_ratio_pct']}%" if isinstance(f['ransomware_ratio_pct'], (int, float)) else str(f['ransomware_ratio_pct'])
        print(f"{f['filename']:<22} {f['type']:<15} {ops_str:<10} {mal_str:<10} {rat_str:<8} {f['primary_verdict']}")

    print("\n" + "-" * 70)
    print(f"{'Page Type':<20} {'Operations':<12} {'Malicious Ops':<15} {'Ransomware Rate'}")
    print("-" * 70)
    for t_name, t_info in result['type_breakdown'].items():
        print(f"{t_name:<20} {t_info['count']:<12,} {t_info['ransomware_count']:<15,} {t_info['ransomware_pct']}%")

    out_file = 'predictions_output.csv'
    result['_full_dataframe'].to_csv(out_file, index=False)
    print(f"\nSaved full predictions to: {out_file} ({len(result['_full_dataframe']):,} rows)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="RanSMAP 6-CSV Ransomware Classification App")
    parser.add_argument('files', nargs='*', help="Paths to 6 CSV files")
    parser.add_argument('--dir', type=str, help="Directory containing 6 CSV files")
    parser.add_argument('--sample', type=str, choices=['benign', 'ransomware'], help="Run on pre-generated sample (benign or ransomware)")
    parser.add_argument('--model', type=str, choices=['temporal_transformer'], default='temporal_transformer', help="Model to use: temporal_transformer")
    parser.add_argument('--port', type=int, default=5000, help="Web server port (default: 5000)")
    parser.add_argument('--host', type=str, default='127.0.0.1', help="Web server host (default: 127.0.0.1)")

    args = parser.parse_args()

    # CLI Sample Mode
    if args.sample:
        folder = os.path.join('samples', args.sample)
        files = [
            os.path.join(folder, f)
            for f in ['mem_read.csv', 'mem_write.csv', 'mem_exec.csv', 'mem_readwrite.csv', 'ata_read.csv', 'ata_write.csv']
        ]
        run_cli(files, model_name=args.model)
        return

    # CLI Directory Mode
    if args.dir:
        if not os.path.exists(args.dir):
            print(f"Directory not found: {args.dir}")
            sys.exit(1)
        found_files = [os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith('.csv')]
        if len(found_files) == 0:
            print(f"No CSV files found in {args.dir}")
            sys.exit(1)
        run_cli(sorted(found_files), model_name=args.model)
        return

    # CLI Direct Files Mode
    if args.files:
        run_cli(args.files, model_name=args.model)
        return

    # Default: Run Flask Web Server
    print("=" * 70)
    print(" Starting RanSMAP Ransomware Detector Web App")
    print(f" Open your browser at: http://{args.host}:{args.port}")
    print(" Press Ctrl+C to stop.")
    print("=" * 70)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
