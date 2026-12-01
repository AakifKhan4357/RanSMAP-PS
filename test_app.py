"""
test_app.py
Comprehensive test suite for the RanSMAP 6-CSV preprocessor and classifier application.
Tests:
- Classifier pipeline loading & preprocessing
- Hex and string GPA parsing
- Headless and headed CSV handling
- 6-CSV input processing
- Flask API routes (/ , /api/demo, /api/predict, /download/predictions)
"""

import unittest
import os
import io
import json
import tempfile
import warnings
import zipfile

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings('ignore', category=InconsistentVersionWarning)
except ImportError:
    pass
warnings.filterwarnings('ignore', category=UserWarning)

import pandas as pd
from classifier_pipeline import RanSMAPPipeline
from app import app
from app_store import init_db

class TestRanSMAPClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db = os.path.join(cls.temp_dir.name, 'test_ransmap.db')
        app.config['DATABASE_PATH'] = cls.test_db
        init_db(cls.test_db)

        cls.pipeline = RanSMAPPipeline(
            temporal_model_path='temporal_transformer_model.pkl'
        )
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_pipeline_initialization(self):
        """Test that model and scaler are loaded properly."""
        self.assertIsNotNone(self.pipeline.model)
        self.assertIsNotNone(self.pipeline.scaler)
        self.assertEqual(list(self.pipeline.scaler.feature_names_in_), ['GPA', 'size', 'entropy', 'type'])

    def test_hex_gpa_parsing(self):
        """Test that hex address strings like 0x80000000 are correctly parsed to float/int."""
        gpa_hex = "0x80000000"
        parsed = self.pipeline._parse_gpa(gpa_hex)
        self.assertEqual(parsed, float(0x80000000))
        self.assertEqual(self.pipeline._parse_gpa(123456), 123456.0)

    def test_parse_single_csv_headless(self):
        """Test parsing a headless 6-column RanSMAP CSV."""
        csv_content = """1674094033,8577689,18608038176,0,-1.0,2
1674093980,244086569,48161696,4096,0.92,4
"""
        sio = io.StringIO(csv_content)
        df, meta = self.pipeline.parse_single_csv(sio, 'mem_read.csv')
        self.assertTrue(meta['is_memory'])
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ['GPA', 'size', 'entropy', 'type'])
        self.assertEqual(df['GPA'].iloc[0], 18608038176.0)
        self.assertEqual(df['type'].iloc[0], 2.0)

    def test_parse_single_csv_with_header(self):
        """Test parsing a CSV that already has headers."""
        csv_content = """GPA,size,entropy,type
0x80000000,4096,0.92,4
0x20000000,0,0.12,4
"""
        sio = io.StringIO(csv_content)
        df, meta = self.pipeline.parse_single_csv(sio, 'custom_mem.csv')
        self.assertTrue(meta['is_memory'])
        self.assertEqual(len(df), 2)
        self.assertEqual(df['GPA'].iloc[0], float(0x80000000))

    def test_parse_ata_file(self):
        """Test that ATA disk files are recognized as storage telemetry."""
        csv_content = "1674094033,8577689,2048000,4096,-1,0\n"
        sio = io.StringIO(csv_content)
        df, meta = self.pipeline.parse_single_csv(sio, 'ata_read.csv')
        self.assertTrue(meta['is_storage'])
        self.assertEqual(len(df), 0)

    def test_process_six_files(self):
        """Test end-to-end processing of 6 files."""
        # 4 memory files + 2 ATA files
        mem_row = "1674094000,1000,2147483648,4096,0.85,4\n"
        ata_row = "1674094000,1000,100000,4096,-1,0\n"

        files = [
            ('mem_read.csv', io.StringIO(mem_row * 10)),
            ('mem_write.csv', io.StringIO(mem_row * 10)),
            ('mem_exec.csv', io.StringIO(mem_row * 10)),
            ('mem_readwrite.csv', io.StringIO(mem_row * 10)),
            ('ata_read.csv', io.StringIO(ata_row * 5)),
            ('ata_write.csv', io.StringIO(ata_row * 5)),
        ]

        result = self.pipeline.process_six_files(files)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['summary']['total_files_analyzed'], 6)
        self.assertEqual(result['summary']['memory_files_count'], 4)
        self.assertEqual(result['summary']['storage_files_count'], 2)
        self.assertEqual(result['summary']['total_memory_operations'], 40)
        self.assertIn(result['summary']['overall_verdict'], ['RANSOMWARE', 'BENIGN'])
        self.assertEqual(len(result['file_metrics']), 6)

    def test_flask_index_route(self):
        """Test GET / renders HTML interface."""
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'RanSMAP Ransomware Classifier', res.data)
        self.assertIn(b'Upload 6 CSV Files', res.data)

    def test_flask_demo_benign(self):
        """Test GET /api/demo?type=benign."""
        res = self.client.get('/api/demo?type=benign')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['summary']['total_files_analyzed'], 6)
        self.assertGreater(data['summary']['total_memory_operations'], 0)

    def test_flask_demo_ransomware(self):
        """Test GET /api/demo?type=ransomware."""
        res = self.client.get('/api/demo?type=ransomware')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['summary']['overall_verdict'], 'RANSOMWARE')

    def test_flask_download_predictions(self):
        """Test downloading CSV predictions after running demo."""
        # Run demo first to populate LATEST_PREDICTIONS_DF
        self.client.get('/api/demo?type=benign')
        res = self.client.get('/download/predictions')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get('Content-Type'), 'text/csv; charset=utf-8')
        self.assertIn(b'GPA', res.data)
        self.assertIn(b'prediction', res.data)

    def test_flask_predict_upload(self):
        """Test POST /api/predict with 6 multipart files."""
        mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n"
        ata_data = b"1674094000,1000,100000,4096,-1,0\n"

        data = {
            'file_0': (io.BytesIO(mem_data * 5), 'mem_read.csv'),
            'file_1': (io.BytesIO(mem_data * 5), 'mem_write.csv'),
            'file_2': (io.BytesIO(mem_data * 5), 'mem_exec.csv'),
            'file_3': (io.BytesIO(mem_data * 5), 'mem_readwrite.csv'),
            'file_4': (io.BytesIO(ata_data * 2), 'ata_read.csv'),
            'file_5': (io.BytesIO(ata_data * 2), 'ata_write.csv'),
        }

        res = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(res.status_code, 200)
        json_data = json.loads(res.data)
        self.assertEqual(json_data['status'], 'success')
        self.assertEqual(json_data['summary']['total_memory_operations'], 20)

    def test_temporal_transformer_model_loaded(self):
        """Test that temporal transformer model is loaded and ready."""
        self.assertIsNotNone(self.pipeline.temporal_model)

    def test_api_models_endpoint(self):
        """Test GET /api/models returns only Temporal-Aware Transformer."""
        res = self.client.get('/api/models')
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['models']), 1)
        model_ids = [m['id'] for m in data['models']]
        self.assertIn('temporal_transformer', model_ids)
        self.assertNotIn('baseline', model_ids)

    def test_temporal_transformer_process_files(self):
        """Test pipeline processes files exclusively with temporal_transformer."""
        mem_row = "1674094000,1000,2147483648,4096,0.85,4\n"
        files = [('mem_read.csv', io.StringIO(mem_row * 5))]

        res_temporal = self.pipeline.process_six_files(files)
        self.assertEqual(res_temporal['summary']['model_used'], 'temporal_transformer')

    def test_flask_predict_uses_temporal_transformer(self):
        """Test POST /api/predict always uses temporal_transformer."""
        mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n"
        data = {
            'file_0': (io.BytesIO(mem_data * 5), 'mem_read.csv'),
            'model': 'temporal_transformer'
        }
        res = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(res.status_code, 200)
        json_data = json.loads(res.data)
        self.assertEqual(json_data['summary']['model_used'], 'temporal_transformer')

    def test_sidebar_and_theme_rendered(self):
        """Test Discord sidebar layout, 5 theme options, and ZIP upload UI hooks."""
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        html = res.data.decode('utf-8')
        for nav_id in ['nav-classifier', 'nav-user', 'nav-log', 'nav-settings', 'nav-about']:
            self.assertIn(nav_id, html)
        for label in ['<span>User</span>', '<span>Log</span>', '<span>Settings</span>', '<span>About</span>']:
            self.assertIn(label, html)
        self.assertIn('id="logOutputArea"', html)
        self.assertIn('id="inputZipFile"', html)
        for theme_id in ['theme-card-dark', 'theme-card-ash', 'theme-card-onyx', 'theme-card-light', 'theme-card-dusk']:
            self.assertIn(theme_id, html)
        self.assertNotIn('class="server-rail"', html)
        self.assertNotIn('class="dock-actions"', html)
        self.assertNotIn('Baseline Bagging', html)
        self.assertIn('teachModeToggle', html)
        self.assertIn('memoryBankSummary', html)
        self.assertIn('RanSMAP Ransomware Classification Suite', html)

    def test_accounts_register_login_profile_logout(self):
        """Test full account lifecycle: register, me, update profile, logout, login."""
        with app.test_client() as client:
            # Initially signed out
            me_res = client.get('/api/auth/me')
            self.assertEqual(me_res.status_code, 200)
            me_data = json.loads(me_res.data)
            self.assertFalse(me_data['authenticated'])

            # Register new user
            reg_res = client.post('/api/auth/register', json={
                'username': 'alice_sec',
                'email': 'alice@example.com',
                'display_name': 'Alice Analyst',
                'password': 'password123'
            })
            self.assertEqual(reg_res.status_code, 201)
            reg_data = json.loads(reg_res.data)
            self.assertEqual(reg_data['user']['username'], 'alice_sec')

            # Duplicate username rejected
            dup_res = client.post('/api/auth/register', json={
                'username': 'alice_sec',
                'email': 'other@example.com',
                'password': 'password123'
            })
            self.assertEqual(dup_res.status_code, 400)

            # Authenticated /api/auth/me
            me_res2 = client.get('/api/auth/me')
            me_data2 = json.loads(me_res2.data)
            self.assertTrue(me_data2['authenticated'])
            self.assertEqual(me_data2['user']['display_name'], 'Alice Analyst')

            # Update profile
            prof_res = client.post('/api/auth/profile', json={
                'display_name': 'Alice Lead',
                'email': 'alice.lead@example.com',
                'role': 'Lead Analyst'
            })
            self.assertEqual(prof_res.status_code, 200)
            prof_data = json.loads(prof_res.data)
            self.assertEqual(prof_data['user']['display_name'], 'Alice Lead')
            self.assertEqual(prof_data['user']['role'], 'Lead Analyst')

            # Logout
            out_res = client.post('/api/auth/logout')
            self.assertEqual(out_res.status_code, 200)
            self.assertFalse(json.loads(out_res.data)['authenticated'])

            # Invalid password login fails
            bad_res = client.post('/api/auth/login', json={
                'identifier': 'alice_sec',
                'password': 'wrongpass'
            })
            self.assertEqual(bad_res.status_code, 401)

            # Valid login succeeds
            ok_res = client.post('/api/auth/login', json={
                'identifier': 'alice.lead@example.com',
                'password': 'password123'
            })
            self.assertEqual(ok_res.status_code, 200)
            self.assertEqual(json.loads(ok_res.data)['user']['username'], 'alice_sec')

    def test_settings_save_reset_and_apply(self):
        """Test generic settings persistence, reset, and application to inference."""
        with app.test_client() as client:
            # Register dedicated user for isolated settings
            client.post('/api/auth/register', json={
                'username': 'bob_ops',
                'email': 'bob@example.com',
                'password': 'secretpassword'
            })

            get_res = client.get('/api/settings')
            self.assertEqual(get_res.status_code, 200)
            defaults = json.loads(get_res.data)['settings']
            self.assertEqual(defaults['default_model'], 'temporal_transformer')
            self.assertEqual(defaults['verdict_threshold'], 50)

            save_res = client.post('/api/settings', json={
                'default_model': 'temporal_transformer',
                'verdict_threshold': 75,
                'preview_limit': 15,
                'show_hex_gpa': False,
                'compact_tables': True,
                'accent_color': 'emerald'
            })
            self.assertEqual(save_res.status_code, 200)
            saved = json.loads(save_res.data)['settings']
            self.assertEqual(saved['default_model'], 'temporal_transformer')
            self.assertEqual(saved['verdict_threshold'], 75)
            self.assertEqual(saved['preview_limit'], 15)
            self.assertFalse(saved['show_hex_gpa'])
            self.assertTrue(saved['compact_tables'])
            self.assertEqual(saved['accent_color'], 'emerald')

            # Verify preview_limit applies to /api/predict when no override passed
            mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n"
            pred_res = client.post('/api/predict', data={
                'file_0': (io.BytesIO(mem_data * 25), 'mem_read.csv')
            }, content_type='multipart/form-data')
            pred_data = json.loads(pred_res.data)
            self.assertEqual(pred_data['summary']['model_used'], 'temporal_transformer')
            self.assertEqual(len(pred_data['preview_rows']), 15)

            # Reset settings back to defaults
            reset_res = client.post('/api/settings', json={'action': 'reset'})
            reset_data = json.loads(reset_res.data)['settings']
            self.assertEqual(reset_data['default_model'], 'temporal_transformer')
            self.assertEqual(reset_data['verdict_threshold'], 50)
            self.assertTrue(reset_data['show_hex_gpa'])

    def test_guest_cookie_logs(self):
        """Test guest software-check runs are stored in and cleared from cookies."""
        with app.test_client() as client:
            initial = json.loads(client.get('/api/logs').data)
            self.assertEqual(initial['storage'], 'cookie')
            self.assertEqual(initial['logs'], [])

            mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n"
            res = client.post('/api/predict', data={
                'file_0': (io.BytesIO(mem_data * 5), 'mem_read.csv'),
                'model': 'temporal_transformer'
            }, content_type='multipart/form-data')
            self.assertEqual(res.status_code, 200)
            pred_data = json.loads(res.data)
            self.assertEqual(pred_data['log_storage'], 'cookie')
            self.assertIn('ransmap_guest_logs=', res.headers.get('Set-Cookie', ''))

            # Run second check via demo endpoint
            res_demo = client.get('/api/demo?type=benign&model=temporal_transformer')
            self.assertEqual(res_demo.status_code, 200)

            logs_data = json.loads(client.get('/api/logs').data)
            self.assertEqual(logs_data['storage'], 'cookie')
            self.assertEqual(len(logs_data['logs']), 2)
            self.assertEqual(logs_data['logs'][0]['source_type'], 'demo:benign')
            self.assertEqual(logs_data['logs'][1]['source_type'], 'upload')

            # Clear guest cookie logs
            del_res = client.delete('/api/logs')
            self.assertEqual(del_res.status_code, 200)
            after_clear = json.loads(client.get('/api/logs').data)
            self.assertEqual(after_clear['logs'], [])

    def test_user_account_logs_and_isolation(self):
        """Test authenticated users persist logs to SQLite isolated from other users and guests."""
        client_a = app.test_client()
        client_b = app.test_client()
        if True:
            client_a.post('/api/auth/register', json={
                'username': 'log_user_a',
                'email': 'loga@example.com',
                'password': 'password123'
            })
            client_b.post('/api/auth/register', json={
                'username': 'log_user_b',
                'email': 'logb@example.com',
                'password': 'password123'
            })

            mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n"
            res_a = client_a.post('/api/predict', data={
                'file_0': (io.BytesIO(mem_data * 5), 'mem_exec.csv'),
                'model': 'temporal_transformer'
            }, content_type='multipart/form-data')
            self.assertEqual(res_a.status_code, 200)
            self.assertEqual(json.loads(res_a.data)['log_storage'], 'account')

            logs_a = json.loads(client_a.get('/api/logs').data)
            self.assertEqual(logs_a['storage'], 'account')
            self.assertEqual(len(logs_a['logs']), 1)
            self.assertEqual(logs_a['logs'][0]['filenames'], ['mem_exec.csv'])

            # User B should have 0 logs
            logs_b = json.loads(client_b.get('/api/logs').data)
            self.assertEqual(logs_b['storage'], 'account')
            self.assertEqual(logs_b['logs'], [])

            # Logging out User A falls back to empty guest cookie logs
            client_a.post('/api/auth/logout')
            guest_logs = json.loads(client_a.get('/api/logs').data)
            self.assertEqual(guest_logs['storage'], 'cookie')
            self.assertEqual(guest_logs['logs'], [])

            # Logging back in restores User A's persisted account logs
            client_a.post('/api/auth/login', json={
                'identifier': 'log_user_a',
                'password': 'password123'
            })
            restored = json.loads(client_a.get('/api/logs').data)
            self.assertEqual(len(restored['logs']), 1)

            # Deleting clears User A's logs
            client_a.delete('/api/logs')
            cleared = json.loads(client_a.get('/api/logs').data)
            self.assertEqual(cleared['logs'], [])

    def test_zip_upload_six_csvs(self):
        """Test POST /api/predict with a single ZIP archive containing all 6 CSVs."""
        mem_data = b"1674094000,1000,2147483648,4096,0.85,4\n" * 5
        ata_data = b"1674094000,1000,100000,4096,-1,0\n" * 2

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('workload/mem_read.csv', mem_data)
            zf.writestr('workload/mem_write.csv', mem_data)
            zf.writestr('workload/mem_exec.csv', mem_data)
            zf.writestr('workload/mem_readwrite.csv', mem_data)
            zf.writestr('workload/ata_read.csv', ata_data)
            zf.writestr('workload/ata_write.csv', ata_data)
            zf.writestr('__MACOSX/workload/._mem_read.csv', b'junk')
        zip_buf.seek(0)

        with app.test_client() as client:
            res = client.post('/api/predict', data={
                'zip_file': (zip_buf, 'telemetry_bundle.zip'),
                'model': 'temporal_transformer'
            }, content_type='multipart/form-data')
            self.assertEqual(res.status_code, 200)
            data = json.loads(res.data)
            self.assertEqual(data['status'], 'success')
            self.assertEqual(data['summary']['total_files_analyzed'], 6)
            self.assertEqual(data['summary']['memory_files_count'], 4)
            self.assertEqual(data['summary']['storage_files_count'], 2)
            self.assertEqual(data['summary']['total_memory_operations'], 20)
            self.assertEqual(data['log_entry']['source_type'], 'upload:zip')

            # Bad zip should return clean 400 error
            bad_res = client.post('/api/predict', data={
                'zip_file': (io.BytesIO(b'not-a-zip'), 'bad.zip')
            }, content_type='multipart/form-data')
            self.assertEqual(bad_res.status_code, 400)
            self.assertEqual(json.loads(bad_res.data)['status'], 'error')

    def test_discord_theme_settings_persistence(self):
        """Test saving each of the 5 Discord-style themes and rejecting invalid theme names."""
        with app.test_client() as client:
            for theme in ['dark', 'ash', 'onyx', 'light', 'dusk']:
                res = client.post('/api/settings', json={'theme': theme})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(json.loads(res.data)['settings']['theme'], theme)

            # Invalid theme falls back to default 'dark'
            client.post('/api/settings', json={'action': 'reset'})
            bad_res = client.post('/api/settings', json={'theme': 'invalid_theme'})
            self.assertEqual(json.loads(bad_res.data)['settings']['theme'], 'dark')

    def test_labeled_sample_embedding_memory_workflow(self):
        """Test teaching classifier with frozen Transformer embedding similarity (no retraining)."""
        with app.test_client() as client:
            client.post('/api/auth/register', json={
                'username': 'teach_tester',
                'email': 'teach@example.com',
                'password': 'password123'
            })

            # Initial reference bank
            init_res = client.get('/api/samples')
            self.assertEqual(init_res.status_code, 200)
            init_data = json.loads(init_res.data)
            self.assertGreater(init_data['base_bank_size'], 0)
            self.assertEqual(init_data['samples'], [])

            # Upload new labeled ransomware sample (20 identical signature rows so k=15 matches strongly)
            novel_row = b"1674094033,8577689,18608038176,0,-1.0,2\n" * 20

            # Before teaching: predicted BENIGN
            pre_pred = json.loads(client.post('/api/predict', data={
                'file_0': (io.BytesIO(novel_row), 'mem_read.csv')
            }, content_type='multipart/form-data').data)
            self.assertEqual(pre_pred['summary']['overall_verdict'], 'BENIGN')

            teach_res = client.post('/api/samples', data={
                'file_0': (io.BytesIO(novel_row), 'mem_read.csv'),
                'label': '1',
                'sample_name': 'NovelStrain_X'
            }, content_type='multipart/form-data')
            self.assertEqual(teach_res.status_code, 201)
            teach_data = json.loads(teach_res.data)
            self.assertEqual(teach_data['sample']['sample_name'], 'NovelStrain_X')
            self.assertEqual(teach_data['sample']['label'], 1)
            self.assertEqual(teach_data['sample']['vector_count'], 20)

            # After teaching as Ransomware (without retraining): now detected as RANSOMWARE
            post_pred = json.loads(client.post('/api/predict', data={
                'file_0': (io.BytesIO(novel_row), 'mem_read.csv')
            }, content_type='multipart/form-data').data)
            self.assertEqual(post_pred['summary']['overall_verdict'], 'RANSOMWARE')

            # Invalid label rejected
            bad_res = client.post('/api/samples', data={
                'file_0': (io.BytesIO(novel_row), 'mem_read.csv'),
                'label': 'maybe'
            }, content_type='multipart/form-data')
            self.assertEqual(bad_res.status_code, 400)

            # Delete specific sample by ID
            sample_id = teach_data['sample']['id']
            del_one = client.delete(f'/api/samples/{sample_id}')
            self.assertEqual(del_one.status_code, 200)
            self.assertEqual(json.loads(del_one.data)['samples'], [])

            # Re-add and clear all
            client.post('/api/samples', data={
                'file_0': (io.BytesIO(novel_row), 'mem_read.csv'),
                'label': '0',
                'sample_name': 'SafeApp_Y'
            }, content_type='multipart/form-data')
            del_all = client.delete('/api/samples')
            self.assertEqual(del_all.status_code, 200)
            self.assertEqual(json.loads(del_all.data)['samples'], [])

if __name__ == '__main__':
    unittest.main()
