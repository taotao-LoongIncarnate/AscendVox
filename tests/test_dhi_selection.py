"""A local selection must resolve to the same host and a verified runtime library."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import customer_checks
import deploy_checks


class Host(unittest.TestCase):
    def test_plan_excludes_private_loader_text_and_absolute_paths(self):
        with TemporaryDirectory() as tmp:
            tuning = Path(tmp)/'private-session'
            log = tuning/'batch/dhi/inference.log'
            log.parent.mkdir(parents=True)
            log.write_text("private utterance /private/libc.so.6: version `GLIBC_2.34' not found "
                           "(required by /private/bucket8.so)\n")
            self.assertEqual(deploy_checks.cause(tuning),
                             'bucket8.so GLIBC_2.34 not found [batch/dhi/inference.log]')
            log.write_text("private /private/decode64.so: undefined symbol: private_symbol")
            self.assertEqual(deploy_checks.cause(tuning),
                             'decode64.so undefined symbol [batch/dhi/inference.log]')
            log.write_text("private GLIBC_2.34 version check passed")
            self.assertNotIn('private', deploy_checks.cause(tuning))

    def test_host_determines_the_abi_probe(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'dhi'/'arm64'
            args=SimpleNamespace(plan=False,kit=root/'kit')
            plan=dict(route='dhi',host='2026.12.31-dhi-focal')
            with patch.object(deploy_checks, '__file__',str(root/'deploy_checks.py')), \
                 patch.object(deploy_checks.abi,'check',return_value=dict(ok=True)) as check:
                with self.assertRaisesRegex(ValueError,'compatible arm64'):
                    deploy_checks.preflight(args,plan)
                check.assert_not_called()
                folder.mkdir(parents=True)
                deploy_checks.preflight(args,plan)
                check.assert_called_once_with(portable=folder)
                check.reset_mock()
                deploy_checks.preflight(args,dict(plan,local_host='2026.12.27-rc3'))
                check.assert_called_once_with(kit=args.kit)

    def test_explicit_fallback_does_not_rewrite_a_saved_selection(self):
        args=SimpleNamespace(plan=False,kit='kit',allow_full_graph=True,selected_dhi=True)
        with patch.object(deploy_checks.abi,'check',return_value=dict(ok=False)), \
             patch.object(deploy_checks.abi,'explain',return_value='GLIBCXX_3.4.29 not found'), \
             patch.object(deploy_checks.abi,'vector_probe') as fallback:
            with self.assertRaisesRegex(ValueError,'local selection requires DHI'):
                deploy_checks.preflight(args,dict(route='dhi'))
            fallback.assert_not_called()


class Customer(unittest.TestCase):
    def verify(self, route, *, allowed=False, failed=True, mismatch=False):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'batch').mkdir()
            saved=dict(route=route,batch_size=4,eligible=True,exit_code=0)
            common=dict(status='selected',model_id='mock-model',selection=saved)
            details=dict(common,trials=[saved,dict(route='dhi',exit_code=1 if failed else 0)])
            if mismatch:
                details.update(model_id='other')
            (p/'report.json').write_text(json.dumps(common))
            (p/'batch/report.json').write_text(json.dumps(details))
            args=SimpleNamespace(allow_full_graph=allowed,kit=p/'kit',plan=False)
            capture=io.StringIO()
            with contextlib.redirect_stderr(capture):
                customer_checks.verify(args,p,dict(study='direct',route=route),deploy_checks)
            return capture.getvalue()

    def test_detects_failed_fallback(self):
        with self.assertRaisesRegex(ValueError,'No fallback started'):
            self.verify('full-graph')
        self.assertIn('Explicit full-graph',self.verify('full-graph',allowed=True))
        with self.assertRaisesRegex(ValueError,'differ'):
            self.verify('full-graph',allowed=True,mismatch=True)
        self.assertEqual(self.verify('full-graph',failed=False),'')

    def test_direct_route_uses_direct_preflight(self):
        with patch.object(deploy_checks.abi,'check',return_value=dict(ok=True)) as check:
            self.verify('dhi',failed=False)
        self.assertEqual(set(check.call_args.kwargs),{'kit'})

    def test_failed_dhi_reuse_cannot_turn_into_a_graph(self):
        with patch.object(deploy_checks.abi,'check',return_value=dict(ok=False)), \
             patch.object(deploy_checks.abi,'explain',return_value='GLIBC_2.34 not found'), \
             patch.object(deploy_checks.abi,'vector_probe') as fallback:
            with self.assertRaisesRegex(ValueError,'GLIBC_2.34'):
                self.verify('dhi',allowed=True,failed=False)
            fallback.assert_not_called()

    def test_selected_dhi_dry_plan_and_prepare(self):
        args=SimpleNamespace(kit='kit',allow_full_graph=True,plan=True,prepare_only=False)
        with patch.object(deploy_checks.abi,'check',return_value=dict(ok=True)) as check:
            customer_checks.require_dhi(args,dict(route='dhi'),deploy_checks)
            args.prepare_only=True
            customer_checks.require_dhi(args,dict(route='full-graph'),deploy_checks)
            check.assert_not_called()
            customer_checks.require_dhi(args,dict(route='dhi'),deploy_checks)
            check.assert_called_once_with(kit='kit')

    def test_independent_selection(self):
        with patch.object(deploy_checks.abi,'check') as check:
            customer_checks.verify(None,None,dict(study='w64r',route='duration-graph'),deploy_checks)
            check.assert_not_called()


if __name__=='__main__':
    unittest.main()
